# Decisions

Why tablescribe is built the way it is. Names in examples are invented.

## The problem

A one-phone recording of an in-person tabletop session gives you words but not speakers. Seven people share one microphone, talk over each other, and the DM switches between narration and several NPCs. A transcript without "who said that, and as whom" is hard to use for session notes.

## Approaches considered

**A. Everything local on the laptop, free and open source (chosen).** Friends' voices stay on the machine, there is no cost per hour, and nothing is uploaded.

**B. A cloud speech API with speaker labels.** Not chosen: it uploads friends' voices to a third party and costs money for every hour of audio.

**C. One microphone per person, or multi-track recording.** Not chosen: it changes how the table plays and needs extra gear and setup each session.

**D. Label by hand, helped by an LLM reading the text only.** Not chosen: it does not fix the core problem. The text alone cannot tell you who spoke.

## Spike results

Hardware: Intel Core Ultra 7 155U laptop, CPU only, int8. Test input: a 20-minute excerpt with 7 people at the table.

Speech-to-text, 20 minutes of audio:

| Model | Time | Memory |
|---|---|---|
| small | 316 s | 1.4 GB |
| medium | 1020 s | 1.8 GB |
| large-v3-turbo | 772 s | 2.0 GB |

large-v3-turbo was chosen: about 2.6 hours for a 4-hour session. Speaker separation took 1297 to 1364 s per 20 minutes (about 4.3 to 4.5 hours per 4 hours) at 2.1 to 2.4 GB of memory. It is the bottleneck. A 4-hour session totals about 7 hours, an overnight job. That is why every stage saves its result and resumes after an interruption.

The separation model found only 4 or 5 groups for 7 people, and 231 of 500 turns were under 1 second. Listening confirmed that voices were merged.

Second spike: I labeled 48 short clips by ear (35 with one speaker, 12 with two people, 1 skipped). Matching each segment's voiceprint to the closest voice I had named was right on 32 of 35 (91%). Among confident calls (threshold 0.30, margin 0.05), 31 of 31 were right, and 3 clips would be left "unknown". The model's own groups mixed people: one group held 2 people, another held 4. Also, 25% of clips that looked like one voice were really two people, so overlap is under-detected.

## Design decisions

**Match each segment against voices the user names, and do not trust the model's groups.** The groups merged people. Per-segment matching against named voices was right on every confident call. A voice that matches nobody (a guest) stays `unknown` instead of snapping to the nearest friend.

**Two stages.** `run` transcribes and matches. The user then names voices by ear until every table member has at least 5 named clips and unknown speech is 20% or less. Only then does `finish` add roles. This keeps the expensive step from being thrown away on a bad voice library, and it means the first session teaches the voices for all later ones.

**Roles from Claude Code on text only.** Narration, NPC, PC and out-of-character labels come from a headless Claude Code call. It sees transcript text, never audio, runs with tools disabled and no MCP or slash commands, and uses an empty temporary folder as its working directory so it cannot read the project. It never decides who the DM is (that comes from `table.toml`), never changes the person label, and keeps the original wording except for fixes to glossary names. If its reply is malformed, lines are marked `[unclear role]` and the transcript stays intact. Without Claude Code installed the tool writes person labels only.

**Listen-and-correct review.** Only the flagged line plays, so an answer is about that line and not its neighbors; `c` replays it with 3 seconds of context on each side (adjustable). There is one question per line however many flags it has, `r` replays at any question, and `b` goes back. Corrections teach the voice library, but only from lines of at least 1 second with a usable voiceprint; a correction that changes the speaker clears the old role so `finish` assigns a new one. `g` marks a guest (not at the table): the line shows as `Guest`, teaches nothing and is not asked again. Stopping partway saves the answers so far. After `run --force`, an answer is carried over only to the same line (same transcribed words, overlapping time).

**Chunked, resumable speaker separation.** Separation runs on 15-minute chunks with 5 seconds of overlap, and each finished chunk is saved, so an interrupted overnight run loses at most one chunk and memory stays bounded by the chunk. The model's cluster labels are prefixed with the chunk number because they mean nothing across chunks; identities come from voiceprints, and clusters only mark crosstalk and let a very short line borrow a nearby voice. Segments are capped at 10 seconds so one merged cluster cannot make a long line that blends several people.

**Cut a line where the voice changes.** The separation model sometimes gives two people one label, so one line held both. `split` slides a 1.6-second window along each line, compares each window with the named voices, and cuts between words where the best match changes. A change has to earn back a fixed cost, so one odd window does not cut a line. On lines labeled by ear from one session: 1 of 45 one-person lines was wrongly cut, 13 of 20 lines with several people were cut, and in 12 of those 13 the people named were all really there. On 60 pairs of clips joined on purpose, 78% were cut within one word of the join with both people right. The settings were chosen on the same lines, though neighboring settings scored the same. Lines the user has checked and answer key lines are never cut, the uncut lines are kept (`split --undo`), and people talking at the same moment still cannot be separated.

**Say "several people" instead of "unsure".** The plain overlap flag was wrong about a quarter of the time on one-person lines. A line is now judged by how long a second voice is active and by whether Claude, reading only the text, finds more than one person's words in it. This sends the transcript text once more; audio still never leaves the computer. Without Claude the plain flag stays. Results are in spike-more-accuracy.md.

**No telemetry.** pyannote 4.x sends usage metrics to its own server by default. tablescribe turns that off (`PYANNOTE_METRICS_ENABLED=false`, plus `HF_HUB_DISABLE_TELEMETRY=1`) before the models load.

**Tell the transcriber what to listen for, before every 30 seconds.** It is shown the characters, the names said most in past sessions, and three plainly punctuated sentences. It is not shown its own last words. It used to be, and it copied their style: one stretch without punctuation, or With Every Word Capitalized, spread until the next 10-minute chunk, and 281 of 1,520 minutes were affected. Only turning the copying off lost about a fifth of the words on one stretch; the example sentences brought them back. Everyday words in the glossary are left out of the list. The role pass may still swap a word for a glossary name only when the two are spelled alike.

**Redo only what is broken.** `rewords` finds those stretches in a finished session and writes only them down again. Lines the user checked, answer key lines and every line outside keep their words and voiceprints. A redo with clearly fewer words than before is refused.

**Two writers, one transcript.** A finish can take minutes, and the user may correct lines meanwhile. Before each save the finish reads the transcript again, and a line the user changed wins.

**Reports use many lines, never one.** Names are a guess, so the spotlight report counts a player's share only on clear one-person lines, but ends a quiet gap at any line that might be theirs. Gaps run on game time, so breaks and table talk make nobody look quiet.

**Search says what it is guessing.** Lines are short, so the words of a search only have to be said within 20 seconds of each other. Made-up names get misheard, so similar spellings are offered with their counts, but added only when clicked. No index file: reading every transcript takes about a second, once.

**The brief points at its sources.** Claude takes notes on each recording (kept until that transcript changes), then turns all notes into one page. A point that cites no real line is dropped.

**One tool, four kinds of group.** The kind sets the words on the page, what Claude is told it is reading, and what a summary should remember. Only a game has roles, characters and a spotlight. A `table.toml` with `dm` in it, from before this, is still a game.

**Open lines are settled by reading the conversation.** The voices left about a third of the lines open. Claude now reads each session with, on every line, how well the sound fits each person and how likely several people are talking, and names whoever fits both. On the two answer keys this took the right names from 65% to 80% and from 55% to 65%, lines left open from 31% to 15% and from 35% to 22%, and wrong ones from 4% to 6% and from 9% to 12% (averages of three readings; the rules were chosen on the same lines). Only open lines change: letting it overrule a clear voice made more mistakes than it fixed. Of the names it was sure of, almost none were the wrong person; the mistakes are lines where several people talked and it named one. So a line that may be shared needs 80 out of 100, others 60. The words without the voices settled almost nothing, a smaller model was worse, and reading three times and voting did not help. Each line named this way says so. Learning voices from the surest lines was tried too: up to 5 points on one key, nothing on the other, so it was left out.

**People who were not there are left out of the matching.** Someone with under 15 clear lines in a session, none by what was said and none checked by ear, was not at it.

**The words are a second witness, not a second score.** Claude reads a transcript with no names on it and points only at lines whose words show who is talking. On two sessions with 19 of these lines known by ear, it was right on 15, never named the wrong person, and in the other 4 more than one person was talking. Where one clear voice was heard, the two agreed on 58 of 62. That is too few to turn into a percentage, so the page shows the evidence instead. Asked about everyone, nine in ten of the lines it found in a game were the DM's, so there it looks for players only. Where voice and words disagree, the user is asked.

**A write-up is about what someone does.** Claude is told to describe how a person takes part, never what they are like, and a point that cites no real line is dropped. It leaves out sessions where they have under 15 clear lines, which are more likely wrong matches than a short visit, and lines whose words clearly show someone else. Without this, one player's story began three sessions before they joined.

**Volume is levelled per person, not per clip.** Each voice is measured once over about 40 clear lines and moved toward one level, at most 9 dB, so a whisper still sounds like one. A limiter keeps peaks from clipping. Only the clip that is played changes, never the recording.

**Settings offer choices that were measured.** On the two answer keys, being careful before naming gave 1% and 6% wrong names against 4% and 9% normally, and 6% and 11% when eager; lines left unsure went the other way.

**Uncertainty is shown, never guessed.** Unknown voices stay `Unknown voice`. Overlap is `[crosstalk]`. A close call between two people is `[unclear: A or B]`.

**Players do nothing.** The only human input is the person running the tool naming voices and reviewing flags.

**Answers must point at lines.** The model that answers a question sees numbered lines and has to name the ones it used. Numbers that do not exist are dropped, and an answer left with none is not shown. Excerpts are chosen by rare words, plus a few other words the model suggests, so it is told never to claim that something was not said at all.

**Secrets are cut before sending, by rules, not by a model.** The filter errs toward cutting too much: a tag takes the lines nested under it, a heading takes its section, a tag line takes the note. An early version cut only the tag line itself and let the rest of such a note through; there is a test for each of these forms now.

**The continuity check quotes the note exactly.** A quote that is not in the note is dropped. Tested with eleven made-up notes about real sessions: all six wrong ones were found and none of the five right ones was flagged.

**The recap needs approval of its exact words.** Changing a word takes the approval back, because the host knows what the players have not worked out yet and the program does not.

**The reputation note is the record.** Standings live in one Obsidian note that the host can read and edit, not in the program's own data. The page and DM Focus both read it afresh each time, so an edit by hand always wins. Faction notes show their part of it as an embed, so there is no second copy to go stale.

**A secret deed waits.** A faction can only react to what it knows. A deed it has not heard of is kept with its number but does not count. When the faction finds out, the change is dated to that session, since that is when the view of the character moved. Such deeds are never sent to Claude.

**Old reasons are never rewritten.** Each change is a bullet with its number, the totals before and after, and why, so the host can audit it. Only the totals are worked out again when an earlier change is added. A line that cannot be read stops changes to that faction alone and is named by its number, since guessing would make the audit worthless.

**DM Focus is patched, not forked.** Only its built file is at hand. The installer adds marked pieces at known places, and stops if any place is missing or found twice. The rules exist in Python and JavaScript, and both run the same test cases.

## Known limit

The speaker-separation model itself is not retrained. tablescribe works around its mistakes (per-segment matching, cutting lines where the voice changes, review by ear) but does not fix them. Overlapping speech in particular is under-detected, which is why flagged moments are checked by ear.
