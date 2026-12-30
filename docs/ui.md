# The browser page (`tablescribe ui`)

## Why

Reviewing in a terminal walks through flagged lines one at a time, in an order I do not choose. In practice I read the transcript and fix the line that looks wrong. The page is built around that.

## What it does

- Lists sessions. Opening one shows the transcript, one color per person.
- Click a line to hear it, then click who spoke. It saves at once and can be undone. Several people, a guest, and corrected words work too.
- Uncertain lines are marked quietly. One switch shows only those.
- Corrects who a line is spoken as: narrator, a character by name, or table talk.
- Writes a session summary with key moments. Each one opens the line it came from.
- Shows each person's share of the talking time, and how sure the tool is of each name it asks about.
- Checks its own accuracy: label about six minutes by ear, with the tool's guesses hidden, and see how often it was right.
- Lists the few lines most worth an answer (below), and matches the session again with what it learned from them.
- Collects clips of how the DM played each character, to hear before a session. Pin the best ones, and join two names for one character.
- **For the DM**, across all sessions: a brief to read before playing (open promises and questions, each character's last big moment, what NPCs have told the party), and a spotlight report (each player's share, longest quiet stretch, longest stretch of the DM talking). Everything links to the line it came from.
- **People**: a page for each person. How much they talk and how that changed, the lines most surely theirs by voice, the lines most surely theirs by what was said, and the lines where the two disagree, with buttons to settle them. If asked, Claude writes what they did and how they take part, each point linked to its lines.
- **Compares character names with an index note** (games): offers to join short names, asks about unclear ones and lists the ones missing. It only reads the note.
- **Settings**: the kind of group, who is in it, each person's volume, how sure to be before naming someone, how readily a line counts as several people, names to listen for, and backups. Every choice can be reset.
- **Search everything**: a name or a few words, with who said each line and a click to hear it. It offers likely mishearings of a name, and everything the DM said as a character. It runs on this computer.
- Backs up names, answers and transcripts when it opens and every few hours, if something changed. The newest 10 zips are kept in `tablescribe-backups`, next to the project folder. They are on the same disk, so copy one to a USB drive now and then (`tablescribe backup --to`).
- Adds a recording, shows progress, and resumes after an interruption.
- Saves a session to an Obsidian vault as one note, when a folder is set in `table.toml`.
- Names new voices with the same buttons, only when a recording needs it.

Not in the page: glossary import and batch runs. Those stay commands.

## After a session

- **Review** asks up to ten questions: who said the lines the story turns on, then the voices known least. The questions are fixed when it starts. Finishing uses the answers on the rest of the recording, fills in roles that are missing, then updates the summary, the page of everyone who was there, the brief and the recap. One part failing does not stop the others.
- **Ask** answers a question from every recording. Passages are found on this computer and only those are sent. A claim that names no real line is dropped, and "I could not find that" is an answer.
- **Previously on** drafts a recap for the players from the last session only, without what the host said outside the game. It can be copied only once the host has approved those exact words.
- **Reputation** (games) keeps each character's standing with each faction, from -10 to +10, in one note in the vault. It suggests changes from what was said, each with a reason and its line. Nothing counts until the host accepts it, and a deed the faction has not heard of waits until it is found out. Every change is its own bullet, so the note can be audited. Changes made in Obsidian win.
- **Continuity** puts a note's words next to what was said where both cannot be true. Settled ones stay away.

If tablescribe stops while the page is open, the page says so within a few seconds: a red bar across the top, everything else greyed out, and a red mark and "Stopped" on the browser tab. When tablescribe is back the page reloads by itself, unless something was typed on it; then it asks first.

## Look

Black on white (or the reverse), square corners, plain text for navigation. Colour means a person and nothing else; yellow marks a place. The transcript is set like a script: times in the margin, a name only when the speaker changes, table talk in grey. The strip above it shows who talked when and works as a slider, with the mouse or the arrow keys.

## Approaches considered

- **A local page served by Python's standard library (chosen).** Nothing new to install, plays audio natively, and the browser does the layout work.
- **A desktop window (tkinter).** Also nothing to install, but long transcripts and audio are awkward in it.
- **A web framework (Streamlit, NiceGUI).** Quicker to start, but a large dependency, and clicking a line inside a long transcript fights how they redraw.

## Decisions

- **Same rules as `review`.** Both use one `Reviewer` class, so clicking does exactly what typing does.
- **No model loads while correcting.** A line's voiceprint was saved when the recording was processed, so an answer teaches the voice library at once. Lines in a session's answer key (`gold.json`) never teach it.
- **Heavy work is a separate process.** The page starts the normal `run` and `finish` commands, one at a time. Closing the page or the server does not stop them; the Stop button does, and Resume picks up from the last saved stage.
- **Ask about the lines that matter, not all of them.** A session can have hundreds of uncertain lines. Two short lists come first. *Check these first*: up to 12 uncertain lines where knowing who spoke would change the story, picked by Claude while it writes the summary. *Teach me these voices*: up to 8 clear lines from the people the tool knows least, picked from the voiceprints, with no Claude involved: one voice well ahead of the others, and unlike the clips it already has.
- **The summary points at lines.** It is stored by time in the recording, so it survives a rebuild. A line number that does not exist is dropped, and the summary never edits the transcript.
- **Names are switches.** Click everyone you hear; each click saves. The first version had a separate "several people" mode, and it got in the way because most of the lines it asked about had two people in them.
- **Two voices scoring alike means two people.** I had read a close score as "could be either". In the first 6 such lines checked by ear, all were several people, and in 5 it was exactly the pair named. The page now asks "both?", and no longer offers these lines for teaching, since only a line with one person teaches a voice.
- **The percentage is a chance of being right, not a voice score.** Raw voice scores run from about 0.3 to 0.8 and mean little to a reader. I fitted a conversion on 151 named clips, each guessed without itself: lines given 70 to 90% were right 86% of the time, and lines given over 90% were right 96%. Lines flagged as possible overlap are cut to about a third, which is how often they were right in the answer key. A second answer key showed those figures were too high: lines given over 90% were right only 61% of the time there, mostly because a second person was also talking. Both keys together now set the discount for flagged lines and for unflagged ones, so no unchecked line shows more than 79%. The two sessions differ a lot, so read the number as an average over sessions, not a promise about one.
- **An answer key never teaches.** The stretch is locked out of the voice library as soon as it is chosen, and it is picked from lines the library has not heard. It favors stretches where many people talk, so it is probably harder than an average six minutes.
- **One note per session, text only.** The DM Focus sidebar looks transcripts up by session number, so recordings in parts are joined, with the times running on. If a part is unfinished, nothing is sent. A note that differs is copied to `data/obsidian-backups` before it is replaced. Recordings are never sent: a vault often sits in a synced folder, and that would upload everyone's voices.
- **Only this computer can use it.** The server listens on 127.0.0.1, checks the address it was asked for, and requires a one-time key on every change, so another website open in the browser cannot read or edit a transcript.

## Does it keep improving?

It improves by hearing more named clips. I checked that, and a few alternatives, on one table's 149 named clips and the 6-minute answer key.

- **More clips per person helps most.** Guessing clips it had not heard: 47% right with 2 clips each, 60% with 5, 65% with 8, and still climbing. Hence the "teach me" list.
- **Matching a finished session again** changed 0 to 39 lines in each of 22 recordings. The answer key score did not move, so this pays off only after new answers.
- **Tuning to one session's own confident lines** looked slightly better (85% against 79%), but on 33 clips that is two clips. Not built until there is more to test on.
- **Comparing with the closest few clips instead of the average** was worse (77% against 81%).

The speaker-separation model is still not retrained, so overlap does not improve this way.

## What other people would need

It is built for one person who already has the tool set up. Before someone else could use it comfortably:

1. **An installer.** Today it takes Python, uv and typed commands. They need one download that opens the page.
2. **First-run setup in the page.** Done for the group and its settings. The Hugging Face token and the models still need the command line.
3. **The speaker model.** Each person has to accept its terms on Hugging Face and supply their own token. The page would have to walk them through it, store the token safely, and show the first model download.
4. **Roles without Claude Code.** Roles need it installed and signed in. Without it the transcript has names only; the page should say so up front, or offer another way.
5. **Consent.** Voiceprints identify people. The page should remind the person recording to ask the table, and offer a way to delete one person's voice.
6. **More than one table.** One voice library and one table file per folder now. A second group needs its own.
7. **Mac and Linux, and slower laptops.** Only tested on one Windows laptop.
8. **Clear failures.** Low disk space, sleep during a long run, and unusual audio files need plain messages and a way out.
9. **A check that it works for them.** Accuracy was measured on 6 minutes of one table. Other rooms, phones and group sizes are unknown.
