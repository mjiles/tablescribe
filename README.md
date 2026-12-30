# tablescribe

Record a group in a room on one phone. Get back a transcript that says who was talking, and says so when it is not sure.

![A session set like a script, with a strip above it showing who talked when](docs/images/transcript.png)

It works for conversations, meetings and interviews. For tabletop games it also tells narration, characters and table talk apart. The recording is processed on an ordinary Windows laptop with no graphics card, and the audio never leaves it.

(The campaign in these pictures is invented. The summaries, answers and conflicts in them are what the tool wrote about it.)

## The problem

It began with my own tabletop game, recorded on one phone placed on the table. Speech-to-text gives me the words, but not who said them. Seven people share one microphone, they talk over each other, and the DM switches between narration and several characters. Session notes need to know whether the line was "Dana as Grimsby" or "Robin as Thistle", and a plain transcript cannot say.

## Who it is for

Someone who records the same group more than once with a phone, and is willing to spend about an hour teaching the tool their voices. The others do nothing. The person running the tool names voices and reviews flagged moments.

## After a session

A browser page, running only on your computer, takes it from there.

- **Review.** Ten questions at most: who said the lines the story turns on, then the voices it knows least. Your answers settle other lines too, and the summaries are rewritten from the result.
- **Ask.** A question about any session gets a short answer, and every point links to the moment it rests on. If the answer is not there, it says so.
- **Previously on.** A recap to share with the group. It cannot be copied until the host has approved those exact words.
- **Continuity.** Your notes next to what was said, where both cannot be true.
- **Reputation.** For games: where each character stands with each faction, and every change with its number and reason.

![A question answered from three sessions, each point linked to where it was said](docs/images/ask.png)

![A note and a line from the table that contradict each other](docs/images/continuity.png)

There is also search across every session, a page for each person, a brief for the next session, a look at who has been quiet, and a send button for an Obsidian vault. More in [docs/ui.md](docs/ui.md).

## What you get

A `labeled.md` file like this, from a game (invented names):

```
[00:12:03] Dana — narration: The door groans open onto a flooded cellar.
[00:12:09] Robin — Thistle: I hold the lantern higher.
[00:12:14] Dana — as Grimsby: Mind the third step. It bites.
[00:12:17] Sam — out of character: Wait, is that a real rule?
[00:12:20] [crosstalk] Hold on, I want to-- no, I go first
[00:12:25] Unknown voice: We could always go back.
```

Also `labeled.json` with the same data. Uncertainty is shown, never guessed: `Unknown voice`, `[crosstalk]`, `[unclear: Robin or Sam]`, `[unclear role]`.

## How it works

1. Convert the recording to WAV.
2. Transcribe with faster-whisper (large-v3-turbo, CPU, int8), in chunks that resume after interruption.
3. Find speech turns and overlap with pyannote (`speaker-diarization-community-1`), in 15-minute chunks that resume after interruption.
4. Build a voiceprint for each segment (segments are at most 10 seconds long) and match it to voices you have named. Segments that match nobody stay `unknown`. Voiceprints are saved in batches, so this step resumes too.
5. You name voices by ear until everyone in the group has at least 5 clips and unknown speech is 20% or less.
6. Settle the lines the voices left open: Claude reads the conversation together with how well each voice fits, and names a line only when it is sure enough. These lines are marked `[from the conversation]`.
7. For a game, add roles (narration, NPC, PC, out of character) with Claude Code in headless mode. It sees text only, with tools disabled and an empty working directory. Without Claude Code you get person labels only.
8. Review flagged moments by ear, one question per line. Corrections teach the voice library (only from lines of at least 1 second). Answer `g` for someone outside the group: the line shows as `Guest` and teaches nothing.

Why matching per segment instead of trusting the model's speaker groups: see [docs/decisions.md](docs/decisions.md). In short, the groups merged different people.

## Privacy

- Audio, voiceprints and transcripts stay on your laptop. The git ignore rules keep `data/`, `private/`, `table.toml` and audio files out of the repo.
- What leaves the machine is transcript text, sent to Claude Code: for who is talking, the roles, the shared-line check, a summary, the overview, a write-up of a person, a recap, and the passages that fit a question you ask. The continuity check and reputation, if you set them up, also send notes (see below). Skip it by not installing Claude Code.
- The Hugging Face token is read from the `HF_TOKEN` environment variable and never printed.
- Models are downloaded from Hugging Face, once.
- Usage telemetry is off: pyannote 4.x would otherwise send usage metrics to `otel.pyannote.ai` by default, so tablescribe sets `PYANNOTE_METRICS_ENABLED=false` and `HF_HUB_DISABLE_TELEMETRY=1` before the models load. A value you set yourself is left alone.

- The continuity check and reputation are the only parts that send your own notes, and only from folders you choose. Reputation sends the opening of each faction's note and the members you have saved, never a member marked secret or a deed the faction does not know about. Left out on this computer first: lines tagged `#dm-only` with everything under them, sections headed as secret, comments, and whole notes tagged that way. A secret you have not marked would be sent. The continuity check does not send notes about things nobody mentioned, and changes no note. Reputation writes only when you click: to its own note, and one section on each faction note if you ask for it. The old version is kept in `data/obsidian-backups` first.

## Setup

Requirements: Windows, Python 3.12, [uv](https://docs.astral.sh/uv/). Built for a laptop with about 16 GB of RAM; measured peak was about 2.4 GB per stage.

1. On huggingface.co, open `huggingface.co/pyannote/speaker-diarization-community-1`, accept the terms, and create a token with read access. The first run downloads the models once.
2. Set the token in your shell:

```
$env:HF_TOKEN = "your token"
```

3. Create the environment outside the repo, because Windows native libraries can fail on long paths. Set `UV_PROJECT_ENVIRONMENT` in every shell, or once as a user environment variable. Without it, uv creates a second `.venv` inside the repo.

```
$env:UV_PROJECT_ENVIRONMENT = "C:/tsvenv"
uv sync
```

(`av<17` is pinned in `pyproject.toml` for compatibility.)

4. Open the page with `tablescribe ui` and fill in **Settings**: what you record and who is in the group. Or do it in a file:

```
copy table.example.toml table.toml
```

`table.toml` sets the kind of group (`conversation`, `meeting`, `interview` or `game`), who is in it, and a glossary of names to listen for and spell right. Choices made in Settings are kept in `data/settings.json` and go on top of it. `tablescribe glossary import <vault>` adds note names from an Obsidian vault. An optional `[obsidian]` section says where `tablescribe send` saves transcripts; `table.example.toml` shows it.

## Commands

`tablescribe` is not on your PATH by default. Either activate the environment once per shell (`C:\tsvenv\Scripts\Activate.ps1`) and use the commands below as written, or put `uv run` in front of each (for example `uv run tablescribe name s04`).

The quickest way in is the browser page. It runs only on your computer: read a transcript, click a line to hear it, click who spoke. It can also write a summary, point out the uncertain lines that matter, show a page for each person, and play everyone back equally loud.

```
tablescribe ui
```

Everything the page does, and a few things it does not, are also commands:

```
tablescribe run "Session 4.m4a" --session s04   # transcribe and match; continues to finish when voices are known
tablescribe name s04                            # name unknown voices by ear
tablescribe name s04 --clips 10                 # spot check: offer 10 clips even if every voice has enough
tablescribe finish s04                          # add roles, write labeled.md and labeled.json (--anyway continues even if voices are missing)
tablescribe review s04                          # listen to flagged moments and correct them
tablescribe split s04                           # cut lines where the speaker changes, in a session processed before this existed (--undo puts them back)
tablescribe rewords s04                         # write down again the stretches that lost their punctuation; your corrections stay
tablescribe search "old library"                # find words in every session; Karl/Carl finds either spelling
tablescribe spotlight                           # who talked how much in each session, and who has been quiet lately
tablescribe person Robin                        # what one person did and how they take part (text only, to Claude; --all reads every session)
tablescribe brief                               # where things stand, from every session (text only, to Claude)
tablescribe ask "What did Karl promise us?"     # an answer with the lines it rests on (sends the passages that fit to Claude)
tablescribe recap                               # draft a recap of the last session to share (text only, to Claude)
tablescribe continuity                          # where your notes and what was said cannot both be true (see Privacy)
tablescribe reputation s04                      # suggest how factions' views of the characters changed (text only, to Claude)
tablescribe wrapup s04                          # after a review: update the summary, people pages, brief and recap
tablescribe backup --to E:/backups              # zip up names, answers and transcripts, not the recordings
tablescribe send s04                            # save the transcript as a note in your Obsidian vault (text only)
tablescribe batch path/to/recordings            # every recording in date order, past failures (--pattern "*.m4a" is the default)
tablescribe gold s04 --from 12:00 --to 18:00   # label a stretch by ear, blind, as an answer key
tablescribe eval s04 --gold data/sessions/s04/gold.json  # score against it
tablescribe glossary import path/to/vault       # add note names to the glossary
```

Output goes under `data/sessions/<id>/`. Every stage saves its result, so rerunning a command after an interruption picks up where it stopped. `--force` redoes the heavy stages and keeps your review answers on the lines they belong to; a line whose words changed in the redo loses its old answer rather than passing it to a different line.

### Reputation in Obsidian

Set the note's place under Settings on the page, or as `reputation` in `table.toml`. The DM Focus plugin (0.3.1) can show the same standings on its cards, with a button for when a faction finds something out:

```
python obsidian/install.py "path/to/vault/.obsidian/plugins/dm-focus" --backups path/to/backups
```

It keeps the old files, never touches the plugin's settings, and changes nothing if it meets a version it does not know. While DM Focus hides secrets, standings are hidden in the panel and blurred in the notes. Without the plugin, or with its blur setting off, the note is readable by anyone who sees the screen.

## Speed

Measured on an Intel Core Ultra 7 155U laptop, CPU only, 20-minute excerpt, 7 people:

| Stage | Time per 20 min | Memory |
|---|---|---|
| Speech-to-text, large-v3-turbo | 772 s | 2.0 GB |
| Speaker separation | 1297 to 1364 s | 2.1 to 2.4 GB |

About 7 hours for a 4-hour session, so it is an overnight job. Speaker separation is the bottleneck.

## Results

Scored on a 6-minute stretch from each of two real sessions, labeled by ear without seeing the tool's answers:

| Lines | First session | Second session, much more talking over each other |
|---|---|---|
| Right person | 80% | 65% |
| Left unsure | 15% | 22% |
| Wrong person | 6% | 12% |

These are averages of three runs, so they do not add up to exactly 100%. **Read them as a best case:** the last step's rules were chosen on these same two stretches. A session that played no part in any choice comes next.

The step that made the largest difference reads the conversation together with how well each voice fits. Before it, the tool had the right person on 65% and 55% of lines. The earlier history, including what did not work, is in [docs/evaluation.md](docs/evaluation.md) and [docs/decisions.md](docs/decisions.md).

Other checks, each small:

- **Continuity:** eleven made-up notes about real sessions. All six wrong ones were found, and none of the five right ones was flagged.
- **Summaries:** on one session, a summary written from the labeled transcript made no wrong "who did this" claims, where one written from a plain transcript made one.
- **Roles** (narration, character or table talk) were right on 58% of lines when first measured, which is the weakest part.

## Limits

- The speaker-separation model is not retrained. The tool works around its mistakes but does not fix them.
- Overlapping speech is under-detected: 25% of clips that looked like one voice in the spike were two people. Flagged moments are for checking by ear.
- Short interjections (under 1 second) are the hardest to attribute.
- Roles come from text, so they can be wrong on lines with no context. The role step never decides who the DM is.
- Windows and CPU only. Other setups are untested.
- It needs a first session of hands-on voice naming before the output is useful.

## More

- [docs/decisions.md](docs/decisions.md): approaches considered, spike results, design decisions.
- [docs/ui.md](docs/ui.md): the browser page, and what it would need before other people could use it.
- [docs/evaluation.md](docs/evaluation.md): how accuracy is measured, and the first results.

## License

[MIT](LICENSE)
