# The browser page (`tablescribe ui`)

## Why

Reviewing in a terminal walks through flagged lines one at a time, in an order I do not choose. In practice I read the transcript and fix the line that looks wrong. The page is built around that.

## What it does

- Lists sessions. Opening one shows the transcript, one color per person.
- Click a line to hear it, then click who spoke. It saves at once and can be undone. Several people, a guest, and corrected words work too.
- Uncertain lines are marked quietly. One switch shows only those.
- Adds a recording, shows progress, and resumes after an interruption.
- Names new voices with the same buttons, only when a recording needs it.

Not in the page: accuracy scoring (`gold`, `eval`), glossary import, batch runs. Those stay commands.

## Approaches considered

- **A local page served by Python's standard library (chosen).** Nothing new to install, plays audio natively, and the browser does the layout work.
- **A desktop window (tkinter).** Also nothing to install, but long transcripts and audio are awkward in it.
- **A web framework (Streamlit, NiceGUI).** Quicker to start, but a large dependency, and clicking a line inside a long transcript fights how they redraw.

## Decisions

- **Same rules as `review`.** Both use one `Reviewer` class, so clicking does exactly what typing does.
- **No model loads while correcting.** A line's voiceprint was saved when the recording was processed, so an answer teaches the voice library at once. Lines in a session's answer key (`gold.json`) never teach it.
- **Heavy work is a separate process.** The page starts the normal `run` and `finish` commands, one at a time. Closing the page or the server does not stop them; the Stop button does, and Resume picks up from the last saved stage.
- **Only this computer can use it.** The server listens on 127.0.0.1, checks the address it was asked for, and requires a one-time key on every change, so another website open in the browser cannot read or edit a transcript.

## What other people would need

It is built for one person who already has the tool set up. Before someone else could use it comfortably:

1. **An installer.** Today it takes Python, uv and typed commands. They need one download that opens the page.
2. **First-run setup in the page.** The DM, players, characters and glossary are in `table.toml`, edited by hand.
3. **The speaker model.** Each person has to accept its terms on Hugging Face and supply their own token. The page would have to walk them through it, store the token safely, and show the first model download.
4. **Roles without Claude Code.** Roles need it installed and signed in. Without it the transcript has names only; the page should say so up front, or offer another way.
5. **Consent.** Voiceprints identify people. The page should remind the person recording to ask the table, and offer a way to delete one person's voice.
6. **More than one table.** One voice library and one table file per folder now. A second group needs its own.
7. **Mac and Linux, and slower laptops.** Only tested on one Windows laptop.
8. **Clear failures.** Low disk space, sleep during a long run, and unusual audio files need plain messages and a way out.
9. **A check that it works for them.** Accuracy was measured on 6 minutes of one table. Other rooms, phones and group sizes are unknown.
