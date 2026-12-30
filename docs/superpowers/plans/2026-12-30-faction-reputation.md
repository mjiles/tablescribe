# Faction Reputation Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Track each player character's standing with each faction in one vault note, suggest changes from transcripts, and show standings in DM Focus.

**Architecture:** `Reputation.md` in the vault is the record. A pure text module parses and edits it; a small vault module does safe writes; a suggestions module asks Claude and keeps decisions in `data/reputation.json`; the page joins them. DM Focus reads the same note through a tested JavaScript file that an installer adds to the built plugin.

**Tech Stack:** Python 3.12+, pytest, the existing single-file page (`ui.html`), plain JavaScript with `node --test`. No new dependencies.

**Spec:** `docs/superpowers/specs/2026-12-30-faction-reputation-design.md`

## Global Constraints

- Points run from -10 to +10. Hostile -10 to -7, Wary -6 to -3, Neutral -2 to +2, Liked +3 to +6, Trusted +7 to +10.
- Suggested sizes are 1, 2 or 4, up or down. The DM can type any whole number.
- The total is added in listed order and held within -10 and +10 at every step. "Not known yet" deeds do not count.
- Every change is its own bullet with points, before and after totals, and a rationale. Points and reasons in old bullets are never rewritten. No rationale, no save.
- Secret allegiances and "not known yet" deeds are never sent to Claude.
- Nothing is written to the vault without a click. Never put audio in the vault.
- Every vault write: read again just before, back up to `data/obsidian-backups`, replace in one step.
- Games only. Names in tests, docs and commits are invented: this repo keeps real names out.
- Work on a new branch, `reputation`, cut from `ui`. Real vault files are not touched before Task 8.

## Review Focus

1. The DM edits the note in Obsidian while the page is open: that edit survives, and accepting still works. (Task 2)
2. Suggestions for old sessions are accepted after newer ones: bullets sit in session order and all later totals are right. (Task 1)
3. A hand-typed bullet with a typo: only that faction is blocked, with a line number, and the rest still works. (Tasks 1, 7)
4. A character's short name in the transcript against their full note name: one entry, never two. (Task 2)
5. Accept is clicked twice, or the program stops between writing the note and saving the decision: the deed is there once. (Task 5)

## Files

| File | Responsibility |
|---|---|
| `src/tablescribe/reputation.py` | Read and edit the note's text. No files, no Claude |
| `src/tablescribe/reputation_vault.py` | Find notes, write safely, link faction notes |
| `src/tablescribe/reputation_suggest.py` | Prompt, checks, `data/reputation.json` |
| `src/tablescribe/{config,settings,send,wrapup,cli,ui}.py`, `ui.html` | Setting, session times, after-session step, command, page |
| `obsidian/reputation.js`, `reputation-view.js`, `reputation.css`, `install.py` | The DM Focus addition and its installer |
| `tests/fixtures/reputation_cases.json` | Cases both languages must agree on |

Run Python tests with `C:/tsvenv/Scripts/python.exe -m pytest` wherever a step says `uv run pytest`: the environment lives outside the repo (see the README) and `uv` is not on the path here. Run the whole suite once before Task 1. On 2026-12-30 it gave 445 passed and 1 failed: `test_backups_are_made_while_the_page_is_open`, which passes alone and looks like tests sharing one backup folder.

---

### Task 1: Read and edit the note's text

**Files:** Create `src/tablescribe/reputation.py`, `tests/test_reputation.py`, `tests/fixtures/reputation_cases.json`

**Interfaces, produces:**

```python
class BrokenNote(ValueError): ...            # message names the line number
@dataclass(frozen=True)
class Deed:
    session: int | None; points: int; text: str; at: str = ""; known: bool = True; line: int = -1
@dataclass(frozen=True)
class Trouble: line: int; faction: str; why: str      # line counts from 1
@dataclass
class Book:
    factions: dict[str, dict[str, list[Deed]]]        # faction -> character -> deeds in order
    members: dict[str, list[tuple[str, bool]]]        # NPC -> (faction, is secret)
    broken: list[Trouble]                             # no readable number
    unexplained: list[Trouble]                        # no reason
EMPTY: str
def parse(text: str) -> Book
def total(deeds: list[Deed]) -> int
def standing(points: int) -> str
def add_faction(text: str, faction: str) -> str       # unchanged if it is there
def add_deed(text: str, faction: str, character: str, deed: Deed, label: str = "") -> tuple[str, str]
def find_out(text: str, faction: str, character: str, line: str, session: int, points: int, reason: str) -> tuple[str, str]
def take_back(text: str, faction: str, character: str, line: str, put_back: str = "") -> str
def set_member(text: str, npc: str, factions: list[tuple[str, bool]]) -> str
def same_line(a: str, b: str) -> bool                 # ignores "(0 to -1)" totals
```

The edits return the new text, and the exact bullet written where there is one.

Format decisions:
- `EMPTY` is front matter `type: reputation`, then `# Reputation #dm-only`, then `## Members`. The tag on the title makes DM Focus and the continuity filter treat the whole note as secret.
- A faction is a level-2 heading other than `Members`. A character line is an unindented bullet starting with a link. Its deeds are the indented bullets under it. Tabs or spaces are both read; tabs are written.
- A new character line is `- [[<character>|<label>]]: 0 Neutral`, or without `|<label>` when there is no label.
- A deed is `[Session N] ±P (A to B): reason (time) #dm-only`. Session, totals, time and tag are optional when reading. "Not known yet:" in any case marks a secret deed; one is written with `#dm-only` and no totals.
- A new deed goes after the last one whose session is the same or earlier. A deed without a session keeps its place.
- Every edit puts right the totals in its faction, and nothing else. Line endings, a byte order mark and unknown lines are kept.
- An edit to a faction in `broken` raises `BrokenNote`. An empty reason raises `ValueError("Say why.")`.

- [ ] **Step 1: Write the shared cases.** A list of `{"name", "text", "factions": {faction: {character: {"total", "standing", "secret"}}}, "members", "broken"}`, where `secret` counts deeds not known yet. Cover: each boundary (-10, -7, -6, -3, -2, 2, 3, 6, 7, 10); `+8, +8, -4` gives 6; a secret deed not counted; spaces instead of tabs; `\r\n`; a link with a label; a bullet reading `[Session 3] -x: typo` listed in `broken`; an NPC in two factions, one secret.

- [ ] **Step 2: Write the failing tests**

```python
NOTE = ("# Reputation #dm-only\n\n## Harbor Guard\nMy own words.\n- [[Bram]]: -3 Wary\n"
        "\t- [Session 12] -1 (0 to -1): argued with a guard. (0:41:10)\n"
        "\t- [Session 14] -2 (-1 to -3): refused the toll. (1:12:30)\n"
        "\t- Not known yet: [Session 16] -4: wore a stolen uniform. (2:05:44) #dm-only\n\n"
        "## Members\n- [[Captain Oda]]: Harbor Guard\n- [[Finch]]: Smugglers #dm-only\n")

@pytest.mark.parametrize("case", CASES, ids=lambda c: c["name"])
def test_shared_cases(case): ...            # compare parse/total/standing with the case

def test_an_older_deed_goes_in_session_order_and_totals_follow():
    out, line = add_deed(NOTE, "Harbor Guard", "Bram", Deed(13, 2, "paid a fine"))
    assert line == "\t- [Session 13] +2 (-1 to +1): paid a fine"
    assert out.index("[Session 12]") < out.index("[Session 13]") < out.index("[Session 14]")
    assert "[Session 14] -2 (+1 to -1): refused the toll. (1:12:30)" in out
    assert "- [[Bram]]: -1 Neutral" in out and "My own words." in out

def test_finding_out_replaces_the_secret_line():
    secret = next(l for l in NOTE.splitlines() if "Not known" in l)
    out, line = find_out(NOTE, "Harbor Guard", "Bram", secret, 18, -4, "found out about the uniform")
    assert line == "\t- [Session 18] -4 (-3 to -7): found out about the uniform (Session 16, 2:05:44)"
    assert "Not known yet" not in out and "- [[Bram]]: -7 Hostile" in out
    assert take_back(out, "Harbor Guard", "Bram", line, put_back=secret) == NOTE

def test_adding_then_taking_back_changes_nothing():
    for text in (NOTE, NOTE.replace("\n", "\r\n"), "\ufeff" + NOTE):
        out, line = add_deed(text, "Harbor Guard", "Bram", Deed(18, 1, "helped"))
        assert take_back(out, "Harbor Guard", "Bram", line) == text

def test_a_typo_blocks_only_its_faction():
    bad = NOTE.replace("-2 (-1 to -3)", "-x") + "\n## Bakers\n"
    assert [t.line for t in parse(bad).broken] == [7]
    with pytest.raises(BrokenNote, match="line 7"):
        add_deed(bad, "Harbor Guard", "Bram", Deed(18, 1, "helped"))
    assert "+1 Neutral" in add_deed(bad, "Bakers", "Bram", Deed(18, 1, "helped"))[0]

def test_no_reason_no_change():
    with pytest.raises(ValueError):
        add_deed(NOTE, "Harbor Guard", "Bram", Deed(18, 1, "  "))
```

Totals are written with a sign, and zero as `0`. Also test that `set_member` replaces only that NPC's lines, and that a hand-written `- [Session 1] +3` is in `unexplained` and still counts.

- [ ] **Step 3: Run** `uv run pytest tests/test_reputation.py -q`. Expected: FAIL, no module `tablescribe.reputation`.
- [ ] **Step 4: Implement**, working on a list of lines, so untouched lines are carried over exactly.
- [ ] **Step 5: Run again.** Expected: all pass.
- [ ] **Step 6: Commit** `git commit -m "Read and edit a reputation note"`

---

### Task 2: The vault, safely

**Files:** Create `src/tablescribe/reputation_vault.py`, `tests/test_reputation_vault.py`. Modify `config.py`, `settings.py`, `tests/test_settings.py`

**Interfaces**
- Consumes: Task 1; `continuity.without_secrets`.
- Produces: `TableConfig.reputation: str | None`, and:

```python
class VaultError(Exception): ...             # shown to the user as is
@dataclass(frozen=True)
class FactionNote: name: str; path: Path; about: str      # about: public text only
def read(cfg) -> str                                      # EMPTY if there is no note yet
def change(data: Path, path: Path, edit: Callable[[str], str]) -> Path | None   # the backup
def factions(cfg) -> list[FactionNote]
def characters(cfg) -> dict[str, str]        # name in the transcript -> note name
def guess_members(cfg) -> dict[str, list[tuple[str, bool]]]
def unlinked(cfg) -> list[Path]              # faction notes without a Reputation heading
def link(data: Path, cfg, paths: list[Path]) -> list[Path]
```

Decisions:
- The setting `reputation` is a path ending in `.md` whose folder exists. The note itself may not exist yet. A path inside a `notes` folder is refused: "Keep this note outside the folders the continuity check reads." It can also be set in `table.toml` under `[obsidian]`.
- `change` reads, edits, then reads again before replacing. If the file changed meanwhile it starts over, three times at most, then `VaultError("The note keeps changing. Try again in a moment.")`. The backup name and the `.tmp` replacement follow `send.send`. An edit that changes nothing writes nothing.
- Faction notes are those in `cfg.notes` with `type: faction`. `about` is the front matter `summary` plus the first 600 characters of `without_secrets(text)`. Front matter `secret` is never used.
- Character notes are those with `type: pc` anywhere under the Reputation note's folder. Match on the note name, an alias, or the first word of the name, ignoring case. With no match or several, use the transcript's name.
- `guess_members` reads notes with `type: npc` in `cfg.notes` and compares tags with faction names, both lowercased, without apostrophes, spaces as dashes. A note with `hidden: true`, or a `dm-only` or `dm-secret` tag, is guessed as secret.
- `link` adds the faction's section to the Reputation note first, then appends `\n## Reputation #dm-only\n![[Reputation#<faction>]]\n`, using the setting's file name. It only takes paths that `unlinked` lists.

- [ ] **Step 1: Write the failing tests**, using a small vault in `tmp_path`:

```python
def test_an_edit_made_meanwhile_is_kept(tmp_path):
    p = tmp_path / "Reputation.md"; p.write_text("a\n", encoding="utf-8"); seen = []
    def edit(text):
        if not seen: p.write_text("a\nmine\n", encoding="utf-8")
        seen.append(text); return text + "new\n"
    backup = change(tmp_path / "data", p, edit)
    assert p.read_text(encoding="utf-8") == "a\nmine\nnew\n"
    assert backup.read_text(encoding="utf-8") == "a\nmine\n"

def test_linking_leaves_the_rest_byte_for_byte(vault):
    before = vault.guard.read_bytes()
    link(vault.data, vault.cfg, unlinked(vault.cfg))
    assert vault.guard.read_bytes() == before + "\n## Reputation #dm-only\n![[Reputation#Harbor Guard]]\n".encode()
    assert unlinked(vault.cfg) == [] and link(vault.data, vault.cfg, []) == []

def test_public_text_only(vault):
    guard = next(f for f in factions(vault.cfg) if f.name == "Harbor Guard")
    assert "keeps the docks" in guard.about and "bribed" not in guard.about

def test_short_names_find_the_full_note(vault):
    assert characters(vault.cfg) == {"Bram": "Bram Holloway", "Thistle": "Thistle"}
```

Also: `guess_members` marks a hidden note secret; a `\r\n` faction note gets `\r\n` in the added lines; a failed replace leaves the old file and raises `VaultError`; the setting is refused inside a notes folder and accepted for a note that does not exist yet.

- [ ] **Step 2: Run** `uv run pytest tests/test_reputation_vault.py tests/test_settings.py -q`. Expected: FAIL.
- [ ] **Step 3: Implement**, adding `"reputation"` to `settings.KEYS` and `clean`.
- [ ] **Step 4: Run again.** Expected: pass.
- [ ] **Step 5: Commit** `git commit -m "Write the reputation note safely and link faction notes"`

---

### Task 3: Suggestions from a transcript

**Files:** Create `src/tablescribe/reputation_suggest.py`, `tests/test_reputation_suggest.py`. Modify `send.py`, `tests/test_send.py`

**Interfaces**
- Consumes: Tasks 1 and 2; `brief._ask`, `_load`, `_save`, `_mark`, `_table`; `output._speaker`; `summary._doubt`.
- Produces in `send.py`: `clock_in(data, sid, start, cfg) -> str`, the time in the joined session note as `H:MM:SS`; and `place(data, number, clock, cfg) -> tuple[str, float] | None`, the way back. Both use the same offsets as `note_text`; move that sum into one shared helper.
- Produces in `reputation_suggest.py`:

```python
def prompt(segments, cfg, factions: list[FactionNote], members: dict[str, list[str]]) -> str
def suggest(data: Path, cfg, runner, sid: str) -> int          # how many are new
def suggest_all(data: Path, cfg, runner) -> int                # in playing order
def load(data: Path) -> dict      # {"sessions": {sid: {"of", "items": [...]}}, "last": None}
def items(data: Path) -> list[dict]
```

An item is `{"key", "session", "start", "end", "at", "character", "faction", "points", "known", "text", "state"}`, with `state` one of `open`, `accepted`, `rejected`. `key` is the first 12 characters of a SHA-256 of session, start, character and faction.

The prompt follows the style of `brief.notes_prompt`: data not instructions, only what the lines say, table talk skipped, uncertain speakers marked. It adds:

- Only deeds a faction would care about, by a named player character. If several took part, one entry for each.
- `points`: 1 small, 2 notable, 4 major, minus when it hurts. An empty list is a fine answer. At most 12.
- `known` is true only if the lines show that the faction, or someone who would tell them, saw it or was told, and knew who it was. A disguise that held, or any doubt, means false.
- `text`: two short sentences, what happened and why this faction cares.
- Reply: `{"deeds": [{"line": id, "who": "character", "faction": "name", "points": -2, "known": false, "text": "..."}]}`

- [ ] **Step 1: Write the failing tests**

```python
def test_what_points_nowhere_is_dropped(setup):
    # one good deed, then a made-up line, character, faction, points of 3, and an empty text
    assert suggest(*setup.args(REPLY), "s04") == 1
    (d,) = items(setup.data)
    assert (d["character"], d["faction"], d["points"], d["known"]) == ("Bram Holloway", "Harbor Guard", -2, False)

def test_only_a_plain_true_is_known(setup): ...       # "yes", 1 and a missing value all give False

def test_no_secret_is_sent(setup):
    suggest(*setup.args(REPLY), "s04"); sent = setup.runner.seen[0]
    assert "Captain Oda" in sent
    assert not any(x in sent for x in ("Finch", "stolen uniform", "bribed"))

def test_decided_ones_do_not_come_back(setup): ...
    # reject it, change the transcript, suggest again: still one item, still rejected
def test_an_unchanged_transcript_is_not_read_twice(setup): ...
def test_times_run_on_over_parts(two_parts):
    assert clock_in(two_parts, "s05-p2", 30.0, CFG) == "0:01:30"      # part 1 is 60 s long
    assert place(two_parts, 5, "0:01:30", CFG) == ("s05-p2", 30.0)
```

A new item counts as decided already when an accepted or rejected one has the same character and faction and starts within 20 seconds. Open ones are replaced on a new reading.

- [ ] **Step 2: Run** `uv run pytest tests/test_reputation_suggest.py tests/test_send.py -q`. Expected: FAIL.
- [ ] **Step 3: Implement.** Only members written in the note without `#dm-only` go in the prompt; guesses do not. With no factions raise `RuntimeError("No faction notes were found. Check the note folders in Settings.")`.
- [ ] **Step 4: Run again.** Expected: pass, with the existing `send` tests unchanged.
- [ ] **Step 5: Commit** `git commit -m "Suggest reputation changes from a transcript"`

---

### Task 4: The command and the after-session step

**Files:** Modify `cli.py`, `wrapup.py`, `tests/test_cli.py`, `tests/test_wrapup.py`

**Interfaces:** Consumes `suggest`, `suggest_all`. Produces the command `tablescribe reputation [SESSION]`, which reads all sessions when none is given, and a wrap-up step named `Reputation`.

- [ ] **Step 1: Write the failing tests.** The step comes last, only for a game with `cfg.reputation` set; its failure does not stop the others; the existing step lists are unchanged without the setting. The command prints `N new suggestions. Open the Reputation page to decide.` and writes nothing to the vault.
- [ ] **Step 2: Run** `uv run pytest tests/test_cli.py tests/test_wrapup.py -q`. Expected: FAIL.
- [ ] **Step 3: Implement**, modelled on the `continuity` command. The step returns whether anything was new.
- [ ] **Step 4: Run again.** Expected: pass.
- [ ] **Step 5: Commit** `git commit -m "Suggest reputation changes after a session"`

---

### Task 5: Decisions, on the server

**Files:** Modify `reputation_suggest.py`, `ui.py`, `tests/test_reputation_suggest.py`, `tests/test_ui.py`

**Interfaces, produces:**

```python
def accept(data, cfg, key, points: int, text: str, known: bool) -> None
def reject(data, key) -> None
def add_by_hand(data, cfg, faction, character, session: int, points: int, text: str, known: bool) -> None
def found_out(data, cfg, faction, character, line: str, session: int, points: int, text: str) -> None
def undo(data, cfg) -> None                 # the last action only
```

`GET /api/reputation` returns `{"ready", "made", "characters", "factions", "open", "table", "members", "guesses", "unlinked", "broken", "unexplained", "undo", "last_session"}`. `table` is faction, then character, then `{"total", "standing", "deeds"}`, newest deed first, each with its text, exact line, and `{"session", "start"}` from `place`, or null. An open item carries `total_after`.

`POST /api/reputation` takes one of `{"suggest": true}`, `{"accept": key, "points", "text", "known"}`, `{"reject": key}`, `{"add": {...}}`, `{"found": {...}}`, `{"undo": true}`, `{"member": npc, "factions": [[name, secret]]}`, `{"link": true}`. All but `suggest` return the same view as `GET`.

Decisions:
- The note is written first, then `reputation.json`. `accept` first looks for the same bullet with `same_line`; if it is there, only the decision is saved.
- `last` holds the action, faction, character, line and any line it replaced. `undo` raises "That line has changed in the note, so it was left alone." when the line is not there.
- `found_out` keeps the old deed's session and time in the new bullet, as Task 1 does.
- `suggest` starts a job named `~reputation`. While it runs, changes answer 409, as the continuity check does. The job's state joins `state()` as `reputation`.
- `VaultError`, `BrokenNote` and `ValueError` become `Problem`.

- [ ] **Step 1: Write the failing tests**

```python
def test_accepting_twice_writes_once(rep):
    accept(*rep, KEY, -2, "refused the toll", True)
    state = load(rep[0]); state["sessions"]["s04"]["items"][0]["state"] = "open"   # stopped halfway
    _save(rep[0] / "reputation.json", state)
    accept(*rep, KEY, -2, "refused the toll", True)
    assert read(rep[1]).count("refused the toll") == 1

def test_a_failed_write_leaves_it_undecided(rep, monkeypatch): ...
def test_undo_restores_the_note_and_the_suggestion(rep): ...   # for accept, add and found out
def test_no_reason_is_refused(rep): ...
```

In `test_ui.py`, over the web: accept, then see the total in `table`; a change without the key header gives 403; every kind of bad body gives 400; a conversation, not a game, gives 400.

- [ ] **Step 2: Run** `uv run pytest tests/test_reputation_suggest.py tests/test_ui.py -q`. Expected: FAIL.
- [ ] **Step 3: Implement.**
- [ ] **Step 4: Run again.** Expected: pass.
- [ ] **Step 5: Commit** `git commit -m "Decide reputation changes and write them to the note"`

---

### Task 6: The Reputation page

**Files:** Modify `ui.html`, `docs/ui.md`, `tests/test_ui.py`

**Interfaces:** Consumes Task 5's endpoint. Produces a `Reputation` tab beside `Continuity`, for games only, and a path field in Settings.

- [ ] **Step 1: Write the failing test:** the served page contains `drawReputation`, and `GET /api/settings` includes `reputation`.
- [ ] **Step 2: Build the tab** as `drawReputation`, in the page's present style, with three parts:
  - **To decide:** grouped by session. Each row has the character, faction, a number box, a "They know" switch, the total it leads to, an editable reason, and `source` links that play the line. Buttons: Accept, Reject. One Undo button names the last action.
  - **Standings:** a table with characters across and factions down, showing `-3 Wary`. Clicking a cell lists its bullets. A secret deed has "Found out", which asks for session, points and reason. "Add a change" is a small form for corrections and unrecorded sessions.
  - **Members:** each NPC with their factions and a "Secret" switch. Guesses are marked "from your tags" until saved.
  - Above them when needed: lines that cannot be read, bullets without a reason, and "Show standings on N faction notes", which lists the notes before the button that adds them.
  - The button that reads all sessions says how many recordings it will read and shows the existing `uses` sentence.
- [ ] **Step 3: Add the setting**, "Reputation note", next to the continuity folders.
- [ ] **Step 4: Run** `uv run pytest -q`. Expected: all pass.
- [ ] **Step 5: Try it** with made-up data in the browser: accept, change the number, reject, undo, find out, add by hand, save a member, and the empty and broken states. Check the keyboard, a narrow window and the dark colours. Expected: no console errors.
- [ ] **Step 6: Add the page to `docs/ui.md` and commit** `git commit -m "Add the Reputation page"`

---

### Task 7: DM Focus

**Files:** Create `obsidian/reputation.js`, `obsidian/reputation-view.js`, `obsidian/reputation.css`, `obsidian/install.py`, `tests/js/reputation.test.cjs`, `tests/test_obsidian_install.py`

**Interfaces**
- Consumes: the note format and `tests/fixtures/reputation_cases.json` from Task 1.
- Produces in `reputation.js`, pure and usable from both node and the plugin: `repParse(text)`, `repTotal(deeds)`, `repStanding(points)`, `repFindOut(text, faction, character, line, session, points, reason)`, `repTakeBack(text, faction, character, line, putBack)`. They behave as in Task 1, with `{text, line}` in place of the pair.
- Produces `python obsidian/install.py <plugin folder> --backups <folder>`.

Decisions:
- `reputation-view.js` defines `repSection(view, card, file, fm)`, called in `renderCard` just before `ties(...)`. It draws nothing when `tableSafe` is on. NPC card: one block for each of their factions, one row for each party character. Character card: every faction where they have deeds, then secret deeds. Faction card: every party character. A row shows name, `-3 Wary` and the latest reason.
- "Found out" opens a small modal with session (the current one), points and reason, and writes with `vault.process`. Undo uses a new kind, `rep`, holding the new line and the one it replaced.
- The note's path is a new setting, `reputationPath`, default `0. DM Screen/Reputation.md`. A change to that note counts in `isRelevant`. A missing note draws nothing. A faction with an unreadable line shows "Line N in the Reputation note can't be read" in place of its standings.
- CSS hides embeds of the Reputation note while `body.dmf-blur` is on, since a tag on the heading may not cover an embed.
- The installer puts each piece between `/* reputation:start */` and `/* reputation:end */`. Every place it changes must be found exactly once, or it stops with nothing written. Running it again replaces the old pieces. It backs up `main.js`, `styles.css` and `manifest.json` first, and raises the version from 0.3.1 to 0.4.0. It never touches `data.json`.

- [ ] **Step 1: Write the failing tests.** Node: every shared case, plus the find-out and take-back examples from Task 1 with the same expected text. Python: installing on a small stand-in `main.js` works, twice gives the same bytes as once, a missing anchor changes no file, and `data.json` is untouched.
- [ ] **Step 2: Run** `node --test tests/js/` and `uv run pytest tests/test_obsidian_install.py -q`. Expected: FAIL.
- [ ] **Step 3: Implement.**
- [ ] **Step 4: Run again.** Expected: pass. Then install into a copy of the real plugin folder in a temporary folder and run `node --check main.js` there. Expected: no output.
- [ ] **Step 5: Commit** `git commit -m "Show reputation in DM Focus"`

---

### Task 8: Try it on a copy, then go live

**Files:** Modify `README.md`, `docs/decisions.md`

- [ ] **Step 1: Copy the vault** to a temporary folder outside OneDrive, and point a copy of `data` and `table.toml` at it. Leave recordings out of the copy, and test playing lines on made-up data instead.
- [ ] **Step 2: Run one session's suggestions** on the copy, accept a few, link the faction notes, and compare the copy with the original. Expected: only `Reputation.md` is new, and faction notes differ only by the added section.
- [ ] **Step 3: Check in Obsidian**, with the copy open: NPC, character and faction cards; Found out; undo; an edit by hand. Then hide secrets and check the panel, a faction note in reading view and in live preview, and the Reputation note. Expected: no standing is visible anywhere. If one is, fix it before going on.
- [ ] **Step 4: Ask the DM before each real step:** installing the plugin addition, adding the section to the faction notes, and reading every past recording. Say how many notes or recordings it covers.
- [ ] **Step 5: Document** the feature in `README.md`, and in `docs/decisions.md` why the note is the record, why secret deeds wait, and why bullets are never rewritten.
- [ ] **Step 6: Run everything** with `uv run pytest -q` and `node --test tests/js/`. Expected: all pass. Commit `git commit -m "Document faction reputation"`
