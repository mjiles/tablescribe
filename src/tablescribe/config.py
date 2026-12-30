"""Group configuration (what kind of group, who is in it, names to listen for)."""
from __future__ import annotations

import re
import tomllib
from dataclasses import dataclass, field
from pathlib import Path

from tablescribe.kinds import KINDS, Kind


@dataclass
class TableConfig:
    host: str = ""  # who runs it: the meeting's host, the interviewer, the game master
    players: dict[str, str] = field(default_factory=dict)  # everyone else -> character, or ""
    glossary: list[str] = field(default_factory=list)
    transcripts: str | None = None  # folder in an Obsidian vault for `send`
    part_order: list[str] = field(default_factory=list)  # recordings of one session, first to last
    kind: str = "conversation"
    npc_index: str | None = None  # a note listing the game's characters
    notes: list[str] = field(default_factory=list)  # folders of notes the continuity check may send
    reputation: str | None = None  # the note with each character's standing with each faction
    naming: str = "normal"   # how sure to be before naming someone; see settings.NAMING
    sharing: str = "normal"  # how readily a line counts as several people; see settings.SHARING
    even: bool = True        # play everyone back about equally loud
    volume: dict[str, float] = field(default_factory=dict)  # person -> dB on top of that

    @property
    def words(self) -> Kind:
        return KINDS[self.kind]

    @property
    def game(self) -> bool:
        return self.words.game

    @property
    def people(self) -> list[str]:
        return list(dict.fromkeys(p for p in (self.host, *self.players) if p))


def load_table_config(path: Path) -> TableConfig:
    with open(path, "rb") as f:
        data = tomllib.load(f)
    # `dm` came first, when this was only for games; it still means a game
    kind = data.get("kind", "game" if "dm" in data else "conversation")
    if kind not in KINDS:
        raise ValueError(f"kind must be one of {', '.join(KINDS)}, not {kind!r}")
    others = {**dict.fromkeys(data.get("people", []), ""), **data.get("players", {})}
    vault = data.get("obsidian", {})
    return TableConfig(
        kind=kind,
        host=data.get("host", data.get("dm", "")),
        players=others,
        glossary=list(data.get("glossary", [])),
        transcripts=vault.get("transcripts"),
        part_order=list(vault.get("part_order", [])),
        npc_index=vault.get("npc_index"),
        notes=list(vault.get("notes", [])),
        reputation=vault.get("reputation"),
    )


def describe(cfg: TableConfig) -> str:
    """Who is in the group, for a prompt."""
    who = "\n".join(f"- {p} plays {c}" if c else f"- {p}" for p, c in cfg.players.items()) or "- (none)"
    if cfg.game:
        return f"The DM is {cfg.host}. Players and their characters:\n{who}\n"
    lead = f"The {cfg.words.host.lower() or 'host'} is {cfg.host}. " if cfg.host else ""
    return f"{lead}{'The others' if cfg.host else 'The people'}:\n{who}\n"


def _quote(s: str) -> str:
    out = ['"']
    for ch in s:
        if ch in '"\\':
            out.append("\\" + ch)
        elif ch == "\n":
            out.append("\\n")
        elif ord(ch) < 0x20 or ord(ch) == 0x7F:
            out.append(f"\\u{ord(ch):04x}")
        else:
            out.append(ch)
    out.append('"')
    return "".join(out)


def _array_end(text: str, i: int) -> int:
    """Index just past the `]` closing the array whose contents start at i."""
    quote = None
    while i < len(text):
        c = text[i]
        if quote:
            if quote == '"' and c == "\\":
                i += 1
            elif c == quote:
                quote = None
        elif c in "\"'":
            quote = c
        elif c == "#":
            while i < len(text) and text[i] != "\n":
                i += 1
        elif c == "]":
            return i + 1
        i += 1
    raise ValueError("unterminated glossary array")


def save_glossary(path: Path, names: list[str]) -> None:
    """Rewrite only the top-level `glossary` array, leaving the rest of the file as is.

    tomllib cannot write, so this replaces just that key's text (or inserts it
    before the first table), then re-parses to check nothing else changed.
    """
    path = Path(path)
    text = path.read_text(encoding="utf-8")
    before = tomllib.loads(text)
    new = "glossary = [" + ", ".join(_quote(n) for n in names) + "]"
    m = re.search(r"^glossary[ \t]*=[ \t]*\[", text, re.MULTILINE)
    if m:
        out = text[:m.start()] + new + text[_array_end(text, m.end()):]
    else:
        t = re.search(r"^\[", text, re.MULTILINE)
        if t:
            out = text[:t.start()] + new + "\n\n" + text[t.start():]
        else:
            out = text + ("" if text.endswith("\n") or not text else "\n") + new + "\n"
    after = tomllib.loads(out)  # raises if we broke the file
    expected = dict(before)
    expected["glossary"] = list(names)
    if after != expected:
        raise ValueError("refusing to write table.toml: rewrite changed other settings")
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(out, encoding="utf-8")
    tmp.replace(path)
