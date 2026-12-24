"""Table configuration (who is the DM, who plays whom, glossary names)."""
from __future__ import annotations

import re
import tomllib
from dataclasses import dataclass, field
from pathlib import Path


@dataclass
class TableConfig:
    dm: str
    players: dict[str, str] = field(default_factory=dict)  # person -> character
    glossary: list[str] = field(default_factory=list)
    transcripts: str | None = None  # folder in an Obsidian vault for `send`
    part_order: list[str] = field(default_factory=list)  # recordings of one session, first to last


def load_table_config(path: Path) -> TableConfig:
    with open(path, "rb") as f:
        data = tomllib.load(f)
    return TableConfig(
        dm=data["dm"],
        players=dict(data.get("players", {})),
        glossary=list(data.get("glossary", [])),
        transcripts=data.get("obsidian", {}).get("transcripts"),
        part_order=list(data.get("obsidian", {}).get("part_order", [])),
    )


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
