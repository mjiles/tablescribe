"""Compare the characters found in transcripts with an index note kept by hand.

Only reads the note, and nothing in it leaves this computer."""
from __future__ import annotations

import re
from difflib import SequenceMatcher
from pathlib import Path

LINK = re.compile(r"\[\[([^\[\]|#]+)(?:#[^\[\]|]*)?(?:\|([^\[\]]+))?\]\]")
SINGLE = re.compile(r"(?<!\[)\[([^\[\]|]+)\](?![\](])")
ALIKE = 0.78  # spelling likeness worth asking about
_SMALL = {"the", "of", "a", "an", "and", "lord", "lady", "captain", "king", "queen", "sir"}


def read_index(path: Path) -> list[str]:
    """The names in the note, once each: list entries and their other names, not headings."""
    out: dict[str, str] = {}
    for line in Path(path).read_text(encoding="utf-8-sig").splitlines():
        if line.lstrip().startswith("#"):
            continue
        m = LINK.search(line) or SINGLE.search(line)  # the first one is the entry itself
        if not m or line[:m.start()].strip(" \t-*+>_"):
            continue  # a mention inside a description
        for name in m.groups():
            if name and name.strip():
                out.setdefault(name.strip().casefold(), name.strip())
    return list(out.values())


def _words(name: str) -> set[str]:
    return {w for w in re.findall(r"[^\W\d_]+", name.casefold()) if w not in _SMALL}


def compare(found: list[str], index: list[str], settled: set[str]) -> dict[str, dict]:
    """name -> {"is": "same"} it is in the index; {"is": "short", "of": one name} it is the
    short form of one entry; {"is": "ask", "of": names} it may be one of these;
    {"is": "new"}. Descriptions ("guard", "Harbor clerk") are left out. `settled`: said to be nobody else."""
    known = {n.casefold() for n in index}
    words = {n: _words(n) for n in index}
    out: dict[str, dict] = {}
    for name in found:
        mine = _words(name)
        last = name.split()[-1:]
        if not name[:1].isupper() or not mine or (len(name.split()) > 1 and last[0][0].islower()):
            continue  # a description, not a name
        if name.casefold() in known:
            out[name] = {"is": "same"}
            continue
        if name.casefold() in settled:
            out[name] = {"is": "new"}
            continue
        longer = [n for n in index if mine < words[n] or mine == words[n]]
        if len(longer) == 1:
            out[name] = {"is": "short", "of": longer}
            continue
        first = re.findall(r"[^\W\d_]+", name.casefold())

        def like(n: str) -> float:
            score = SequenceMatcher(None, name.casefold(), n.casefold()).ratio()
            if len(first) == 1:  # one word may be a misheard first or last name
                score = max([score, *(SequenceMatcher(None, first[0], w).ratio() for w in words[n])])
            return max(score, 0.9 if len(first) > 1 and first[0] in words[n]
                       and first[0] not in _SMALL else 0.0)
        near = longer or [n for n in sorted(index, key=like, reverse=True) if like(n) >= ALIKE]
        out[name] = {"is": "ask", "of": near[:3]} if near else {"is": "new"}
    return out
