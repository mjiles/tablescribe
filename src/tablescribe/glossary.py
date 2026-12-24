"""Import note names from an Obsidian vault as glossary candidates."""
from __future__ import annotations

import re
from collections import Counter
from pathlib import Path

from tablescribe.config import TableConfig
from tablescribe.models import load_segments
from tablescribe.send import session_number

SKIP_DIRS = {".obsidian"}
NAMES_CHARS = 430  # about 150 of the ~220 tokens the transcriber has room for
ORDINARY = 0.5     # heard in lower case this often: a word, not a name
_WORD = re.compile(r"[A-Za-z][A-Za-z'\u2019-]*")


def key_names(data: Path, cfg: TableConfig, but: str | None = None,
              limit: int = NAMES_CHARS) -> list[str]:
    """The names worth telling the transcriber about: the characters, then the glossary
    names said most in finished sessions, the latest counting most. A glossary entry
    that is really an everyday word ("Path") is left out, or it would be heard everywhere."""
    pcs = list(dict.fromkeys(cfg.players.values()))
    root = Path(data) / "sessions"
    texts, low, high = [], Counter(), Counter()
    for path in sorted(root.glob("*/labeled.json")):
        if path.parent.name == but:
            continue
        segs = load_segments(path)
        words = [w for s in segs for w in _WORD.findall(s.text)]
        texts.append((session_number(path.parent.name) or 0, " " + " ".join(words).lower() + " "))
        for s in segs:
            for w in _WORD.findall(s.source_text or s.text):
                (low if w[0].islower() else high)[w.lower()] += 1
    last = max((n for n, _ in texts), default=0)

    def ordinary(w: str) -> bool:
        return low[w.lower()] > ORDINARY * (low[w.lower()] + high[w.lower()])

    def said(name: str) -> float:
        look = " " + " ".join(_WORD.findall(name)).lower() + " "
        return sum(t.count(look) * 0.5 ** ((last - n) / 5) for n, t in texts)

    score: Counter = Counter()
    whole = {g.lower() for g in [*pcs, *cfg.glossary]}
    for g in dict.fromkeys(cfg.glossary):
        parts = _WORD.findall(g)
        if not parts or g in pcs or (len(parts) == 1 and ordinary(parts[0])):
            continue
        score[g] = said(g)
        for w in parts if len(parts) > 1 else []:  # "Colm Oakley" is mostly called "Colm"
            if (len(w) > 3 and w[0].isupper() and w.lower() not in whole and not ordinary(w)
                    and (n := said(w)) > 2 * score[g]):
                score[w], score[g] = n, 0.0
    ranked = [g for g, v in score.most_common() if v > 0] if texts else list(score)
    out, size = [], 0
    for name in [*pcs, *ranked]:
        size += len(name) + 2
        if size > limit:
            break
        out.append(name)
    return out


def _skipped_name(stem: str) -> bool:
    return stem[:1].isdigit() or stem.startswith("Session ")


def import_vault_names(vault: Path, folders: list[str] | None = None) -> list[str]:
    """Return sorted, unique note names (filenames without .md) from the vault.

    Skips the .obsidian folder, any folder whose name starts with "z_" (at any
    depth), and notes whose name starts with a digit or "Session ". If folders is given, only those top-level folders are
    searched; otherwise the whole vault is.
    """
    roots = [vault / f for f in folders] if folders is not None else [vault]
    names: set[str] = set()
    for root in roots:
        if not root.is_dir():
            continue
        for path in root.rglob("*.md"):
            if not path.is_file():
                continue
            rel_parts = path.relative_to(vault).parts
            folder_parts = rel_parts[:-1]
            if any(part in SKIP_DIRS or part.startswith("z_") for part in folder_parts):
                continue
            stem = path.stem
            if _skipped_name(stem):
                continue
            names.add(stem)
    return sorted(names)
