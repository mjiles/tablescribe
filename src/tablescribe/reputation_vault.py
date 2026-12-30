"""The reputation note and the notes around it: finding them, and changing them safely.

Every change reads the note again first, keeps a copy of the old one, and replaces the
file in one step, because the host may have it open in Obsidian."""
from __future__ import annotations

import re
from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

from tablescribe.config import TableConfig
from tablescribe.continuity import without_secrets
from tablescribe.reputation import EMPTY, add_faction

ABOUT = 600     # letters of a faction's public text that are used
TRIES = 3
_HEADING = re.compile(r"^#{1,6}\s+Reputation\b", re.I | re.M)


class VaultError(RuntimeError):
    """An expected failure, shown to the user as is."""


@dataclass(frozen=True)
class FactionNote:
    name: str
    path: Path
    about: str      # nothing that is marked as secret


def _path(cfg: TableConfig) -> Path:
    if not cfg.reputation:
        raise VaultError("Choose where the reputation note goes in Settings first.")
    return Path(cfg.reputation)


def _bytes(path: Path) -> bytes | None:
    try:
        return path.read_bytes()
    except FileNotFoundError:
        return None
    except OSError as e:
        raise VaultError(f"{path.name} could not be read ({type(e).__name__}).") from None


def _text(raw: bytes | None, path: Path) -> str:
    try:
        return EMPTY if raw is None else raw.decode("utf-8")
    except UnicodeDecodeError:
        raise VaultError(f"{path.name} is not a text note that can be read.") from None


def read(cfg: TableConfig) -> str:
    path = _path(cfg)
    return _text(_bytes(path), path)


def change(data: Path, path: Path, edit: Callable[[str], str]) -> Path | None:
    """Apply `edit` to the note as it is now. Returns the copy of the old one, if there was one."""
    for _ in range(TRIES):
        old = _bytes(path)
        new = edit(_text(old, path)).encode("utf-8")
        if new == old:
            return None
        backup, tmp = None, path.with_suffix(".tmp")
        try:
            if old is not None:
                keep = Path(data) / "obsidian-backups"
                keep.mkdir(parents=True, exist_ok=True)
                backup = keep / f"{path.stem} {datetime.now():%Y-%m-%d %H%M%S %f}.md"
                backup.write_bytes(old)
            tmp.write_bytes(new)
            if _bytes(path) != old:     # changed in Obsidian meanwhile: start from that
                tmp.unlink()
                if backup:
                    backup.unlink()
                continue
            tmp.replace(path)
        except OSError as e:
            tmp.unlink(missing_ok=True)
            raise VaultError(f"The note could not be saved ({type(e).__name__}). "
                             "If it is open somewhere else, close it and try again.") from None
        return backup
    raise VaultError("The note keeps changing. Try again in a moment.")


def _front(text: str) -> str:
    text = text.lstrip("\ufeff").replace("\r\n", "\n")
    return text[4:].split("\n---", 1)[0] if text.startswith("---\n") and "\n---" in text[4:] else ""


def _one(front: str, key: str) -> str:
    m = re.search(rf"^{key}:[ \t]*(.*)$", front, re.M)
    return m[1].strip().strip("\"'") if m else ""


def _many(front: str, key: str) -> list[str]:
    m = re.search(rf"^{key}:[ \t]*(.*(?:\n[ \t]*-[ \t].*)*)", front, re.M)
    if not m:
        return []
    first, *rest = m[1].split("\n")
    out = [*first.strip().strip("[]").split(","), *(r.strip()[1:] for r in rest)]
    return [v for x in out if (v := x.strip().strip("\"'"))]


def _notes(folders: list[str | Path], kind: str) -> list[tuple[Path, str, str]]:
    """(path, front matter, text) of every note of this type."""
    out = {}
    for folder in folders:
        for path in sorted(Path(folder).rglob("*.md")):
            if any(p.startswith(".") for p in path.relative_to(folder).parts):
                continue
            try:
                text = path.read_bytes().decode("utf-8")
            except (OSError, UnicodeDecodeError):
                continue
            front = _front(text)
            if _one(front, "type").casefold() == kind:
                out[path] = (path, front, text)
    return list(out.values())


def _hidden(front: str, text: str) -> bool:
    """The whole note is marked as secret, in any of the ways a note can be."""
    return _one(front, "hidden").casefold() == "true" or not without_secrets(text) \
        or bool({"dm-only", "dm-secret"} & {_tag(t.lstrip("#")) for t in _many(front, "tags")})


def factions(cfg: TableConfig) -> list[FactionNote]:
    out = []
    for path, front, text in _notes(cfg.notes, "faction"):
        public = without_secrets(text)
        about = f"{_one(front, 'summary')} {public[:ABOUT]}" if not _hidden(front, text) else ""
        out.append(FactionNote(path.stem, path, " ".join(about.split())))
    return out


def _sheets(cfg: TableConfig) -> list[tuple[str, set[str]]]:
    """(name of the note, everything the character is called) for each player character."""
    return [(path.stem, {n.casefold() for n in (path.stem, path.stem.split()[0], *_many(front, "aliases"))})
            for path, front, _ in _notes([_path(cfg).parent], "pc")]


def characters(cfg: TableConfig) -> dict[str, str]:
    """What a character is called in the transcripts -> the name of their note."""
    found, out = _sheets(cfg), {}
    for name in filter(None, cfg.players.values()):
        fits = [note for note, names in found if name.casefold() in names]
        out[name] = fits[0] if len(fits) == 1 else name
    return out


def nicknames(cfg: TableConfig) -> dict[str, str]:
    """Anything a character is called, in small letters -> the name of their note. A name two
    of them share is left out."""
    found = _sheets(cfg)
    out = {n: note for note, names in found for n in names if sum(n in other for _, other in found) == 1}
    return out | {note.casefold(): note for note, _ in found}


def _tag(name: str) -> str:
    return re.sub(r"\s+", "-", re.sub("['\u2019]", "", name.casefold()).strip())


def guess_members(cfg: TableConfig) -> dict[str, list[tuple[str, bool]]]:
    """Each NPC's factions, from the tags of their note. Only a guess until the host agrees."""
    known = {_tag(f.name): f.name for f in factions(cfg)}
    out = {}
    for path, front, text in _notes(cfg.notes, "npc"):
        tags = [_tag(t) for t in _many(front, "tags")]
        secret = _hidden(front, text)
        if mine := [(known[t], secret) for t in dict.fromkeys(tags) if t in known]:
            out[path.stem] = mine
    return out


def unlinked(cfg: TableConfig) -> list[Path]:
    """Faction notes that do not show their part of the reputation note yet."""
    return [path for path, _, text in _notes(cfg.notes, "faction") if not _HEADING.search(text)]


def link(data: Path, cfg: TableConfig, paths: list[Path]) -> list[Path]:
    """Add the live view of the reputation note to the end of these faction notes."""
    note, todo = _path(cfg), [p for p in unlinked(cfg) if p in paths]
    for path in todo:
        change(data, note, lambda t, name=path.stem: add_faction(t, name))

        def add(text: str, name: str = path.stem) -> str:
            nl = "\r\n" if "\r\n" in text else "\n"
            gap = "" if text.endswith("\n") else nl
            return f"{text}{gap}{nl}## Reputation #dm-only{nl}![[{note.stem}#{name}]]{nl}"
        change(data, path, add)
    return todo
