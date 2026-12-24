"""Save a finished session as one transcript note in an Obsidian vault.

Text only: recordings stay where they are. A session recorded in several parts
becomes one note, with the times running on from part to part."""
from __future__ import annotations

import re
from dataclasses import dataclass, replace
from datetime import datetime
from pathlib import Path

import soundfile as sf

from tablescribe.archive import Session
from tablescribe.config import TableConfig
from tablescribe.models import load_segments
from tablescribe.output import _stamp, to_markdown

_ID = re.compile(r"s0*(\d+)(?:-p(\d+))?(?:-(.+))?")


def title_for(sid: str, word: str = "Session") -> str:
    m = _ID.fullmatch(sid)
    if not m:
        return sid[:1].upper() + sid[1:].replace("-", " ") if word != "Session" else sid
    title = f"{word} {m.group(1)}"
    if m.group(2):
        title += f", part {m.group(2)}"
    return title + (f" ({m.group(3).replace('-', ' ')})" if m.group(3) else "")


class SendError(Exception):
    """An expected failure, shown to the user as is."""


@dataclass
class Sent:
    path: Path
    number: int | None
    parts: list[str]
    changed: bool
    backup: Path | None


def session_number(sid: str) -> int | None:
    m = _ID.fullmatch(sid)
    return int(m.group(1)) if m else None


def parts_of(data: Path, sid: str, order: list[str]) -> list[str]:
    """Every recording of the same session: those in `order` first, then the main
    recording, numbered parts, and anything else by name."""
    number = session_number(sid)
    if number is None:
        raise SendError("This recording has no session number in its name, so DM Focus "
                        "could not tell which session it is.")

    def key(s: str):
        m = _ID.fullmatch(s)
        return (order.index(s) if s in order else len(order), m.group(3) or "", int(m.group(2) or 0))

    return sorted((p.name for p in (Path(data) / "sessions").iterdir()
                   if p.is_dir() and session_number(p.name) == number), key=key)


def groups(data: Path, cfg: TableConfig) -> list[tuple[str, list[str]]]:
    """Finished recordings in the order they happened, parts of one together, each with its
    title. A game goes by session number and leaves out recordings without one."""
    root, word = Path(data) / "sessions", cfg.words.one
    done = sorted(p.name for p in root.iterdir() if Session(p).done("labeled")) if root.is_dir() else []
    numbers = {n: sid for sid in reversed(done) if (n := session_number(sid)) is not None}
    out = [(f"{word} {n}", [s for s in parts_of(data, numbers[n], cfg.part_order) if s in done])
           for n in sorted(numbers)]
    if cfg.game:
        return out
    out += [(title_for(sid, word), [sid]) for sid in done if session_number(sid) is None]

    def when(group) -> float:
        first = Session(root / group[1][0])
        return (first.audio if first.audio.exists() else first.labeled_json).stat().st_mtime
    return sorted(out, key=when) if any(session_number(g[1][0]) is None for g in out) else out


def note_text(data: Path, number: int | None, parts: list[str], word: str = "Session") -> str:
    name = f"{word} {number}" if number is not None else title_for(parts[0], word)
    out = ["---", "type: transcript", *([f"session: {number}"] if number is not None else []),
           "source: tablescribe", "---", f"# {name} transcript", ""]
    offset = 0.0
    for i, sid in enumerate(parts, 1):
        sess = Session(Path(data) / "sessions" / sid)
        if not sess.done("labeled"):
            raise SendError(f"{sid} is part of {word.lower()} {number} and is not finished yet. "
                            "Finish it first, so the note is complete.")
        if len(parts) > 1:
            out += [f"## Part {i} (starts at {_stamp(offset)[1:-1]})", ""]
        segs = [replace(s, start=s.start + offset, end=s.end + offset)
                for s in load_segments(sess.labeled_json)]
        out += [to_markdown(segs)]
        if i < len(parts):
            offset += sf.info(str(sess.audio)).duration
    return "\n".join(out)


def send(data: Path, sid: str, cfg: TableConfig) -> Sent:
    if not cfg.transcripts:
        raise SendError("No vault is set up. Add the transcripts folder to table.toml "
                        "under [obsidian].")
    folder = Path(cfg.transcripts)
    if not folder.is_dir():
        raise SendError(f"The transcripts folder is not there: {folder}")
    number = session_number(sid)
    word = cfg.words.one
    parts = [sid] if number is None and not cfg.game else parts_of(data, sid, cfg.part_order)
    text = note_text(data, number, parts, word)
    name = f"{word} {number}" if number is not None else title_for(sid, word)
    path, backup = folder / f"{name} Transcript.md", None
    if path.exists():
        old = path.read_bytes()
        if old == text.encode("utf-8"):
            return Sent(path, number, parts, False, None)
        keep = Path(data) / "obsidian-backups"
        keep.mkdir(parents=True, exist_ok=True)
        backup = keep / f"{path.stem} {datetime.now():%Y-%m-%d %H%M%S %f}.md"
        backup.write_bytes(old)
    tmp = path.with_suffix(".tmp")
    try:
        tmp.write_bytes(text.encode("utf-8"))
        tmp.replace(path)
    except OSError as e:
        tmp.unlink(missing_ok=True)
        raise SendError(f"The note could not be saved ({type(e).__name__}). "
                        "If it is open somewhere else, close it and try again.") from None
    return Sent(path, number, parts, True, backup)
