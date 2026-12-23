"""Core data types and JSON (de)serialisation."""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path


@dataclass
class Word:
    start: float
    end: float
    text: str
    prob: float


@dataclass
class Turn:
    start: float
    end: float
    cluster: str


@dataclass
class Segment:
    id: int
    start: float
    end: float
    text: str
    cluster: str | None
    person: str | None = None
    person_score: float | None = None
    # "narration", "npc:<Name>", "pc:<Name>", "ooc", or None
    role: str | None = None
    flags: list[str] = field(default_factory=list)
    confirmed: bool = False
    # The words as transcribed, before the role pass or review edited `text`.
    # Used to recognise the same line after a re-run (ids are list positions).
    source_text: str | None = None


def save_json(path: Path, items: list) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps([asdict(i) for i in items], indent=2), encoding="utf-8")
    tmp.replace(path)  # atomic: an interrupted write never leaves a half file


def _load(path: Path, cls: type) -> list:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    return [cls(**d) for d in data]


def load_segments(path: Path) -> list[Segment]:
    return _load(path, Segment)


def load_words(path: Path) -> list[Word]:
    return _load(path, Word)


def load_turns(path: Path) -> list[Turn]:
    return _load(path, Turn)
