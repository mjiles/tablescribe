"""Character voices: short clips of how the DM played each NPC, from past sessions."""
from __future__ import annotations

import json
from collections import Counter, defaultdict
from pathlib import Path

from tablescribe.flags import is_reviewed
from tablescribe.models import Segment, load_segments

MIN_S, MAX_S, MIN_WORDS, FULL_WORDS = 2.5, 15.0, 5, 25
CLIPS = 6


def load_notes(data: Path) -> dict:
    """The user's own choices: {"same": {name: other name}, "pins":
    [[session, start]], "own": names that are nobody in the index}."""
    try:
        notes = json.loads((Path(data) / "characters.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        notes = {}
    return {"same": dict(notes.get("same", {})), "own": list(notes.get("own", [])), "pins": [list(p) for p in notes.get("pins", [])]}


def save_notes(data: Path, notes: dict) -> None:
    path = Path(data) / "characters.json"
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(notes, indent=2, ensure_ascii=False), encoding="utf-8")
    tmp.replace(path)


def _clean(s: Segment) -> bool:
    return (is_reviewed(s) and s.confirmed or not s.flags) and s.end - s.start >= MIN_S \
        and len(s.text.split()) >= MIN_WORDS


def _spread(clips: list[tuple[str, Segment]], pins: set) -> list[tuple[str, Segment]]:
    """Pinned first, then the best of each session in turn, so the clips vary."""
    def quality(c):
        s = c[1]
        # more speech shows the voice better, up to a point
        return (not s.confirmed, s.end - s.start > MAX_S,
                -min(len(s.text.split()), FULL_WORDS), s.start)

    pinned = [c for c in clips if (c[0], c[1].start) in pins]
    by_session: dict[str, list] = defaultdict(list)
    for c in sorted((c for c in clips if c not in pinned), key=quality):
        by_session[c[0]].append(c)
    rest, queues = [], list(by_session.values())
    while any(queues):
        for q in queues:
            if q:
                rest.append(q.pop(0))
    return pinned + rest


def collect(data: Path, dm: str) -> list[dict]:
    """Every NPC the DM voiced, most lines first, with clips worth hearing."""
    notes = load_notes(data)
    same = {k.casefold(): v for k, v in notes["same"].items()}
    pins = {(p[0], p[1]) for p in notes["pins"]}
    spelled: dict[str, Counter] = defaultdict(Counter)
    lines: dict[str, list[tuple[str, Segment]]] = defaultdict(list)
    for path in sorted((Path(data) / "sessions").glob("*/labeled.json")):
        for s in load_segments(path):
            if s.person == dm and (s.role or "").startswith("npc:"):
                name = s.role[4:]
                name = same.get(name.casefold(), name)
                spelled[name.casefold()][name] += 1
                lines[name.casefold()].append((path.parent.name, s))
    names = {k: c.most_common(1)[0][0] for k, c in spelled.items()}
    out = []
    for k, found in lines.items():
        clips = [c for c in found if _clean(c[1])
                 or (c[0], c[1].start) in pins]
        # "Colm" next to exactly one "Colm Something": probably the same, but ask
        longer = [n for j, n in names.items() if j != k and j.split()[0] == k]
        out.append({
            "name": names[k], "joined": [a for a, b in notes["same"].items() if b.casefold() == k],
            "lines": len(found), "sessions": len({c[0] for c in found}),
            "maybe": longer[0] if len(longer) == 1 and names[k][:1].isupper() else None,
            "clips": [{"session": sid, "line": s.id, "start": s.start, "end": s.end,
                       "text": s.text, "pinned": (sid, s.start) in pins}
                      for sid, s in _spread(clips, pins)[:CLIPS * 3]]})
    return sorted(out, key=lambda c: (-c["lines"], c["name"]))
