"""Hand-label every line in a time window, blind, as an answer key for `eval`.

Unlike `review`, this shows only the words, never the tool's speaker or role, so
the answers are not anchored on its guess. It never changes the session's labels,
review answers or voice library: answers go to a separate gold file, saved after
every line so a session can be stopped and resumed.
"""
from __future__ import annotations

import json
import math
from dataclasses import asdict
from pathlib import Path
from typing import Callable

import soundfile as sf

from tablescribe.archive import Session
from tablescribe.audio import clip_bounds, read_clip
from tablescribe.config import TableConfig
from tablescribe.evaluate import GoldLine
from tablescribe.models import Segment
from tablescribe.naming import IO
from tablescribe.review import _parse_names, ask_or_replay

UNSURE = "?"         # gold person when the labeler can't tell; not scored
NOBODY = "nobody"    # no real speech on this line
CROSSTALK = "crosstalk"
GUEST = "guest"
CONTEXT_PAD_S = 4.0
REPLAY_KEYS = "r) replay  c) more context"


def _save(out: Path, lines: list[GoldLine]) -> None:
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(out.suffix + ".tmp")
    tmp.write_text(json.dumps([asdict(g) for g in lines], indent=2, ensure_ascii=False),
                   encoding="utf-8")
    tmp.replace(out)


def _ask_role(person: str, cfg: TableConfig, io: IO, keys: dict[str, Callable[[], None]]) -> str:
    if not cfg.game:
        return ""
    if person == cfg.host:
        while True:
            a = ask_or_replay(io, "As what?  1) narration  2) an NPC  3) out of character  "
                                  f"4) not sure  {REPLAY_KEYS} > ", keys)
            if a == "1":
                return "narration"
            if a == "2":
                name = ask_or_replay(io, f"Which NPC? (Enter if unnamed)  {REPLAY_KEYS} > ", keys)
                return f"npc:{name or 'unnamed'}"
            if a == "3":
                return "ooc"
            if a == "4":
                return ""
            io.say("Answer 1, 2, 3 or 4.")
    pc = cfg.players.get(person)
    while True:
        a = ask_or_replay(io, f"As what?  1) in character{f' ({pc})' if pc else ''}  "
                              f"2) out of character  3) not sure  {REPLAY_KEYS} > ", keys)
        if a == "1":
            return f"pc:{pc}" if pc else ""
        if a == "2":
            return "ooc"
        if a == "3":
            return ""
        io.say("Answer 1, 2 or 3.")


def pick_stretch(segments: list[Segment], avoid: set[int], length: float = 360.0,
                 edge: float = 300.0) -> tuple[float, float] | None:
    """The stretch where talk is spread most evenly over the most people, away from the
    start and end and from lines in `avoid` (already heard, so the test would be unfair)."""
    if not segments:
        return None
    segs = sorted(segments, key=lambda s: s.start)
    last = segs[-1].end
    if last < length + 2 * edge:
        edge = 0.0
    best = None
    for first in segs:
        a, b = first.start, first.start + length
        if a < edge or b > last - edge + 1e-6:
            continue
        inside = [s for s in segs if a <= s.start < b]
        if any(s.id in avoid for s in inside):
            continue
        talk: dict[str, float] = {}
        for s in inside:
            if s.person:
                talk[s.person] = talk.get(s.person, 0.0) + s.end - s.start
        total = sum(talk.values()) or 1.0
        spread = -sum(t / total * math.log(t / total) for t in talk.values() if t > 0)
        score = spread * min(1.0, total / (length / 2))
        if best is None or score > best[0]:
            best = (score, a, max(s.end for s in inside))
    return best and (best[1], best[2])


def label_gold(session: Session, segments: list[Segment], cfg: TableConfig, io: IO,
               player: Callable, start_s: float, end_s: float, out: Path,
               pad_s: float = 1.0) -> int:
    """Ask about every line starting in [start_s, end_s); returns lines answered now."""
    members = cfg.people
    gold = [GoldLine(**d) for d in json.loads(out.read_text(encoding="utf-8"))] \
        if out.exists() else []
    done_at = {(g.start, g.end) for g in gold}
    todo = sorted((s for s in segments if start_s <= s.start < end_s
                   and (s.start, s.end) not in done_at), key=lambda s: s.start)
    info = sf.info(session.audio)
    duration = info.frames / info.samplerate
    menu = "  ".join(f"{i}) {m}" for i, m in enumerate(members, 1))

    def play(seg: Segment, pad: float) -> None:
        a, b = clip_bounds(seg.start, seg.end, pad, duration)
        samples, sr = read_clip(session.audio, a, b)
        player(samples, sr)

    answered = 0
    try:
        for n, seg in enumerate(todo, 1):
            io.say(f"{n} of {len(todo)}: {seg.text}")
            play(seg, pad_s)
            person, names = None, None
            while person is None:
                ans = io.ask(f"Who spoke? {menu}  (several: comma-separated)  g) guest  "
                             "n) nobody/noise  ?) can't tell  r) replay  c) more context  "
                             "q) quit > ").strip()
                low = ans.lower()
                if low == "q":
                    return answered
                if low == "r":
                    play(seg, pad_s)
                elif low == "c":
                    play(seg, CONTEXT_PAD_S)
                elif low in ("g", "n", "?"):
                    person = {"g": GUEST, "n": NOBODY, "?": UNSURE}[low]
                else:
                    names = _parse_names(ans, members)
                    if names is None:
                        io.say("Unknown name; use names or numbers from the menu.")
                    else:
                        person = names[0] if len(names) == 1 else CROSSTALK
            role, text = "", seg.text
            keys = {"r": lambda: play(seg, pad_s), "c": lambda: play(seg, CONTEXT_PAD_S)}
            if person not in (UNSURE, NOBODY):
                if names and len(names) == 1:
                    role = _ask_role(person, cfg, io, keys)
                said = ask_or_replay(
                    io, f"What was said? (Enter keeps the text shown)  {REPLAY_KEYS} > ", keys)
                text = said or seg.text
            gold.append(GoldLine(seg.start, seg.end, person, role, text))
            _save(out, gold)
            answered += 1
    except KeyboardInterrupt:
        pass
    return answered
