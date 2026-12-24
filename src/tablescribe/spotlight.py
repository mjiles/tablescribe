"""Who had the spotlight, session by session, from the finished transcripts.

Names are a good guess, not a fact, so everything here is a share or a long gap over
many lines, never a claim about one line. Gaps are counted in game time: breaks and
table talk do not make anyone look quiet."""
from __future__ import annotations

from collections import defaultdict
from pathlib import Path

from tablescribe.archive import Session
from tablescribe.config import TableConfig
from tablescribe.flags import is_reviewed, is_story
from tablescribe.models import Segment, load_segments
from tablescribe.send import parts_of, session_number
from tablescribe.voices import VoiceLibrary

HERE_LINES = 15      # fewer lines than this in a session: probably not there
HERE_SHARE = 0.02    # nor anyone with less than this part of the players' talk
PAUSE_S = 60.0       # a longer time without story counts as this long
REPLY_S = 1.2        # a shorter line from a player does not interrupt the DM
RECENT = 3           # sessions behind "lately"
QUIET = 0.7          # under this part of an even share: quiet
FEW_CLIPS = 15       # a voice known from fewer clips is more often missed


def _maybe(s: Segment) -> set[str]:
    """Everyone who may be talking on a line: a gap must not be a missed name."""
    out = {s.person} if s.person else set()
    for f in s.flags:
        if f.startswith("unclear:"):
            out |= set(f[len("unclear:"):].split("|"))
        elif f.startswith("crosstalk-confirmed:"):
            out |= set(f.split(":", 1)[1].split(","))
    return out


def _one_person(s: Segment) -> bool:
    return s.person is not None and (s.confirmed or not any(
        f in ("several", "crosstalk") or f.startswith(("unclear:", "crosstalk-confirmed:"))
        for f in s.flags))


def _session(parts: list[tuple[str, list[Segment]]], cfg: TableConfig) -> dict:
    solo: dict[str, float] = defaultdict(float)     # clear one-person talk, in the game
    lines: dict[str, int] = defaultdict(int)
    seen: dict[str, tuple[float, str, float]] = {}  # last time heard: (game time, part, seconds)
    gaps: dict[str, dict] = {}
    clock, first = 0.0, None
    run, best = None, None  # the DM talking on: (part, start, end)

    def gap(p: str, sid: str, at: float) -> None:
        was = seen.get(p) or (0.0, first[0], first[1])
        size = clock - was[0]
        if size > gaps.get(p, {"seconds": 0.0})["seconds"]:
            gaps[p] = {"seconds": size, "session": was[1], "start": was[2],
                       "to": sid, "end": at}

    for sid, segs in parts:
        last, run = None, None
        for s in segs:
            long = max(0.0, s.end - s.start)
            table = s.role == "ooc"
            if first is None:
                first = (sid, s.start)
            if not table:
                clock += min(PAUSE_S, max(0.0, s.end - (last if last is not None else s.start)))
                last = max(last or 0.0, s.end)
            for p in _maybe(s):
                lines[p] += 1
                if p in cfg.players and not table:
                    gap(p, sid, s.start)
                    seen[p] = (clock, sid, s.end)
            if _one_person(s) and is_story(s):
                solo[s.person] += long
            if s.person == cfg.dm and not table:
                run = (sid, run[1] if run else s.start, s.end)
                if best is None or run[2] - run[1] > best[2] - best[1]:
                    best = run
            elif long > REPLY_S:
                run = None
    end = parts[-1][1][-1] if parts and parts[-1][1] else None
    if end is not None:
        for p in cfg.players:
            gap(p, parts[-1][0], end.end)

    everyone, played = sum(solo.values()) or 1.0, sum(solo[p] for p in cfg.players) or 1.0
    here = [p for p in cfg.players if lines[p] >= HERE_LINES and solo[p] / played >= HERE_SHARE]
    return {
        "minutes": round(clock / 60), "dm": round(100 * solo[cfg.dm] / everyone),
        "monologue": best and {"seconds": round(best[2] - best[1]), "session": best[0],
                               "start": best[1]},
        "players": [{"who": p, "character": cfg.players[p], "share": round(100 * solo[p] / played),
                     "gap": round(gaps[p]["seconds"] / 60) if p in gaps else 0,
                     "session": gaps[p]["session"] if p in gaps else parts[0][0],
                     "start": gaps[p]["start"] if p in gaps else 0.0} for p in here],
        "missing": [p for p in cfg.players if p not in here]}


def report(data: Path, cfg: TableConfig, lib: VoiceLibrary | None = None) -> dict:
    """{"sessions": newest first, "quiet": who could use a moment}."""
    root, groups = Path(data) / "sessions", {}
    for p in sorted(root.iterdir()) if root.is_dir() else []:
        n = session_number(p.name)
        if n is not None and n not in groups and Session(p).done("labeled"):
            groups[n] = [x for x in parts_of(data, p.name, cfg.part_order)
                         if Session(root / x).done("labeled")]
    sessions = []
    for n in sorted(groups):
        parts = [(sid, load_segments(root / sid / "labeled.json")) for sid in groups[n]]
        parts = [x for x in parts if x[1]]
        if parts:
            sessions.append({"number": n, "checked": sum(is_reviewed(s) for _, g in parts for s in g),
                             **_session(parts, cfg)})
    quiet = []
    for p in cfg.players:
        came = [(s, next(x for x in s["players"] if x["who"] == p)) for s in sessions
                if any(x["who"] == p for x in s["players"])][-RECENT:]
        if len(came) < 2:
            continue
        part = sum(x["share"] * len(s["players"]) / 100 for s, x in came) / len(came)
        if part < QUIET:
            quiet.append({"who": p, "character": cfg.players[p], "part": round(100 * part),
                          "gap": max(x["gap"] for _, x in came), "sessions": len(came),
                          "clips": lib.count(p) if lib else None,
                          "unsure": bool(lib and lib.count(p) < FEW_CLIPS)})
    return {"sessions": sessions[::-1], "quiet": sorted(quiet, key=lambda q: q["part"])}
