"""Name voices by ear: play a clip, you say who it is, the library learns it."""
from __future__ import annotations

from pathlib import Path
from typing import Callable, Protocol

import numpy as np
import soundfile as sf

from tablescribe.audio import clip_bounds, read_clip
from tablescribe.config import TableConfig
from tablescribe.models import Segment
from tablescribe.voices import VoiceLibrary, apply_matches

MIN_CLIP_S = 1.5


class IO(Protocol):
    def ask(self, prompt: str) -> str: ...
    def say(self, text: str) -> None: ...
    def discard_typed(self) -> None: ...


def _unit(x) -> np.ndarray:
    x = np.asarray(x, dtype=float)
    n = np.linalg.norm(x)
    return x / n if n else x


def _is_preferred(s: Segment) -> bool:
    """Unknown or shaky labels teach the library the most."""
    return (s.person is None or s.person_score is None or any(
        f == "unknown-voice" or f.startswith("unclear:") for f in s.flags))


def _next_pick(pool: list[Segment], chosen: list[np.ndarray],
               embs: dict[int, np.ndarray]) -> Segment:
    """Farthest-point: the candidate least like anything already offered."""
    if not chosen:
        return pool[0]
    def far(s):
        e = _unit(embs[s.id])
        return min(1.0 - float(e @ c) for c in chosen)
    return max(pool, key=far)  # ties keep the earliest


def table_members(cfg: TableConfig) -> list[str]:
    return list(dict.fromkeys([cfg.dm, *cfg.players]))


class NamingRound:
    """Picks which clips to ask about, most useful first, until every member has
    enough. `exclude` and `min_clips` as in name_voices."""

    def __init__(self, segments: list[Segment], seg_embs: dict[int, np.ndarray],
                 lib: VoiceLibrary, cfg: TableConfig, target_per_person: int = 8,
                 max_clips: int = 40, exclude: set[int] | None = None, min_clips: int = 0):
        self.embs, self.lib, self.members = seg_embs, lib, table_members(cfg)
        self.target, self.max_clips, self.min_clips = target_per_person, max_clips, min_clips
        candidates = [s for s in segments if s.end - s.start >= MIN_CLIP_S
                      and s.id in seg_embs and not {"crosstalk", "several"} & set(s.flags)
                      and s.id not in (exclude or ())
                      and np.all(np.isfinite(seg_embs[s.id]))]
        self._preferred = [s for s in candidates if _is_preferred(s)]
        self._rest = [s for s in candidates if not _is_preferred(s)]
        self._chosen: list[np.ndarray] = []
        self.shown = 0

    def next(self) -> Segment | None:
        """The next clip to ask about, or None when the round is over."""
        if self.shown >= self.max_clips or not (self._preferred or self._rest):
            return None
        if self.shown >= self.min_clips and all(
                self.lib.count(p) >= self.target for p in self.members):
            return None
        pool = self._preferred or self._rest
        seg = _next_pick(pool, self._chosen, self.embs)
        pool.remove(seg)
        self._chosen.append(_unit(self.embs[seg.id]))
        self.shown += 1
        return seg

    def put_back(self, seg: Segment | None) -> None:
        """Un-offer the latest clip (None: the round had ended, nothing was offered)."""
        if seg is None:
            return
        (self._preferred if _is_preferred(seg) else self._rest).append(seg)
        self._chosen.pop()
        self.shown -= 1


def name_voices(segments: list[Segment], seg_embs: dict[int, np.ndarray], wav: Path,
                lib: VoiceLibrary, cfg: TableConfig, io: IO, player: Callable,
                target_per_person: int = 8, max_clips: int = 40,
                pad_s: float = 3.0, threshold: float = 0.30, margin: float = 0.05,
                exclude: set[int] | None = None, min_clips: int = 0) -> int:
    """`exclude`: segment ids never offered (lines in an eval answer key).
    `min_clips`: offer at least this many even once everyone has reached the target
    (a spot check on a new session teaches the library how voices sound there)."""
    rnd = NamingRound(segments, seg_embs, lib, cfg, target_per_person, max_clips,
                      exclude, min_clips)
    members = rnd.members
    two, skip = len(members) + 1, len(members) + 2
    info = sf.info(wav)
    duration = info.frames / info.samplerate
    named, stop = 0, False

    def play(s: Segment, context: bool) -> None:
        a, b = (clip_bounds(s.start, s.end, pad_s, duration) if context
                else (s.start, s.end))
        samples, sr = read_clip(wav, a, b)
        player(samples, sr)

    while not stop and (seg := rnd.next()) is not None:
        io.say(f"Clip {rnd.shown}: {seg.text}")
        play(seg, False)
        menu = "  ".join(f"{i}) {p}" for i, p in enumerate(members, 1))
        prompt = (f"Who is speaking?  {menu}  {two}) two people  {skip}) skip  "
                  "r) replay  c) replay with context  q) quit > ")
        while True:
            ans = io.ask(prompt).strip()
            low = ans.lower()
            if low == "r":
                play(seg, False)
            elif low == "c":
                play(seg, True)
            elif low == "q":
                stop = True
                break
            elif low in ("two people", str(two)) or low in ("skip", str(skip)):
                break
            else:
                person = None
                if low.isdigit() and 1 <= int(low) <= len(members):
                    person = members[int(low) - 1]
                else:
                    person = next((m for m in members if m.lower() == low), None)
                if person is not None:
                    lib.add(person, seg_embs[seg.id])
                    named += 1
                    break
                io.say("Please answer with a number from the menu, r, c or q.")
    apply_matches(segments, seg_embs, lib, threshold, margin)
    return named
