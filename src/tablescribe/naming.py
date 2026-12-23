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


def name_voices(segments: list[Segment], seg_embs: dict[int, np.ndarray], wav: Path,
                lib: VoiceLibrary, cfg: TableConfig, io: IO, player: Callable,
                target_per_person: int = 8, max_clips: int = 40,
                pad_s: float = 3.0, threshold: float = 0.30, margin: float = 0.05,
                exclude: set[int] | None = None, min_clips: int = 0) -> int:
    """`exclude`: segment ids never offered (lines in an eval answer key).
    `min_clips`: offer at least this many even once everyone has reached the target
    (a spot check on a new session teaches the library how voices sound there)."""
    members = list(dict.fromkeys([cfg.dm, *cfg.players]))
    two, skip = len(members) + 1, len(members) + 2
    candidates = [s for s in segments if s.end - s.start >= MIN_CLIP_S
                  and s.id in seg_embs and "crosstalk" not in s.flags
                  and s.id not in (exclude or ())
                  and np.all(np.isfinite(seg_embs[s.id]))]
    pool_pref = [s for s in candidates if _is_preferred(s)]
    pool_rest = [s for s in candidates if not _is_preferred(s)]
    info = sf.info(wav)
    duration = info.frames / info.samplerate
    chosen: list[np.ndarray] = []
    named = shown = 0

    def play(s: Segment, context: bool) -> None:
        a, b = (clip_bounds(s.start, s.end, pad_s, duration) if context
                else (s.start, s.end))
        samples, sr = read_clip(wav, a, b)
        player(samples, sr)

    while shown < max_clips and (pool_pref or pool_rest):
        if shown >= min_clips and all(lib.count(p) >= target_per_person for p in members):
            break
        pool = pool_pref or pool_rest
        seg = _next_pick(pool, chosen, seg_embs)
        pool.remove(seg)
        chosen.append(_unit(seg_embs[seg.id]))
        shown += 1
        io.say(f"Clip {shown}: {seg.text}")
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
                shown = max_clips  # leave the outer loop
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
