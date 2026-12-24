"""Play everyone back about equally loud. Recordings are never changed: this only shapes
the short clips sent to the page."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from tablescribe.archive import Session
from tablescribe.audio import read_clip
from tablescribe.flags import is_reviewed
from tablescribe.models import Segment, load_segments

TARGET_DB = -21.0  # about where the clearest voices at one table sat
MAX_EVEN_DB = 9.0  # more than this mostly raises the noise of the room
CEILING = 0.95
CLIPS = 40         # lines measured for each person
_FADE_S, _BLOCK_S = 0.06, 0.005


def _alone(s: Segment) -> bool:
    return s.person is not None and (s.confirmed or not s.flags)


def measure(data: Path, people: list[str]) -> dict[str, float]:
    """Each person's usual loudness in dB, over clear lines spread across recordings.
    Kept in data/levels.json until a recording is added."""
    root, path = Path(data) / "sessions", Path(data) / "levels.json"
    sids = sorted(p.name for p in root.iterdir() if Session(p).done("labeled")
                  and Session(p).done("audio")) if root.is_dir() else []
    try:
        have = json.loads(path.read_text(encoding="utf-8"))
        if have["of"] == sids and set(have["asked"]) >= set(people):
            return have["db"]
    except (OSError, ValueError, KeyError, TypeError):
        pass
    found: dict[str, list[list[tuple[str, Segment]]]] = {p: [] for p in people}
    for sid in sids:
        mine: dict[str, list] = {p: [] for p in people}
        for s in load_segments(root / sid / "labeled.json"):
            if _alone(s) and s.person in mine and 2.0 <= s.end - s.start <= 10.0:
                mine[s.person].append((sid, s))
        for p, lines in mine.items():
            found[p].append(sorted(lines, key=lambda x: (not is_reviewed(x[1]), x[1].start)))
    db = {}
    for p, by_recording in found.items():
        share = max(1, CLIPS // max(1, sum(map(bool, by_recording))))
        levels = []
        for lines in by_recording:
            for sid, s in lines[::max(1, len(lines) // share)][:share]:
                x, _ = read_clip(root / sid / "audio.wav", s.start, s.end)
                level = float(np.sqrt(np.mean(np.square(x, dtype=float)))) if len(x) else 0.0
                if level > 1e-4:
                    levels.append(20 * np.log10(level))
        if len(levels) >= 3:
            db[p] = round(float(np.median(levels)), 1)
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps({"of": sids, "asked": people, "db": db}), encoding="utf-8")
    tmp.replace(path)
    return db


def gains(levels: dict[str, float], even: bool, volume: dict[str, float],
          people: list[str]) -> dict[str, float]:
    """Person -> dB to add."""
    out = {}
    for p in people:
        auto = float(np.clip(TARGET_DB - levels[p], -MAX_EVEN_DB, MAX_EVEN_DB)) \
            if even and p in levels else 0.0
        out[p] = auto + volume.get(p, 0.0)
    return out


def shape(samples: np.ndarray, sr: int, start: float, lines: list[Segment],
          gain: dict[str, float]) -> np.ndarray:
    """The clip that begins at `start`, each line at its speaker's volume. Between people
    the volume glides, and nothing is pushed past full scale."""
    x = np.asarray(samples, dtype=float)
    if not len(x) or not any(gain.values()):
        return x
    curve = np.full(len(x), np.nan)
    for s in lines:
        if s.person in gain:
            a, b = (int(round((t - start) * sr)) for t in (s.start, s.end))
            curve[max(0, a):max(0, b)] = gain[s.person]
    known = np.flatnonzero(~np.isnan(curve))
    if not len(known):
        return x
    # a pause, or someone unknown, keeps the volume of whoever is nearest
    at = np.searchsorted(known, np.arange(len(x)))
    left, right = known[np.maximum(at - 1, 0)], known[np.minimum(at, len(known) - 1)]
    here = np.arange(len(x))
    curve = curve[np.where(np.abs(here - left) <= np.abs(right - here), left, right)]
    n = max(1, int(_FADE_S * sr))
    padded = np.concatenate([np.full(n, curve[0]), curve, np.full(n, curve[-1])])
    total = np.cumsum(padded)
    curve = ((total[n:] - total[:-n]) / n)[n // 2:n // 2 + len(x)]
    return _limit(x * 10 ** (curve / 20), sr)


def _limit(x: np.ndarray, sr: int) -> np.ndarray:
    n = max(1, int(_BLOCK_S * sr))
    count = -(-len(x) // n)
    peak = np.abs(np.pad(x, (0, count * n - len(x)))).reshape(count, n).max(axis=1)
    need = np.minimum(1.0, CEILING / np.maximum(peak, 1e-9))
    if need.min() >= 1.0:
        return x
    wide = np.pad(need, 1, mode="edge")
    need = np.minimum(np.minimum(wide[:-2], wide[1:-1]), wide[2:])
    centers = np.arange(count) * n + n / 2
    return x * np.interp(np.arange(len(x)), centers, need)
