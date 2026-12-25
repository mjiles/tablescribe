"""Voice library (named voiceprints) and per-segment matching."""
from __future__ import annotations

from pathlib import Path
from urllib.parse import quote, unquote

import numpy as np

from tablescribe.models import Segment

FROM_WORDS = "from-words"  # mark on a line named from the conversation (settle.py)
NEIGHBOUR_WINDOW = 5.0  # seconds a short segment may borrow a neighbour's voice from


def _filename(person: str) -> str:
    # Percent-encoding is reversible; '.' is encoded too so names never end in a dot.
    return quote(person, safe="").replace(".", "%2E") + ".npy"


def _unit(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=float)
    n = np.linalg.norm(x)
    return x / n if n else x


class VoiceLibrary:
    """Embeddings per person, one stacked .npy file each under `root`."""

    def __init__(self, root: Path, only: list[str] | None = None):
        """`only`: the group as it is now; anyone else's clips are kept but not used."""
        self.root, self.only = Path(root), only

    def _path(self, person: str) -> Path:
        return self.root / _filename(person)

    def _load(self, person: str) -> np.ndarray:
        return np.load(self._path(person))

    def add(self, person: str, emb: np.ndarray) -> None:
        self.root.mkdir(parents=True, exist_ok=True)
        row = np.asarray(emb, dtype=float).reshape(1, -1)
        if not np.all(np.isfinite(row)):
            raise ValueError(f"refusing to store a non-finite voiceprint for {person}")
        path = self._path(person)
        self._save(path, np.vstack([np.load(path), row]) if path.exists() else row)

    def remove(self, person: str, emb: np.ndarray) -> bool:
        """Undo an `add`: drop the latest clip equal to `emb`; False if there is none."""
        path = self._path(person)
        if not path.exists():
            return False
        rows = np.load(path)
        if rows.shape[1] != np.size(emb):
            return False
        hits = np.flatnonzero((rows == np.asarray(emb, dtype=float).reshape(1, -1)).all(axis=1))
        if not len(hits):
            return False
        rows = np.delete(rows, hits[-1], axis=0)
        if len(rows):
            self._save(path, rows)
        else:
            path.unlink()
        return True

    @staticmethod
    def _save(path: Path, rows: np.ndarray) -> None:
        tmp = path.with_name(path.name + ".tmp")
        with open(tmp, "wb") as f:
            np.save(f, rows)
        tmp.replace(path)

    def people(self) -> list[str]:
        if not self.root.exists():
            return []
        names = (unquote(p.stem) for p in self.root.glob("*.npy"))
        return sorted(n for n in names if self.only is None or n in self.only)

    def count(self, person: str) -> int:
        return len(self._load(person)) if self._path(person).exists() else 0

    def centers(self) -> dict[str, np.ndarray]:
        """Each person's normalised mean clip."""
        return {p: _unit(self._load(p).mean(axis=0)) for p in self.people()}

    def scores(self, emb: np.ndarray,
               centers: dict[str, np.ndarray] | None = None) -> list[tuple[str, float]]:
        """Cosine score against each person's normalised mean, best first.

        Non-finite scores (a NaN voiceprint) are dropped: that voice is unknown.
        Pass `centers` when scoring many lines, so the files are read once."""
        q = _unit(emb)
        out = [(p, float(c @ q)) for p, c in
               (self.centers() if centers is None else centers).items()]
        return sorted(((p, s) for p, s in out if np.isfinite(s)), key=lambda t: -t[1])

    def match(
        self, emb: np.ndarray, threshold: float, margin: float
    ) -> tuple[str | None, float, str | None]:
        """(best person or None if below threshold, best score, runner-up name).

        `margin` is applied by apply_matches (it flags close calls); here a
        close call still returns the best person.
        """
        ranked = self.scores(emb)
        if not ranked:
            return None, 0.0, None
        best, score = ranked[0]
        runner = ranked[1][0] if len(ranked) > 1 else None
        return (best if score >= threshold else None), score, runner


# Turns voice scores into a chance of being right. Fitted on 151 named clips, each
# guessed without itself, and checked on the one-speaker lines of an answer key.
SHARPNESS = 24.0
CROSSTALK_FACTOR = 0.27  # flagged lines naming the right single person: 20 of 73, two answer keys
SOLO = 0.81              # unflagged lines with one person talking: 72 of 89, two answer keys
CLOSE_FACTOR = 0.2       # two voices scoring alike: all 7 such lines heard were both people
BORROWED = 0.5           # too short to match, named after a nearby line
WORDS_ALONE, WORDS_SHARED = 0.88, 0.70  # named from the conversation, two answer keys
MOST = 0.97              # never claim certainty about a line nobody checked


def chances(segments: list[Segment], embs: dict[int, np.ndarray],
            lib: VoiceLibrary, several: dict[int, float] | None = None) -> dict[int, float]:
    """Line id -> chance (0..1) that what is shown is right: the person, or "several
    people". Lines with neither are left out. `several`: chance that a line is shared."""
    people = lib.people()
    centers = [_unit(lib._load(p).mean(axis=0)) for p in people]
    out = {}
    for s in segments:
        shared = (several or {}).get(s.id)
        if "several" in s.flags:
            out[s.id] = min(shared if shared is not None else SOLO, MOST)
            continue
        if s.person is None:
            continue
        if any(f.startswith(FROM_WORDS) for f in s.flags):
            out[s.id] = WORDS_ALONE if FROM_WORDS in s.flags else WORDS_SHARED
            continue
        v, p = embs.get(s.id), BORROWED
        if v is not None and s.person in people and np.all(np.isfinite(v)):
            q = _unit(v)
            raw = np.array([c @ q if c.shape == q.shape else -1.0 for c in centers])
            e = np.exp(SHARPNESS * (raw - raw.max()))
            p = float(e[people.index(s.person)] / e.sum())
        if any(f.startswith("unclear:") for f in s.flags):
            p *= CLOSE_FACTOR
        elif shared is not None:
            p = min(p, MOST) * (1 - shared)
        elif "crosstalk" in s.flags:
            p = min(p, MOST) * CROSSTALK_FACTOR
        else:
            p = min(p, MOST) * SOLO
        out[s.id] = min(p, MOST)
    return out


def _gap(a: Segment, b: Segment) -> float:
    return max(0.0, max(a.start, b.start) - min(a.end, b.end))


def apply_matches(
    segments: list[Segment],
    seg_embs: dict[int, np.ndarray],
    lib: VoiceLibrary,
    threshold: float = 0.30,
    margin: float = 0.05,
    short_embs: dict[int, np.ndarray] | None = None,
) -> list[Segment]:
    """Label each segment from its own voiceprint, ignoring cluster identity.

    `short_embs` holds voiceprints of lines under a second. Those are named only when
    one voice is clearly ahead; otherwise nobody is, rather than the nearest speaker,
    who was usually wrong."""
    centers = lib.centers()
    confident: list[Segment] = []
    short: list[Segment] = []
    for s in segments:
        if s.confirmed:  # a human heard this one; never relabel it
            continue
        s.flags = [f for f in s.flags if f not in ("unknown-voice", "inferred-short")
                   and not f.startswith(("unclear:", FROM_WORDS))]
        emb = seg_embs.get(s.id)
        if emb is None and short_embs and s.id in short_embs:
            ranked = lib.scores(short_embs[s.id], centers)
            clear = ranked and ranked[0][1] >= threshold and (
                len(ranked) < 2 or ranked[0][1] - ranked[1][1] >= margin)
            s.person, s.person_score = ranked[0] if clear else (None, None)
            if not clear:
                s.flags.append("unknown-voice")
            continue
        if emb is None:
            short.append(s)
            continue
        ranked = lib.scores(emb, centers)
        if not ranked or ranked[0][1] < threshold:
            s.person, s.person_score = None, ranked[0][1] if ranked else None
            s.flags.append("unknown-voice")
            continue
        (best, score) = ranked[0]
        s.person, s.person_score = best, score
        if len(ranked) > 1 and score - ranked[1][1] < margin:
            s.flags.append(f"unclear:{best}|{ranked[1][0]}")
        else:
            confident.append(s)
    for s in short:
        near = [c for c in confident
                if c.cluster is not None and c.cluster == s.cluster
                and _gap(s, c) <= NEIGHBOUR_WINDOW]
        if near:
            n = min(near, key=lambda c: _gap(s, c))
            s.person, s.person_score = n.person, None
            s.flags.append("inferred-short")
        else:
            s.person, s.person_score = None, None
            s.flags.append("unknown-voice")
    return segments
