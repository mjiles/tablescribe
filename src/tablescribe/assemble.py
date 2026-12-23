"""Words + speech turns -> Segments, and per-segment voiceprints."""
from __future__ import annotations

from pathlib import Path

import numpy as np

from tablescribe.diarize import Embedder
from tablescribe.models import Segment, Turn, Word


NEAR_TURN_S = 0.3  # a word this close to a turn belongs to it


def _word_cluster(w: Word, turns: list[Turn]) -> tuple[str | None, list[str]]:
    """Cluster for one word and any flags it earns.

    By midpoint; if that falls in silence, by the turn the word overlaps most, or
    the nearest one within NEAR_TURN_S. The transcriber often starts the first word
    after a pause too early, which puts its midpoint before its speaker's turn."""
    mid = (w.start + w.end) / 2
    hits = [t for t in turns if t.start <= mid <= t.end]
    if not hits:
        def reach(t: Turn) -> float:  # overlap in seconds; negative = distance away
            return min(w.end, t.end) - max(w.start, t.start)

        nearest = max(turns, key=reach, default=None)
        if nearest is None or reach(nearest) < -NEAR_TURN_S:
            return None, ["no-speaker"]
        return nearest.cluster, []
    # total overlap of the word's span with each cluster's turns
    overlap: dict[str, float] = {}
    for t in hits:
        o = max(0.0, min(w.end, t.end) - max(w.start, t.start))
        overlap[t.cluster] = overlap.get(t.cluster, 0.0) + o
    best = max(overlap, key=lambda c: overlap[c])  # ties: first turn wins
    return best, (["crosstalk"] if len(overlap) > 1 else [])


MAX_SEGMENT_S = 10.0  # cluster labels are untrusted; a long run may hold several people
SENTENCE_BONUS = 0.5  # a sentence end counts like this many extra seconds of pause

_Item = tuple[Word, list[str]]


def _split(items: list[_Item], max_len: float) -> list[list[_Item]]:
    """Cut a run of words into pieces of at most max_len seconds.

    Each cut is made where the first piece is between half and all of max_len long,
    at the largest pause between words (a sentence end counts as a longer pause).
    """
    out: list[list[_Item]] = []
    while items and items[-1][0].end - items[0][0].start > max_len:
        first = items[0][0].start
        best, best_score, last_ok = None, -1.0, 1
        for i in range(1, len(items)):
            span = items[i - 1][0].end - first
            if span > max_len:
                continue
            last_ok = i
            if span < max_len / 2:
                continue
            gap = items[i][0].start - items[i - 1][0].end
            if items[i - 1][0].text.rstrip().endswith((".", "?", "!")):
                gap += SENTENCE_BONUS
            if gap > best_score:
                best, best_score = i, gap
        cut = best if best is not None else last_ok
        out.append(items[:cut])
        items = items[cut:]
    if items:
        out.append(items)
    return out


def assemble(words: list[Word], turns: list[Turn], max_gap: float = 1.0,
             max_len: float = MAX_SEGMENT_S) -> list[Segment]:
    """Join consecutive words of one cluster into segments of at most max_len seconds."""
    runs: list[tuple[str | None, float, list[_Item]]] = []
    for w in sorted(words, key=lambda w: w.start):
        cluster, flags = _word_cluster(w, turns)
        if runs and runs[-1][0] == cluster and w.start - runs[-1][1] <= max_gap:
            c, end, items = runs[-1]
            items.append((w, flags))
            runs[-1] = (c, max(end, w.end), items)
        else:
            runs.append((cluster, w.end, [(w, flags)]))
    segments: list[Segment] = []
    for cluster, _end, items in runs:
        for piece in _split(items, max_len):
            flags: list[str] = []
            for _, fl in piece:
                flags.extend(f for f in fl if f not in flags)
            text = " ".join(w.text for w, _ in piece)
            segments.append(Segment(len(segments), piece[0][0].start,
                                    max(w.end for w, _ in piece), text, cluster,
                                    flags=flags, source_text=text))
    return segments


EMBED_BATCH = 200  # voiceprints saved per checkpoint file


def _load_part(path: Path, ids: list[int]) -> dict[int, np.ndarray] | None:
    """A saved batch, or None if missing or not for exactly these segment ids."""
    if not path.exists():
        return None
    try:
        with np.load(path) as z:
            part = {int(k): z[k] for k in z.files}
    except (OSError, ValueError):
        return None
    return part if sorted(part) == sorted(ids) else None


def _save_part(path: Path, part: dict[int, np.ndarray]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.stem + ".tmp.npz")
    with open(tmp, "wb") as f:
        np.savez(f, **{str(k): v for k, v in part.items()})
    tmp.replace(path)


def embed_segments(wav: Path, segments: list[Segment], e: Embedder,
                   min_s: float = 1.0, parts_dir: Path | None = None,
                   batch: int = EMBED_BATCH) -> dict[int, np.ndarray]:
    """Voiceprint per segment id; segments shorter than min_s get none.

    With parts_dir, every `batch` voiceprints are saved as one file, so a rerun
    after a crash only computes the batches that were not finished."""
    usable = [s for s in segments if s.end - s.start >= min_s]
    out: dict[int, np.ndarray] = {}
    step = batch if parts_dir is not None else max(1, len(usable))
    for k in range(0, len(usable), step):
        group = usable[k:k + step]
        ids = [s.id for s in group]
        path = Path(parts_dir) / f"{k // step:04d}.npz" if parts_dir is not None else None
        part = _load_part(path, ids) if path is not None else None
        if part is None:
            rows = e.embed(wav, [(s.start, s.end) for s in group])
            if len(rows) != len(group):
                raise ValueError(f"embedder returned {len(rows)} rows for {len(group)} spans")
            part = {s.id: np.asarray(r) for s, r in zip(group, rows)}
            if path is not None:
                _save_part(path, part)
        out.update(part)
    return out
