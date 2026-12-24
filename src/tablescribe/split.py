"""Cut a line where the speaker changes.

The speaker-separation model sometimes gives two people one label, so a line can hold
both. Here a short window slides along each line, each window is compared with the
named voices, and the line is cut between words where the best match changes. A change
has to be worth its cost, so one odd window does not cut a line."""
from __future__ import annotations

import json
import shutil
from dataclasses import replace
from pathlib import Path

import numpy as np

from tablescribe.archive import Session
from tablescribe.assemble import _load_part, _save_part, _word_cluster
from tablescribe.diarize import Embedder
from tablescribe.evaluate import load_gold
from tablescribe.flags import is_reviewed
from tablescribe.models import Segment, Word, load_segments, load_turns, load_words, save_json
from tablescribe.voices import VoiceLibrary

WINDOW_S = 1.6
STEP_S = 0.6
SWITCH_COST = 0.35   # how much voice score a change of speaker must win back, over its words
EASY = 0.6           # part of that cost at a pause or a sentence end
PAUSE_S = 0.25
MIN_PIECE_S = 0.5
MIN_PRINT_S = 1.0    # a shorter piece is known by its windows, not a voiceprint of its own
BATCH = 1000         # windows per saved part


def centers(start: float, end: float) -> np.ndarray:
    """Window middles along a line, always reaching its end."""
    a, b = start + WINDOW_S / 2, end - WINDOW_S / 2
    if b <= a:
        return np.array([(start + end) / 2])
    return np.unique(np.append(np.arange(a, b, STEP_S), b))


def cut_points(words: list[Word], at: np.ndarray, scores: np.ndarray) -> list[tuple[int, int]]:
    """(first, last+1) word ranges, one per stretch of a single speaker.

    `scores` is windows x people. Finds the best path through the words, where each
    change of person costs SWITCH_COST."""
    n = len(words)
    if n < 2 or scores.shape[1] < 2:
        return [(0, n)]
    mid = np.array([(w.start + w.end) / 2 for w in words])
    per_word = np.stack([np.interp(mid, at, scores[:, k]) for k in range(scores.shape[1])], 1)
    people = np.arange(per_word.shape[1])
    total, came = per_word[0].copy(), np.zeros(per_word.shape, dtype=int)
    for i in range(1, n):
        easy = (words[i].start - words[i - 1].end > PAUSE_S
                or words[i - 1].text.rstrip().endswith((".", "?", "!")))
        best = int(total.argmax())
        switched = total[best] - SWITCH_COST * (EASY if easy else 1.0)
        stay = total >= switched
        came[i] = np.where(stay, people, best)
        total = np.where(stay, total, switched) + per_word[i]
    path = [int(total.argmax())]
    for i in range(n - 1, 0, -1):
        path.append(int(came[i][path[-1]]))
    path.reverse()

    out: list[list[int]] = []  # [first, last+1, person]
    for i, p in enumerate(path):
        if out and out[-1][2] == p:
            out[-1][1] = i + 1
        else:
            out.append([i, i + 1, p])
    while len(out) > 1:  # a very short piece joins its neighbour
        j = next((j for j, (a, b, _) in enumerate(out)
                  if words[b - 1].end - words[a].start < MIN_PIECE_S), None)
        if j is None:
            break
        to = out[j - 1] if j else out[1]
        to[0], to[1] = min(to[0], out[j][0]), max(to[1], out[j][1])
        out.pop(j)
        merged = [out[0]]
        for x in out[1:]:
            if x[2] == merged[-1][2]:
                merged[-1][1] = x[1]
            else:
                merged.append(x)
        out = merged
    return [(a, b) for a, b, _ in out]


def _line_words(segments: list[Segment], words: list[Word]) -> dict[int, list[Word]]:
    """The words each line was made from. A line whose words do not add up to its text
    is left out, and so never cut."""
    words = sorted(words, key=lambda w: w.start)
    starts = np.array([w.start for w in words])
    out = {}
    for s in segments:
        i = int(np.searchsorted(starts, s.start - 1e-6))
        want, got = (s.source_text or s.text).split(), []
        while i < len(words) and len(" ".join(w.text for w in got).split()) < len(want):
            got.append(words[i])
            i += 1
        if " ".join(w.text for w in got).split() == want:
            out[s.id] = got
    return out


def _windows(sess: Session, lines: list[Segment], e: Embedder,
             parts: Path | None = None) -> dict[int, np.ndarray]:
    """Voiceprints of every window of every line, saved in parts so a rerun continues."""
    parts = parts or sess.split_parts
    jobs = [(s.id, c) for s in lines for c in centers(s.start, s.end)]
    out: dict[int, list] = {s.id: [] for s in lines}
    for k in range(0, len(jobs), BATCH):
        group = jobs[k:k + BATCH]
        ids = [int(round(c * 1000)) * 100000 + sid for sid, c in group]
        path = parts / f"{k // BATCH:04d}.npz"
        part = _load_part(path, ids)
        if part is None:
            half = WINDOW_S / 2
            rows = e.embed(sess.audio, [(max(0.0, c - half), c + half) for _, c in group])
            part = {i: np.asarray(r) for i, r in zip(ids, rows)}
            _save_part(path, part)
        for i, (sid, _) in zip(ids, group):
            out[sid].append(part[i])
    return {sid: np.stack(rows) for sid, rows in out.items() if rows}


def _unit(x: np.ndarray) -> np.ndarray:
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-9)


def undo_split(sess: Session) -> bool:
    """Put the lines back as they were before splitting; False if they never were split."""
    if not (sess.whole_segments.exists() and sess.whole_embeddings.exists()):
        return False
    sess.split_marker.unlink(missing_ok=True)
    sess.short.unlink(missing_ok=True)  # by line number, which changes
    shutil.copy2(sess.whole_embeddings, sess.embeddings)
    shutil.copy2(sess.whole_segments, sess.segments)
    return True


def split_session(sess: Session, lib: VoiceLibrary, e: Embedder, min_clips: int = 5) -> int:
    """Rewrite segments.json and embeddings.npz with lines cut at speaker changes.
    Returns how many lines were cut. Does nothing before two voices are known, or when
    it has been done. Lines the user answered, and answer key lines, stay whole."""
    if sess.done("split"):
        return 0
    undo_split(sess)  # an interrupted attempt
    people = [p for p in lib.people() if lib.count(p) >= min_clips]
    if len(people) < 2:
        return 0
    segments = load_segments(sess.segments)
    with np.load(sess.embeddings) as z:
        embs = {int(k): z[k] for k in z.files}
    words, turns = load_words(sess.words), load_turns(sess.diarization)
    keep = []
    if sess.done("labeled"):
        keep += [(s.start, s.end) for s in load_segments(sess.labeled_json) if is_reviewed(s)]
    if (sess.root / "gold.json").exists():
        keep += [(g.start, g.end) for g in load_gold(sess.root / "gold.json")]
    by_line = _line_words(segments, words)
    lines = [s for s in segments if s.end - s.start >= WINDOW_S and len(by_line.get(s.id, [])) > 1
             and not any(min(s.end, b) > max(s.start, a) for a, b in keep)]
    out, prints, cut = cut_lines(sess, segments, embs, by_line, _windows(sess, lines, e), turns,
                                 lib, people, e)

    sess.short.unlink(missing_ok=True)  # by line number, which changes
    shutil.copy2(sess.segments, sess.whole_segments)
    shutil.copy2(sess.embeddings, sess.whole_embeddings)
    tmp = sess.embeddings.with_name("embeddings.tmp.npz")
    np.savez(tmp, **{str(k): v for k, v in prints.items()})
    tmp.replace(sess.embeddings)
    save_json(sess.segments, out)
    sess.split_marker.write_text(json.dumps({"cut": cut, "before": len(segments),
                                             "after": len(out)}), encoding="utf-8")
    return cut


def cut_lines(sess: Session, segments: list[Segment], embs: dict[int, np.ndarray],
              by_line: dict[int, list[Word]], windows: dict[int, np.ndarray], turns: list,
              lib: VoiceLibrary, people: list[str],
              e: Embedder) -> tuple[list[Segment], dict[int, np.ndarray], int]:
    """(the lines, renumbered from 0; their voiceprints; how many were cut)."""
    named = _unit(np.stack([lib._load(p).mean(axis=0) for p in people]))

    out: list[Segment] = []
    prints: dict[int, np.ndarray] = {}
    fresh: list[Segment] = []
    cut = 0
    for s in segments:
        rows, pieces = windows.get(s.id), []
        if rows is not None and np.all(np.isfinite(rows)) and rows.shape[1] == named.shape[1]:
            at = centers(s.start, s.end)
            pieces = cut_points(by_line[s.id], at, _unit(rows) @ named.T)
        if len(pieces) < 2:
            new = replace(s, id=len(out), flags=list(s.flags))
            if s.id in embs:
                prints[new.id] = embs[s.id]
            out.append(new)
            continue
        cut += 1
        for a, b in pieces:
            ws = by_line[s.id][a:b]
            flags = list(dict.fromkeys(f for w in ws for f in _word_cluster(w, _near(turns, w))[1]))
            text = " ".join(w.text for w in ws)
            new = Segment(len(out), ws[0].start, max(w.end for w in ws), text, s.cluster,
                          flags=flags, source_text=text)
            if new.end - new.start >= MIN_PRINT_S:
                fresh.append(new)
            else:
                mids = [(w.start + w.end) / 2 for w in ws]
                near = sorted({int(np.abs(at - m).argmin()) for m in mids})
                prints[new.id] = _unit(rows[near]).mean(axis=0)
            out.append(new)
    if fresh:
        for s, row in zip(fresh, e.embed(sess.audio, [(s.start, s.end) for s in fresh])):
            prints[s.id] = np.asarray(row)
    return out, prints, cut


def _near(turns: list, w: Word) -> list:
    return [t for t in turns if t.end > w.start - 1 and t.start < w.end + 1]
