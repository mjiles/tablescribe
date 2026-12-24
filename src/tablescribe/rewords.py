"""Write down again the stretches where the transcriber lost its style.

The model copies the style of what it wrote just before. One stretch without
punctuation, or With Every Word Capitalized, then spreads for minutes. This finds those
stretches in a finished session and replaces only their lines. Lines the user answered,
answer key lines, and every line outside a bad stretch keep their words, voiceprints
and place."""
from __future__ import annotations

import json
import shutil
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np
import soundfile as sf

from tablescribe.archive import Session
from tablescribe.assemble import assemble, embed_segments
from tablescribe.diarize import Embedder
from tablescribe.evaluate import load_gold
from tablescribe.flags import is_reviewed
from tablescribe.models import Segment, Word, load_segments, load_turns, load_words, save_json
from tablescribe.split import WINDOW_S, _line_words, _windows, cut_lines
from tablescribe.transcribe import Transcriber, transcribe
from tablescribe.voices import VoiceLibrary

MINUTE = 60.0
MIN_WORDS = 40        # a quieter minute says nothing about style
NO_STOPS = 0.03       # share of words that end in punctuation
TITLE_CASE = 0.35     # share of words that start with a capital
LEAD_S = 5.0          # sound before and after a stretch, so its edges are heard whole
KEEP_SHARE = 0.85     # a redo with fewer words than this share of the old ones is refused
_I = {"I", "I'm", "I'll", "I've", "I'd"}


def _bad(texts: list[str]) -> bool:
    if len(texts) < MIN_WORDS:
        return False
    stops = sum(t[-1:] in tuple(".,?!-") for t in texts) / len(texts)
    caps = sum(t[:1].isupper() and t not in _I for t in texts) / len(texts)
    return stops < NO_STOPS or caps > TITLE_CASE


def bad_stretches(words: list[Word]) -> list[tuple[float, float]]:
    """(start, end) in seconds of runs of bad minutes; one good minute between two bad
    ones is taken along."""
    by_minute: dict[int, list[str]] = {}
    for w in words:
        if w.text:
            by_minute.setdefault(int(w.start // MINUTE), []).append(w.text)
    out: list[list[float]] = []
    for m in sorted(m for m, t in by_minute.items() if _bad(t)):
        if out and m * MINUTE - out[-1][1] <= MINUTE:
            out[-1][1] = (m + 1) * MINUTE
        else:
            out.append([m * MINUTE, (m + 1) * MINUTE])
    return [(a, b) for a, b in out]


class _From:
    """A transcriber whose time 0 is somewhere inside the recording."""

    def __init__(self, t: Transcriber, at: float):
        self.t, self.at = t, at

    def transcribe_span(self, wav: Path, start: float, end: float) -> list[Word]:
        return [replace(w, start=w.start - self.at, end=w.end - self.at)
                for w in self.t.transcribe_span(wav, start + self.at, end + self.at)]


@dataclass
class Redone:
    stretches: int = 0
    refused: int = 0    # the new words were no better, so the old ones stay
    old_lines: int = 0
    new_lines: int = 0
    kept_checked: int = 0  # checked or answer key lines inside the stretches


def _inside(s, spans) -> bool:
    return any(min(s.end, b) > max(s.start, a) for a, b in spans)


def _checked(sess: Session) -> list[tuple[float, float]]:
    """Where the lines are that the user answered, in the transcript or an answer key."""
    out = []
    if sess.done("labeled"):
        out += [(s.start, s.end) for s in load_segments(sess.labeled_json) if is_reviewed(s)]
    if (sess.root / "gold.json").exists():
        out += [(g.start, g.end) for g in load_gold(sess.root / "gold.json")]
    return out


def redo_words(sess: Session, lib: VoiceLibrary, t: Transcriber, e: Embedder,
               min_clips: int = 5, chunk_s: float = 600) -> Redone:
    """Replace the lines of the bad stretches. Interrupted work continues where it
    stopped; nothing in the session changes before all of it is ready."""
    out = Redone()
    old_words, turns = load_words(sess.words), load_turns(sess.diarization)
    segments = load_segments(sess.segments)
    info = sf.info(sess.audio)
    duration = info.frames / info.samplerate
    by_line = _line_words(segments, old_words)

    pins = _checked(sess)
    work = sess.root / "rewords"
    gone: set[int] = set()
    fresh: list[Segment] = []
    fresh_words: list[Word] = []
    for lo, hi in bad_stretches(old_words):
        here = [s for s in segments if lo <= s.start < hi]
        old = [s for s in here if s.id in by_line and not _inside(s, pins)]
        if not old:
            continue
        out.stretches += 1
        ids = {s.id for s in old}
        end = max(hi, max(s.end for s in old))
        a, b = max(0.0, lo - LEAD_S), min(duration, end + LEAD_S)
        heard = transcribe(sess.audio, b - a, work / f"{int(lo):06d}", _From(t, a), chunk_s=chunk_s)
        kept = sorted((s.start, s.end) for s in segments
                      if s.id not in ids and s.end > a and s.start < b)
        # each new word goes in the free time between the lines that stay
        free: dict[int, list[Word]] = {}
        for w in heard:
            w = replace(w, start=w.start + a, end=w.end + a)
            mid = (w.start + w.end) / 2
            if lo <= mid < end and not any(x <= mid <= y for x, y in kept):
                free.setdefault(sum(x <= mid for x, _ in kept), []).append(w)
        new = [w for ws in free.values() for w in ws]
        before = [w for s in old for w in by_line[s.id]]
        if len(new) < KEEP_SHARE * len(before) or bad_stretches(new):
            out.refused += 1
            continue
        out.kept_checked += sum(_inside(s, pins) for s in here)
        gone |= ids
        fresh_words += new
        for ws in free.values():
            fresh += assemble(ws, turns)
    if not gone:
        return out

    for i, s in enumerate(fresh):
        s.id = i
    prints = embed_segments(sess.audio, fresh, e, parts_dir=work / "prints")
    people = [p for p in lib.people() if lib.count(p) >= min_clips]
    if len(people) >= 2:  # the old lines were cut where the speaker changes; so are these
        mine = _line_words(fresh, fresh_words)
        lines = [s for s in fresh if s.end - s.start >= WINDOW_S and len(mine.get(s.id, [])) > 1]
        fresh, prints, _ = cut_lines(sess, fresh, prints, mine,
                                     _windows(sess, lines, e, work / "windows"),
                                     turns, lib, people, e)

    if _checked(sess) != pins:  # the user checked a line meanwhile: keep that one too
        shutil.rmtree(work / "prints", ignore_errors=True)
        shutil.rmtree(work / "windows", ignore_errors=True)
        return redo_words(sess, lib, t, e, min_clips, chunk_s)

    with np.load(sess.embeddings) as z:
        embs = {int(k): z[k] for k in z.files}
    everything = sorted([(s.start, s.end, 0, s.id, s) for s in segments if s.id not in gone]
                        + [(s.start, s.end, 1, s.id, s) for s in fresh], key=lambda r: r[:4])
    final, vecs = [], {}
    for i, (_, _, is_new, was, s) in enumerate(everything):
        vec = (prints if is_new else embs).get(was)
        if vec is not None:
            vecs[str(i)] = vec
        final.append(replace(s, id=i, flags=list(s.flags)))
    dropped = {id(w) for i in gone for w in by_line[i]}
    words = sorted([w for w in old_words if id(w) not in dropped] + fresh_words,
                   key=lambda w: w.start)

    tmp = sess.embeddings.with_name("embeddings.tmp.npz")
    np.savez(tmp, **vecs)
    # Lines cut before this cannot be joined again, and short voiceprints go by number.
    for p in (sess.whole_segments, sess.whole_embeddings, sess.short):
        p.unlink(missing_ok=True)
    save_json(sess.words, words)
    save_json(sess.segments, final)
    tmp.replace(sess.embeddings)
    out.old_lines, out.new_lines = len(gone), len(fresh)
    (sess.root / "rewords.json").write_text(json.dumps(vars(out)), encoding="utf-8")
    shutil.rmtree(work, ignore_errors=True)  # its parts go by line number, which starts over
    return out
