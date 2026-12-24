"""Chunked, resumable speech-to-text with word timestamps."""
from __future__ import annotations

import math
from pathlib import Path
from typing import Protocol

from .audio import read_clip
from .models import Word, load_words, save_json


class Transcriber(Protocol):
    def transcribe_span(self, wav: Path, start: float, end: float) -> list[Word]:
        """Words in [start, end] of wav, with times in absolute file seconds."""
        ...


# The model writes in the style of the text it is shown. These sentences keep it on
# ordinary punctuation and capitals, and stop it leaving words out.
STYLE = "Okay, so what do you do? I look around. Yeah, that's fair."
NAMES_CHARS = 430  # about 150 of the 223 tokens that fit, leaving room for STYLE


def listen_for(names: list[str], limit: int = NAMES_CHARS) -> str:
    """The text shown to the model before every stretch: names, then the style to use.

    Names go in as given until the next would not fit; the model would cut an
    over-long text at its end, and lose the style first."""
    out: list[str] = []
    size = 0
    for n in dict.fromkeys(n.strip() for n in names):
        size += len(n) + 2
        if size > limit:
            break
        if n:
            out.append(n)
    return f"{', '.join(out)}. {STYLE}" if out else STYLE


def transcribe(wav: Path, duration: float, chunk_dir: Path, t: Transcriber,
               chunk_s: float = 600, overlap_s: float = 5) -> list[Word]:
    """Transcribe in chunks; each finished chunk is saved so a rerun skips it.

    Each chunk starts overlap_s before the previous one ends so words cut at a boundary are
    heard whole; the overlap is split at its midpoint so each region has one owner.
    """
    chunk_dir = Path(chunk_dir)
    stride = chunk_s - overlap_s
    n = 1 if duration <= chunk_s else 1 + math.ceil((duration - chunk_s) / stride)
    words: list[Word] = []
    for k in range(n):
        path = chunk_dir / f"{k:03d}.json"
        if path.exists():
            chunk = load_words(path)
        else:
            start = k * stride
            end = min(duration, start + chunk_s)
            chunk = t.transcribe_span(wav, start, end)
            save_json(path, chunk)  # atomic: tmp file then rename
        # Each overlap is split at its midpoint: the earlier chunk owns words
        # starting before the cut, the later chunk owns the rest.
        lo = k * stride + overlap_s / 2 if k else -math.inf
        hi = (k + 1) * stride + overlap_s / 2 if k < n - 1 else math.inf
        words.extend(w for w in chunk if lo <= w.start < hi)
    return words


class FasterWhisperTranscriber:
    def __init__(self, model: str = "large-v3-turbo", beam_size: int = 5,
                 names: list[str] = ()):
        self.model_name = model
        self._model = None  # loaded on first use, not at construction
        self.beam_size = beam_size
        self.listen_for = listen_for(names)

    def transcribe_span(self, wav: Path, start: float, end: float) -> list[Word]:
        if self._model is None:
            from faster_whisper import WhisperModel  # lazy: heavy import
            self._model = WhisperModel(self.model_name, device="cpu", compute_type="int8")
        samples, _sr = read_clip(wav, start, end)
        segments, _info = self._model.transcribe(
            samples, language="en", beam_size=self.beam_size,
            word_timestamps=True, vad_filter=True,
            # Shown before every 30 seconds. The model's own last words are not: one
            # stretch without punctuation would spread over the next ten minutes.
            hotwords=self.listen_for, condition_on_previous_text=False)
        return [Word(start + w.start, start + w.end, w.word.strip(), float(w.probability))
                for seg in segments for w in (seg.words or [])]
