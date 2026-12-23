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


PROMPT_MAX_WORDS = 150  # whisper keeps only the last ~223 prompt tokens


def glossary_prompt(names: list[str], first: list[str] = (),
                    max_words: int = PROMPT_MAX_WORDS) -> str | None:
    """initial_prompt text that biases spelling toward the glossary names.

    `first` (the player characters' names) go in before the rest; names are added
    in order until the next would pass max_words, so whisper never silently drops
    the front of an over-long prompt."""
    out: list[str] = []
    words = 0
    for n in dict.fromkeys([*first, *names]):
        k = len(n.split())
        if not k:
            continue
        if words + k > max_words:
            break
        out.append(n)
        words += k
    return ", ".join(out) if out else None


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
                 initial_prompt: str | None = None):
        self.model_name = model
        self._model = None  # loaded on first use, not at construction
        self.beam_size = beam_size
        self.initial_prompt = initial_prompt

    def transcribe_span(self, wav: Path, start: float, end: float) -> list[Word]:
        if self._model is None:
            from faster_whisper import WhisperModel  # lazy: heavy import
            self._model = WhisperModel(self.model_name, device="cpu", compute_type="int8")
        samples, _sr = read_clip(wav, start, end)
        segments, _info = self._model.transcribe(
            samples, language="en", beam_size=self.beam_size,
            word_timestamps=True, vad_filter=True,
            initial_prompt=self.initial_prompt)
        return [Word(start + w.start, start + w.end, w.word.strip(), float(w.probability))
                for seg in segments for w in (seg.words or [])]
