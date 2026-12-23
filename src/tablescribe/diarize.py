"""Speech turns and per-span voiceprints. Heavy models are imported lazily."""
from __future__ import annotations

import functools
import math
import os
from itertools import groupby
from pathlib import Path
from typing import Protocol

import numpy as np

from tablescribe.audio import read_clip
from tablescribe.models import Turn, load_turns, save_json

_PIPELINE = "pyannote/speaker-diarization-community-1"


def _no_telemetry() -> None:
    """pyannote 4.x sends usage metrics to otel.pyannote.ai by default, and the
    Hugging Face hub has its own telemetry. Both are turned off before either
    library is imported (an explicit user setting is left alone)."""
    os.environ.setdefault("PYANNOTE_METRICS_ENABLED", "false")
    os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")


_no_telemetry()


@functools.lru_cache(maxsize=2)
def _load_pipeline(token: str):
    """One pyannote pipeline per process, shared by the diarizer and the embedder."""
    _no_telemetry()
    from pyannote.audio import Pipeline
    return Pipeline.from_pretrained(_PIPELINE, token=token)


class Diarizer(Protocol):
    def diarize_span(self, wav: Path, start: float, end: float) -> list[Turn]:
        """Speech turns heard in [start, end] of wav, in absolute file seconds.
        Cluster labels only need to be consistent within this one call."""
        ...


DIAR_CHUNK_S = 900.0   # 15 minutes: bounds memory and the work lost to a crash
DIAR_OVERLAP_S = 5.0   # heard twice; each side keeps its half (cut at the midpoint)


def diarize(wav: Path, duration: float, chunk_dir: Path, d: Diarizer,
            chunk_s: float = DIAR_CHUNK_S, overlap_s: float = DIAR_OVERLAP_S) -> list[Turn]:
    """Speech turns for the whole file, one saved chunk at a time; a rerun skips
    finished chunks.

    Each chunk's cluster labels get the chunk number as a prefix ("003:SPEAKER_01"):
    the model's clusters mean nothing across chunks (and identities come from
    voiceprints anyway; clusters only mark crosstalk and nearby short lines).
    Like transcription, the overlap is cut at its midpoint; a turn crossing the
    cut is clipped to its chunk's side, so nothing is counted twice.
    """
    chunk_dir = Path(chunk_dir)
    stride = chunk_s - overlap_s
    n = 1 if duration <= chunk_s else 1 + math.ceil((duration - chunk_s) / stride)
    turns: list[Turn] = []
    for k in range(n):
        path = chunk_dir / f"{k:03d}.json"
        if path.exists():
            chunk = load_turns(path)
        else:
            start = k * stride
            end = min(duration, start + chunk_s)
            chunk = [Turn(t.start, t.end, f"{k:03d}:{t.cluster}")
                     for t in d.diarize_span(wav, start, end)]
            save_json(path, chunk)  # atomic: tmp file then rename
        lo = k * stride + overlap_s / 2 if k else -math.inf
        hi = (k + 1) * stride + overlap_s / 2 if k < n - 1 else math.inf
        for t in chunk:
            a, b = max(t.start, lo), min(t.end, hi)
            if b > a:
                turns.append(Turn(a, b, t.cluster))
    return sorted(turns, key=lambda t: (t.start, t.end))


class Embedder(Protocol):
    def embed(self, wav: Path, spans: list[tuple[float, float]]) -> np.ndarray:
        """One row per span, in order."""
        ...


def turns_from_annotation(annotation) -> list[Turn]:
    """Annotation (anything with itertracks(yield_label=True)) -> Turns, overlaps kept."""
    return [Turn(float(t.start), float(t.end), str(spk))
            for t, _, spk in annotation.itertracks(yield_label=True)]


class PyannoteDiarizer:
    """Finds speech turns and overlap. Its cluster labels are NOT trusted as
    identities (they merge people); who spoke is decided by voiceprint matching."""

    def __init__(self, token: str, min_speakers: int | None = 5, max_speakers: int | None = 8):
        self.token = token
        self.min_speakers = min_speakers
        self.max_speakers = max_speakers

    def diarize_span(self, wav: Path, start: float, end: float) -> list[Turn]:
        import torch

        pipe = _load_pipeline(self.token)
        data, sr = read_clip(wav, start, end)
        if data.ndim > 1:
            data = data.mean(axis=1)
        kw = {}
        if self.min_speakers:
            kw["min_speakers"] = self.min_speakers
        if self.max_speakers:
            kw["max_speakers"] = self.max_speakers
        wave = torch.from_numpy(np.ascontiguousarray(data, dtype="float32")).unsqueeze(0)
        res = pipe({"waveform": wave, "sample_rate": sr}, **kw)
        # Not the "exclusive" annotation: it removes overlapping speech, and
        # assemble() needs the overlaps to flag crosstalk.
        return [Turn(t.start + start, t.end + start, t.cluster)
                for t in turns_from_annotation(res.speaker_diarization)]


class PyannoteEmbedder:
    """Per-span speaker embeddings from the community-1 pipeline's embedding model."""

    def __init__(self, token: str, batch_size: int = 64):
        self.token = token
        self.batch_size = batch_size
        self._model = None

    def _load(self):
        if self._model is None:
            self._model = _load_pipeline(self.token)._embedding
        return self._model

    def embed(self, wav: Path, spans: list[tuple[float, float]]) -> np.ndarray:
        import torch
        if not spans:
            return np.zeros((0, 0), dtype="float32")
        model = self._load()
        rows: list[np.ndarray] = []
        # Neighbouring clips of the same length go through the model together, which
        # is faster for equal windows and gives the same numbers.
        for i in range(0, len(spans), self.batch_size):
            clips = []
            for s, e in spans[i:i + self.batch_size]:
                samples, _ = read_clip(wav, s, e)
                if samples.ndim > 1:
                    samples = samples.mean(axis=1)
                clips.append(samples)
            with torch.inference_mode():
                for _, same in groupby(clips, key=len):
                    out = model(torch.from_numpy(np.stack(list(same)))[:, None, :])
                    rows.extend(np.asarray(out))
        return np.stack(rows)

    def embed_samples(self, samples: np.ndarray, sr: int) -> np.ndarray:
        """One embedding for an in-memory clip (used when review teaches a voice)."""
        import torch
        if samples.ndim > 1:
            samples = samples.mean(axis=1)
        with torch.inference_mode():
            out = self._load()(torch.from_numpy(np.ascontiguousarray(samples, dtype="float32"))
                               [None, None, :])
        return np.asarray(out).reshape(-1)
