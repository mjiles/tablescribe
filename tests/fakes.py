"""Fakes for heavy models, shared by tests."""
from __future__ import annotations

from pathlib import Path

from tablescribe.models import Turn, Word


class FakeTranscriber:
    """Returns the given words (local times, relative to span start) for every span."""

    def __init__(self, local_words: list[tuple[float, float, str]] | None = None):
        self.local_words = local_words if local_words is not None else [(1.0, 1.4, "hello")]
        self.calls: list[tuple[float, float]] = []

    def transcribe_span(self, wav: Path, start: float, end: float) -> list[Word]:
        self.calls.append((start, end))
        return [Word(start + s, start + e, t, 0.9) for s, e, t in self.local_words
                if start + e <= end]


class FakeDiarizer:
    """Hears the given absolute-time turns, clipped to whichever span it is asked about."""

    def __init__(self, turns):
        self.turns = turns
        self.calls: list[tuple[float, float]] = []

    def diarize_span(self, wav: Path, start: float, end: float):
        self.calls.append((start, end))
        return [Turn(max(t.start, start), min(t.end, end), t.cluster) for t in self.turns
                if t.end > start and t.start < end]


class FakeEmbedder:
    """One row per span: [start, end, 1.0] so tests can tell rows apart."""

    def __init__(self, vec_for=None):
        self.calls: list[list[tuple[float, float]]] = []
        self.vec_for = vec_for  # optional: (start, end) -> vector

    def embed(self, wav: Path, spans):
        import numpy as np
        self.calls.append(list(spans))
        if self.vec_for is not None:
            return np.array([self.vec_for(s, e) for s, e in spans], dtype="float32")
        return np.array([[s, e, 1.0] for s, e in spans], dtype="float32").reshape(-1, 3)


class FlakyDiarizer(FakeDiarizer):
    """Raises on call number `fail_on` only (a crash mid-run; default: the first)."""

    def __init__(self, turns, fail_on: int = 1):
        super().__init__(turns)
        self.fail_on = fail_on
        self.n = 0

    def diarize_span(self, wav: Path, start: float, end: float):
        self.n += 1
        if self.n == self.fail_on:
            raise RuntimeError("laptop went to sleep")
        return super().diarize_span(wav, start, end)


class FakeIO:
    """Scripted answers; once they run out it answers 'q' so a loop can never hang."""

    def __init__(self, answers):
        self.answers = list(answers)
        self.prompts: list[str] = []
        self.said: list[str] = []
        self.discarded_at: list[int] = []  # prompts asked so far at each discard

    def discard_typed(self) -> None:
        self.discarded_at.append(len(self.prompts))

    def ask(self, prompt: str) -> str:
        self.prompts.append(prompt)
        return self.answers.pop(0) if self.answers else "q"

    def say(self, text: str) -> None:
        self.said.append(text)


class FakePlayer:
    """Records (n_samples, sample_rate) instead of making sound."""

    def __init__(self):
        self.calls: list[tuple[int, int]] = []

    def __call__(self, samples, sr) -> None:
        self.calls.append((len(samples), sr))
