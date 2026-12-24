from pathlib import Path

import pytest

from tablescribe.models import Word, save_json
from tablescribe.transcribe import (NAMES_CHARS, STYLE, FasterWhisperTranscriber,
                                    listen_for, transcribe)
from tests.fakes import FakeTranscriber


def test_chunks_cover_file_and_offset_times(tmp_path):
    t = FakeTranscriber([(5.0, 5.4, "hello")])  # local 5 s: past each overlap midpoint
    words = transcribe(Path("x.wav"), 1500, tmp_path / "chunks", t)
    assert [w.start for w in words] == pytest.approx([5.0, 600.0, 1195.0])
    assert len(list((tmp_path / "chunks").glob("*.json"))) == 3


def test_resume_skips_finished_chunks(tmp_path):
    chunks = tmp_path / "chunks"
    save_json(chunks / "000.json", [Word(1.0, 1.4, "done", 0.9)])
    t = FakeTranscriber()
    words = transcribe(Path("x.wav"), 1500, chunks, t)
    assert len(t.calls) == 2
    assert words[0].text == "done"


def test_overlap_words_not_duplicated(tmp_path):
    # chunk 0 and chunk 1 (starting at 595) both report "dup" at 597.0, inside the overlap.
    class Overlap:
        def transcribe_span(self, wav, start, end):
            if start == 0:
                return [Word(1.0, 1.4, "a", .9), Word(597.0, 597.5, "dup", .9)]
            if start == 595:
                return [Word(597.0, 597.5, "dup", .9), Word(601.0, 601.5, "b", .9)]
            return []

    words = transcribe(Path("x.wav"), 1000, tmp_path / "c", Overlap())
    assert [w.text for w in words] == ["a", "dup", "b"]


def test_empty_chunk_still_saved(tmp_path):
    t = FakeTranscriber([])
    assert transcribe(Path("x.wav"), 100, tmp_path / "c", t) == []
    assert (tmp_path / "c" / "000.json").exists()


def test_jittered_boundary_word_appears_once(tmp_path):
    class Jitter:
        def transcribe_span(self, wav, start, end):
            if start == 0:
                return [Word(597.3, 597.8, "dup", .9)]
            return [Word(597.4, 597.9, "dup", .9), Word(601.0, 601.5, "b", .9)]

    words = transcribe(Path("x.wav"), 1000, tmp_path / "c", Jitter())
    assert [w.text for w in words] == ["dup", "b"]


def test_overlapping_words_within_a_chunk_both_kept(tmp_path):
    t = FakeTranscriber([(1.0, 1.6, "a"), (1.4, 2.0, "b")])
    words = transcribe(Path("x.wav"), 100, tmp_path / "c", t)
    assert [w.text for w in words] == ["a", "b"]


def test_last_chunk_is_clamped_to_duration(tmp_path):
    t = FakeTranscriber()
    transcribe(Path("x.wav"), 1500, tmp_path / "c", t, chunk_s=600, overlap_s=5)
    assert t.calls == [(0, 600), (595, 1195), (1190, 1500)]


def test_names_come_first_and_the_style_is_never_cut():
    assert listen_for([]) == STYLE
    many = listen_for(["Thistle", "Brom", "Thistle"] + [f"Name{i} Of Place" for i in range(200)])
    assert many.startswith("Thistle, Brom, Name0 Of Place, ") and many.endswith(". " + STYLE)
    assert len(many) <= NAMES_CHARS + len(STYLE) + 2


def test_the_model_never_copies_its_own_last_words(tmp_path):
    import numpy as np
    import soundfile as sf
    sf.write(tmp_path / "a.wav", np.zeros(16000, dtype="float32"), 16000)
    seen = {}

    class Model:
        def transcribe(self, samples, **kw):
            seen.update(kw)
            return [], None

    t = FasterWhisperTranscriber(names=["Grimsby"])
    t._model = Model()
    assert t.transcribe_span(tmp_path / "a.wav", 0, 1) == []
    assert seen["condition_on_previous_text"] is False
    assert seen["hotwords"] == "Grimsby. " + STYLE and "initial_prompt" not in seen
