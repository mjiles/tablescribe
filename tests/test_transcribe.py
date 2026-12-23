from pathlib import Path

import pytest

from tablescribe.models import Word, save_json
from tablescribe.transcribe import glossary_prompt, transcribe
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


def test_glossary_prompt():
    assert glossary_prompt(["Aria", "Bram"]) == "Aria, Bram"
    assert glossary_prompt([]) is None


# ---- I7: whisper keeps only the last ~223 prompt tokens, so the prompt is capped ----

def test_glossary_prompt_puts_pc_names_first_and_caps_words():
    many = [f"Name{i} Of Place" for i in range(200)]  # 600 words
    p = glossary_prompt(many + ["Grimsby"], first=["Thistle", "Brom"])
    assert p.startswith("Thistle, Brom, ")
    assert len(p.replace(",", " ").split()) <= 150
    assert glossary_prompt(["Grimsby", "Thistle"], first=["Thistle"]) == "Thistle, Grimsby"
