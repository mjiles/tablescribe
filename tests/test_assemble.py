from pathlib import Path

from tests.fakes import FakeEmbedder
from tablescribe.assemble import assemble, embed_segments
from tablescribe.models import Segment, Turn, Word


def W(s, e, t):
    return Word(s, e, t, 0.9)


def test_words_join_their_speakers_turn():
    words = [W(0.0, 0.4, "hello"), W(0.5, 0.9, "there"), W(5.0, 5.4, "hi"), W(5.5, 5.9, "back")]
    turns = [Turn(0, 2, "A"), Turn(4, 7, "B")]
    segs = assemble(words, turns)
    assert [(s.text, s.cluster) for s in segs] == [("hello there", "A"), ("hi back", "B")]
    assert [s.id for s in segs] == [0, 1]
    assert (segs[0].start, segs[0].end) == (0.0, 0.9)


def test_overlapping_turns_flag_crosstalk():
    words = [W(1.0, 2.0, "both")]
    turns = [Turn(0, 1.8, "A"), Turn(1.4, 4, "B")]  # midpoint 1.5 in both; A overlaps 0.8 vs B 0.6
    segs = assemble(words, turns)
    assert len(segs) == 1
    assert "crosstalk" in segs[0].flags
    assert segs[0].cluster == "A"


def test_word_in_no_turn_gets_no_cluster():
    segs = assemble([W(10.0, 10.4, "lost")], [Turn(0, 2, "A")])
    assert segs[0].cluster is None
    assert "no-speaker" in segs[0].flags


def test_word_stretched_over_a_pause_joins_the_turn_it_overlaps():
    # The transcriber starts the first word after a pause too early, so its
    # midpoint (1.45) is in the silence before the turn that speaks it.
    words = [W(0.0, 0.9, "business."), W(1.0, 1.9, "Perhaps"), W(1.9, 2.2, "you")]
    turns = [Turn(0, 0.95, "A"), Turn(1.6, 3, "B")]
    segs = assemble(words, turns)
    assert [(s.text, s.cluster, s.flags) for s in segs] == [
        ("business.", "A", []), ("Perhaps you", "B", [])]


def test_missed_word_takes_the_turn_it_overlaps_most():
    segs = assemble([W(1.0, 2.0, "would")], [Turn(0, 1.1, "A"), Turn(1.7, 3, "B")])
    assert segs[0].cluster == "B"


def test_word_just_outside_a_turn_joins_it():
    turns = [Turn(1.0, 2.0, "A")]
    assert assemble([W(0.6, 0.8, "so")], turns)[0].cluster == "A"  # 0.2 s away
    far = assemble([W(0.2, 0.6, "so")], turns)[0]  # 0.4 s away
    assert far.cluster is None and far.flags == ["no-speaker"]


def test_long_pause_splits_segment():
    words = [W(0.0, 0.5, "one"), W(3.0, 3.5, "two")]
    segs = assemble(words, [Turn(0, 5, "A")], max_gap=1.0)
    assert [s.text for s in segs] == ["one", "two"]
    assert all(s.cluster == "A" for s in segs)


def test_embed_segments_skips_short_ones():
    segs = [Segment(0, 0.0, 0.6, "a", "A"), Segment(1, 5.0, 7.0, "b", "A")]
    e = FakeEmbedder()
    out = embed_segments(Path("x.wav"), segs, e)
    assert list(out) == [1]
    assert e.calls == [[(5.0, 7.0)]]
    assert out[1].tolist() == [5.0, 7.0, 1.0]


class _Seg:
    def __init__(self, s, e):
        self.start, self.end = s, e


class FakeAnnotation:
    def __init__(self, tracks):
        self.tracks = tracks

    def itertracks(self, yield_label=False):
        assert yield_label
        for s, e, lab in self.tracks:
            yield _Seg(s, e), None, lab


def test_turns_from_annotation_keeps_overlapping_turns():
    from tablescribe.diarize import turns_from_annotation
    turns = turns_from_annotation(FakeAnnotation([(0.0, 2.0, "S0"), (1.0, 3.0, "S1")]))
    assert [(t.start, t.end, t.cluster) for t in turns] == [(0.0, 2.0, "S0"), (1.0, 3.0, "S1")]


def test_embed_segments_rejects_wrong_row_count():
    import numpy as np
    import pytest

    class Bad:
        def embed(self, wav, spans):
            return np.zeros((len(spans) - 1, 3))

    with pytest.raises(ValueError, match="rows"):
        embed_segments(Path("x.wav"), [Segment(0, 0.0, 2.0, "a", "A")], Bad())


# ---- I5: a segment never runs past 10 s, so one untrusted cluster can't blend people ----

def _stream(n, step=0.5, dur=0.4, texts=None):
    return [W(i * step, i * step + dur, (texts or {}).get(i, f"w{i}")) for i in range(n)]


def test_long_run_is_capped_at_ten_seconds():
    segs = assemble(_stream(50), [Turn(0, 30, "A")])  # 25 s of one cluster
    assert len(segs) >= 3
    assert all(s.end - s.start <= 10.0 for s in segs)
    assert [s.id for s in segs] == list(range(len(segs)))
    assert " ".join(s.text for s in segs) == " ".join(f"w{i}" for i in range(50))
    assert all(s.source_text == s.text for s in segs)


def test_split_prefers_the_largest_pause():
    words = _stream(14) + [W(7.6 + i * 0.5, 8.0 + i * 0.5, f"x{i}") for i in range(10)]
    segs = assemble(words, [Turn(0, 30, "A")])  # 0.9 s pause after w13 (ends 6.9)
    assert segs[0].text.endswith("w13") and segs[1].text.startswith("x0")


def test_split_prefers_sentence_end_over_tiny_gaps():
    segs = assemble(_stream(30, texts={15: "done."}), [Turn(0, 30, "A")])
    assert segs[0].text.endswith("done.")


def test_flags_follow_their_piece_after_split():
    words = _stream(30)
    turns = [Turn(0, 30, "A"), Turn(14.0, 14.5, "B")]  # w28 (14.0-14.4) overlaps B
    segs = assemble(words, turns)
    assert "crosstalk" not in segs[0].flags
    assert "crosstalk" in segs[-1].flags


# ---- I1: per-segment voiceprints are saved in batches and resume ----

def test_embeddings_resume_after_crash(tmp_path):
    import numpy as np
    import pytest
    segs = [Segment(i, 2.0 * i, 2.0 * i + 1.5, f"t{i}", "A") for i in range(7)]

    class Dying(FakeEmbedder):
        def embed(self, wav, spans):
            if len(self.calls) == 1:  # second batch dies
                raise RuntimeError("laptop went to sleep")
            return super().embed(wav, spans)

    with pytest.raises(RuntimeError):
        embed_segments(Path("x.wav"), segs, Dying(), parts_dir=tmp_path / "ep", batch=3)
    e = FakeEmbedder()
    out = embed_segments(Path("x.wav"), segs, e, parts_dir=tmp_path / "ep", batch=3)
    assert e.calls == [[(6.0, 7.5), (8.0, 9.5), (10.0, 11.5)], [(12.0, 13.5)]]
    assert sorted(out) == list(range(7))
    assert np.allclose(out[0], [0.0, 1.5, 1.0]) and np.allclose(out[6], [12.0, 13.5, 1.0])


def test_stale_embedding_part_is_recomputed(tmp_path):
    segs = [Segment(i, 2.0 * i, 2.0 * i + 1.5, f"t{i}", "A") for i in range(3)]
    embed_segments(Path("x.wav"), segs, FakeEmbedder(), parts_dir=tmp_path / "ep", batch=3)
    other = [Segment(i, 2.0 * i + 0.5, 2.0 * i + 2.0, f"u{i}", "A") for i in range(3)]
    other[1].id = 9  # different segment ids: the saved part is not for these
    e = FakeEmbedder()
    out = embed_segments(Path("x.wav"), other, e, parts_dir=tmp_path / "ep", batch=3)
    assert len(e.calls) == 1 and sorted(out) == [0, 2, 9]
