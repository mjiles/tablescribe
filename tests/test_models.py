from tablescribe.models import Segment, Word, Turn, save_json, load_segments, load_words, load_turns


def test_segment_roundtrip(tmp_path):
    s = [Segment(0, 1.0, 2.0, "hi", "SPK_0", flags=["crosstalk"])]
    save_json(tmp_path / "s.json", s)
    assert load_segments(tmp_path / "s.json") == s


def test_segment_defaults_not_shared():
    a, b = Segment(0, 0, 1, "x", None), Segment(1, 0, 1, "y", None)
    a.flags.append("f")
    assert b.flags == [] and b.person is None and b.confirmed is False


def test_words_and_turns_roundtrip(tmp_path):
    w = [Word(0.0, 0.5, "hey", 0.9)]
    t = [Turn(0.0, 1.0, "SPK_1")]
    save_json(tmp_path / "w.json", w)
    save_json(tmp_path / "t.json", t)
    assert load_words(tmp_path / "w.json") == w
    assert load_turns(tmp_path / "t.json") == t
