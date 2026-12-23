import numpy as np

from tablescribe.models import Segment
from tablescribe.voices import VoiceLibrary, apply_matches


def v(*xs):
    a = np.array(xs, dtype=float)
    return a / np.linalg.norm(a)


def seg(i, start, end, cluster="SPK_0"):
    return Segment(id=i, start=start, end=end, text="x", cluster=cluster)


def make_lib(tmp_path):
    lib = VoiceLibrary(tmp_path / "voices")
    lib.add("Robin", v(1, 0, 0, 0))
    lib.add("Sam", v(0, 1, 0, 0))
    return lib


def test_match_returns_known_person(tmp_path):
    lib = VoiceLibrary(tmp_path)
    lib.add("Robin", v(1, 0, 0, 0))
    person, score, _ = lib.match(v(0.99, 0.1, 0, 0), 0.30, 0.05)
    assert person == "Robin" and score > 0.9


def test_stranger_stays_unknown(tmp_path):
    lib = make_lib(tmp_path)
    person, _, _ = lib.match(v(0, 0, 0, 1), 0.30, 0.05)
    assert person is None
    out = apply_matches([seg(0, 0, 3)], {0: v(0, 0, 0, 1)}, lib)
    assert out[0].person is None
    assert "unknown-voice" in out[0].flags


def test_close_call_is_unclear(tmp_path):
    lib = make_lib(tmp_path)
    out = apply_matches([seg(0, 0, 3)], {0: v(1.0, 0.98, 0, 0)}, lib)
    assert out[0].person in ("Robin", "Sam")
    other = "Sam" if out[0].person == "Robin" else "Robin"
    assert f"unclear:{out[0].person}|{other}" in out[0].flags


def test_clear_win_has_no_flags(tmp_path):
    lib = make_lib(tmp_path)
    out = apply_matches([seg(0, 0, 3)], {0: v(1, 0.1, 0, 0)}, lib)
    assert out[0].person == "Robin" and out[0].flags == []
    assert out[0].person_score > 0.9


def test_merged_cluster_split_by_voice(tmp_path):
    lib = make_lib(tmp_path)
    segs = [seg(0, 0, 3), seg(1, 4, 7)]
    out = apply_matches(segs, {0: v(1, 0.1, 0, 0), 1: v(0.1, 1, 0, 0)}, lib)
    assert [s.person for s in out] == ["Robin", "Sam"]


def test_short_segment_inherits_confident_neighbour(tmp_path):
    lib = make_lib(tmp_path)
    segs = [seg(0, 0, 3), seg(1, 5.0, 5.7)]
    out = apply_matches(segs, {0: v(1, 0.1, 0, 0)}, lib)
    assert out[1].person == "Robin"
    assert "inferred-short" in out[1].flags


def test_short_segment_without_neighbour_is_unknown(tmp_path):
    lib = make_lib(tmp_path)
    far = [seg(0, 0, 3), seg(1, 20.0, 20.7)]
    other_cluster = [seg(0, 0, 3, "SPK_1"), seg(1, 5.0, 5.7)]
    for segs in (far, other_cluster):
        out = apply_matches(segs, {0: v(1, 0.1, 0, 0)}, lib)
        assert out[1].person is None
        assert out[1].flags == ["unknown-voice"]


def test_short_segment_ignores_unclear_neighbour(tmp_path):
    lib = make_lib(tmp_path)
    segs = [seg(0, 0, 3), seg(1, 4.0, 4.7)]
    out = apply_matches(segs, {0: v(1.0, 0.98, 0, 0)}, lib)
    assert out[1].person is None and out[1].flags == ["unknown-voice"]


def test_add_accumulates_and_persists(tmp_path):
    lib = VoiceLibrary(tmp_path)
    lib.add("Robin", v(1, 0, 0, 0))
    lib.add("Robin", v(0, 1, 0, 0))
    again = VoiceLibrary(tmp_path)
    assert again.people() == ["Robin"]
    assert again.count("Robin") == 2
    person, score, _ = again.match(v(1, 1, 0, 0), 0.30, 0.05)
    assert person == "Robin" and score > 0.99  # mean of the two


def test_names_with_spaces_and_odd_chars_round_trip(tmp_path):
    lib = VoiceLibrary(tmp_path)
    for name in ["Mary Ann", "O'Neil/Jr", "Dr. Who.", "Zoë"]:
        lib.add(name, v(1, 0, 0, 0))
    again = VoiceLibrary(tmp_path)
    assert again.people() == sorted(["Mary Ann", "O'Neil/Jr", "Dr. Who.", "Zoë"])
    assert all(p.suffix == ".npy" and p.parent == tmp_path for p in tmp_path.iterdir())


def test_empty_library_matches_nobody(tmp_path):
    lib = VoiceLibrary(tmp_path / "none")
    assert lib.people() == []
    assert lib.match(v(1, 0, 0, 0), 0.3, 0.05)[0] is None
    out = apply_matches([seg(0, 0, 3)], {0: v(1, 0, 0, 0)}, lib)
    assert out[0].flags == ["unknown-voice"]


# ---- C2: non-finite voiceprints never enter or poison the library ----

def test_add_refuses_non_finite(tmp_path):
    import numpy as np
    import pytest
    lib = VoiceLibrary(tmp_path / "v")
    with pytest.raises(ValueError):
        lib.add("Eli", np.array([np.nan, 1.0]))
    with pytest.raises(ValueError):
        lib.add("Eli", np.array([np.inf, 1.0]))
    assert lib.people() == []


def test_non_finite_scores_are_unknown(tmp_path):
    import numpy as np
    from tablescribe.models import Segment
    lib = VoiceLibrary(tmp_path / "v")
    lib.add("Eli", np.array([1.0, 0.0]))
    assert lib.scores(np.array([np.nan, 0.0])) == []
    s = Segment(0, 0, 2, "x", "C")
    apply_matches([s], {0: np.array([np.nan, 1.0])}, lib)
    assert s.person is None and "unknown-voice" in s.flags


def test_remove_takes_out_one_matching_clip(tmp_path):
    lib = VoiceLibrary(tmp_path / "lib")
    for row in ([1.0, 0.0], [0.0, 1.0], [1.0, 0.0]):
        lib.add("Dana", np.array(row))
    lib.remove("Dana", np.array([1.0, 0.0]))
    assert lib._load("Dana").tolist() == [[1.0, 0.0], [0.0, 1.0]]  # the latest one goes
    lib.remove("Dana", np.array([5.0, 5.0]))  # not there: nothing happens
    assert lib.count("Dana") == 2


def test_remove_last_clip_removes_the_person(tmp_path):
    lib = VoiceLibrary(tmp_path / "lib")
    lib.add("Dana", np.array([1.0, 0.0]))
    lib.remove("Dana", np.array([1.0, 0.0]))
    lib.remove("Eli", np.array([1.0, 0.0]))
    assert lib.people() == []
