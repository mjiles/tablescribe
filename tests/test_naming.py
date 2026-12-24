import numpy as np
import pytest
import soundfile as sf

from tablescribe.config import TableConfig
from tablescribe.models import Segment
from tablescribe.naming import name_voices
from tablescribe.voices import VoiceLibrary
from tests.fakes import FakeIO, FakePlayer

CFG = TableConfig(kind="game", host="Dana", players={"Eli": "Orc", "Fay": "Elf"})
# menu: 1 Dana, 2 Eli, 3 Fay, 4 two people, 5 skip


@pytest.fixture
def wav(tmp_path):
    p = tmp_path / "a.wav"
    sf.write(p, np.zeros(16000 * 60, dtype="float32"), 16000)
    return p


def v(*xs):
    return np.array(xs, dtype=float)


def mk(n, embs, flags=None, dur=2.0):
    segs = [Segment(i, 4.0 * i, 4.0 * i + dur, f"t{i}", None, flags=list((flags or {}).get(i, [])))
            for i in range(n)]
    return segs, {i: embs[i] for i in range(n)}


def test_names_clip_adds_embedding_and_relabels(tmp_path, wav):
    embs = [v(1, 0), v(1, 0.02), v(0, 1)]
    segs, se = mk(3, embs)
    lib = VoiceLibrary(tmp_path / "v")
    lib.add("Eli", v(0, 1))  # a reference so matching has a library
    io, pl = FakeIO(["1", "q"]), FakePlayer()
    n = name_voices(segs, se, wav, lib, CFG, io, pl)
    assert n == 1 and lib.count("Dana") == 1 and len(pl.calls) >= 1
    assert segs[0].person == "Dana" and segs[1].person == "Dana" and segs[2].person == "Eli"


def test_two_people_and_skip_add_nothing(tmp_path, wav):
    segs, se = mk(3, [v(1, 0), v(0, 1), v(1, 1)])
    lib = VoiceLibrary(tmp_path / "v")
    io = FakeIO(["4", "5", "q"])
    assert name_voices(segs, se, wav, lib, CFG, io, FakePlayer()) == 0
    assert lib.people() == []


def test_picks_varied_by_segment_id(tmp_path, wav):
    embs = [v(1, 0), v(1, 0.01), v(1, 0.02), v(0, 1), v(0.01, 1), v(0.02, 1)]
    segs, se = mk(6, embs)
    lib = VoiceLibrary(tmp_path / "v")
    io = FakeIO(["1", "1", "q"])
    name_voices(segs, se, wav, lib, CFG, io, FakePlayer())
    stored = lib._load("Dana")
    assert len(stored) == 2
    assert {round(float(r[0])) for r in stored} == {0, 1}  # one from each group


def test_stops_when_everyone_reaches_target(tmp_path, wav):
    segs, se = mk(6, [v(1, 0), v(0, 1), v(1, 1), v(1, 2), v(2, 1), v(3, 1)])
    lib = VoiceLibrary(tmp_path / "v")
    io = FakeIO(["1", "2", "3", "1", "1"])  # target 1 each: stops after three
    n = name_voices(segs, se, wav, lib, CFG, io, FakePlayer(), target_per_person=1)
    assert n == 3 and io.answers == ["1", "1"]


def test_min_clips_keeps_offering_past_a_full_library(tmp_path, wav):
    segs, se = mk(6, [v(1, 0), v(0, 1), v(1, 1), v(1, 2), v(2, 1), v(3, 1)])
    lib = VoiceLibrary(tmp_path / "v")
    for p in ("Dana", "Eli", "Fay"):
        lib.add(p, v(1, 1))  # everyone already at target 1
    io = FakeIO(["1", "2", "5", "3", "q"])
    n = name_voices(segs, se, wav, lib, CFG, io, FakePlayer(),
                    target_per_person=1, min_clips=4)
    assert len(io.prompts) == 4 and n == 3 and io.answers == ["q"]


def test_max_clips_limits_prompts(tmp_path, wav):
    segs, se = mk(6, [v(1, 0), v(0, 1), v(1, 1), v(1, 2), v(2, 1), v(3, 1)])
    io = FakeIO(["5"] * 10)
    name_voices(segs, se, wav, VoiceLibrary(tmp_path / "v"), CFG, io, FakePlayer(), max_clips=2)
    assert len(io.prompts) == 2


def test_quit_keeps_what_was_named(tmp_path, wav):
    segs, se = mk(3, [v(1, 0), v(0, 1), v(1, 1)])
    lib = VoiceLibrary(tmp_path / "v")
    n = name_voices(segs, se, wav, lib, CFG, FakeIO(["2", "q"]), FakePlayer())
    assert n == 1 and lib.count("Eli") == 1


def test_replay_and_context_play_again_and_bad_input_reasks(tmp_path, wav):
    segs, se = mk(2, [v(1, 0), v(0, 1)])
    pl = FakePlayer()
    lib = VoiceLibrary(tmp_path / "v")
    name_voices(segs, se, wav, lib, CFG, FakeIO(["r", "c", "zzz", "99", "q"]), pl, pad_s=3.0)
    assert len(pl.calls) == 3
    assert pl.calls[2][0] > pl.calls[0][0]  # context clip is longer than the plain clip
    assert lib.people() == []


def test_skips_short_crosstalk_and_missing_embedding(tmp_path, wav):
    segs = [Segment(0, 0, 1.0, "short", None), Segment(1, 4, 6, "x", None, flags=["crosstalk"]),
            Segment(2, 8, 10, "noemb", None), Segment(3, 12, 14, "ok", None)]
    se = {0: v(1, 0), 1: v(0, 1), 3: v(1, 1)}
    io, pl = FakeIO(["5"]), FakePlayer()
    name_voices(segs, se, wav, VoiceLibrary(tmp_path / "v"), CFG, io, pl)
    assert len(io.prompts) == 1 and len(pl.calls) == 1  # only segment 3 qualifies


def test_prefers_unknown_segments(tmp_path, wav):
    segs, se = mk(3, [v(1, 0), v(0, 1), v(1, 1)])
    segs[0].person, segs[0].person_score = "Dana", 0.9
    segs[1].person, segs[1].person_score = "Eli", 0.9
    pl = FakePlayer()
    lib = VoiceLibrary(tmp_path / "v")
    name_voices(segs, se, wav, lib, CFG, FakeIO(["3", "q"]), pl)
    assert lib.count("Fay") == 1 and np.allclose(lib._load("Fay")[0], v(1, 1))


def test_nan_voiceprints_are_never_offered(tmp_path, wav):
    segs, se = mk(2, [v(np.nan, 1), v(1, 0)])
    lib = VoiceLibrary(tmp_path / "v")
    io = FakeIO(["1", "q"])
    name_voices(segs, se, wav, lib, CFG, io, FakePlayer())  # must not raise
    assert lib.count("Dana") == 1 and io.said == ["Clip 1: t1"]


def test_excluded_segments_are_never_offered(tmp_path, wav):
    # Lines in the answer key must not teach the library, or eval scores itself.
    segs, se = mk(3, [v(1, 0), v(0, 1), v(1, 1)])
    io, pl = FakeIO(["1", "1", "1"]), FakePlayer()
    n = name_voices(segs, se, wav, VoiceLibrary(tmp_path / "v"), CFG, io, pl, exclude={0, 2})
    assert n == 1 and io.said == ["Clip 1: t1"]
