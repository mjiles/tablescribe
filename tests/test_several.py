import json

import numpy as np
import pytest
import soundfile as sf

from tablescribe.archive import Session
from tablescribe.config import TableConfig
from tablescribe.evaluate import GoldLine, score
from tablescribe.models import Segment, Turn, save_json
from tablescribe.pipeline import embed_short, finish_session, load_short, match_session, Settings
from tablescribe.several import (apply_several, chance, find_several, load_chances, second_voice)
from tablescribe.voices import VoiceLibrary, apply_matches, chances
from tests.fakes import FakeEmbedder

CFG = TableConfig(kind="game", host="Dana", players={"Robin": "Thistle"})
A, B = np.eye(4)[0], np.eye(4)[1]


def seg(i, start, end, person="Dana", flags=(), text="so what now"):
    return Segment(i, start, end, text, "X", person=person, flags=list(flags), source_text=text)


@pytest.fixture
def lib(tmp_path):
    lib = VoiceLibrary(tmp_path / "voices")
    for _ in range(5):
        lib.add("Dana", A)
        lib.add("Robin", B)
    return lib


@pytest.fixture
def sess(tmp_path):
    s = Session(tmp_path / "s04")
    s.root.mkdir()
    sf.write(s.audio, np.zeros(16000 * 20, dtype="float32"), 16000)
    save_json(s.diarization, [Turn(0, 10, "X"), Turn(1, 3, "Y")])
    save_json(s.segments, [seg(0, 0, 4, None, ["crosstalk"]), seg(1, 5, 8, None, ["crosstalk"]),
                           seg(2, 9, 9.5, None)])
    np.savez(s.embeddings, **{"0": A, "1": A})
    return s


def reply(*several):
    calls = []

    def runner(prompt):
        calls.append(prompt)
        if "several" not in prompt:
            return "[]"  # the role pass
        return json.dumps([{"line": i, "who": "Dana", "several": i in several, "sure": 90}
                           for i in range(3)])
    runner.calls = calls
    return runner


def test_second_voice_counts_only_the_other_people():
    turns = [Turn(0, 4, "X"), Turn(1, 2, "Y"), Turn(1.5, 2.5, "Y"), Turn(9, 10, "Z")]
    seconds, voices = second_voice(seg(0, 0, 4), turns)
    assert seconds == pytest.approx(1.5) and voices == 2
    assert second_voice(seg(0, 20, 21), turns) == (0, 0)


def test_words_and_turns_together_decide():
    one, two = [Turn(0, 4, "X")], [Turn(0, 4, "X"), Turn(1, 2, "Y")]
    s = seg(0, 0, 4)
    assert chance(s, one, False) < 0.3 < 0.7 < chance(s, two, True)
    assert chance(s, two, False) < chance(s, two, True)


def test_answers_are_saved_and_asked_once(sess):
    segs, run = [seg(0, 0, 4), seg(1, 5, 8)], reply(0)
    first = find_several(sess, segs, CFG, run)
    assert first[0] > 0.7 > 0.3 > first[1] and len(run.calls) == 1
    assert find_several(sess, segs, CFG, run) == first and len(run.calls) == 1
    moved = [seg(0, 0, 2), seg(5, 5, 8)]  # another line now has id 0
    assert load_chances(sess, moved) == {5: first[1]}


def test_a_failed_check_leaves_the_old_flag(sess):
    def broken(prompt):
        raise RuntimeError("cli down")
    segs = [seg(0, 0, 4, flags=["crosstalk"])]
    with pytest.warns(UserWarning):
        got = find_several(sess, segs, CFG, broken)
    apply_several(segs, got)
    assert got == {} and segs[0].flags == ["crosstalk"]


def test_flags_are_replaced_but_checked_lines_are_not():
    segs = [seg(0, 0, 1, flags=["crosstalk"]), seg(1, 1, 2), seg(2, 2, 3),
            seg(3, 3, 4, flags=["crosstalk-confirmed:Dana,Robin"])]
    apply_several(segs, {0: 0.1, 1: 0.5, 2: 0.9, 3: 0.1})
    assert [s.flags for s in segs] == [[], ["crosstalk"], ["several"],
                                       ["crosstalk-confirmed:Dana,Robin"]]


def test_short_lines_use_their_own_sound_or_nobody(lib):
    segs = [seg(0, 0, 3), seg(1, 3, 3.5), seg(2, 3.6, 4.1), seg(3, 4.2, 4.6)]
    apply_matches(segs, {0: A}, lib, short_embs={1: B, 2: A + B})
    assert [s.person for s in segs] == ["Dana", "Robin", None, "Dana"]
    assert segs[2].flags == ["unknown-voice"] and segs[3].flags == ["inferred-short"]


def test_finish_applies_both_and_keeps_them_on_a_rematch(sess, lib):
    e = FakeEmbedder(lambda a, b: B)
    embed_short(sess, e)
    embed_short(sess, e)
    assert len(e.calls) == 1 and e.calls[0] == [(pytest.approx(8.8), pytest.approx(9.7))]
    assert list(load_short(sess)) == [2]
    match_session(sess, CFG, lib, Settings())
    finish_session(sess, CFG, lib, reply(0))
    from tablescribe.models import load_segments
    for path in (sess.matched, sess.labeled_json):
        segs = load_segments(path)
        assert "several" in segs[0].flags and "crosstalk" not in segs[1].flags
        assert segs[2].person == "Robin"
    match_session(sess, CFG, lib, Settings())
    assert "several" in load_segments(sess.matched)[0].flags


def test_scoring_and_percentages_know_about_several(lib):
    gold = [GoldLine(0, 1, "crosstalk", "", ""), GoldLine(1, 2, "Dana", "", "")]
    m = score([seg(0, 0, 1, flags=["several"]), seg(1, 1, 2, flags=["several"])], gold)
    assert (m.person_accuracy, m.wrong_rate) == (0.5, 0.5)
    segs = [seg(0, 0, 2, flags=["several"]), seg(1, 2, 4), seg(2, 4, 6)]
    got = chances(segs, {0: A, 1: A, 2: A}, lib, {0: 0.9, 1: 0.1})
    assert got[0] == 0.9 and got[1] > got[2]
