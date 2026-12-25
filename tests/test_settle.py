import json

import numpy as np
import pytest

from tablescribe.archive import Session
from tablescribe.config import TableConfig
from tablescribe.models import Segment, load_segments, save_json
from tablescribe.pipeline import Settings, finish_session, match_session, rematch
from tablescribe.output import to_markdown
from tablescribe.people import note_absent
from tablescribe.settle import apply_settled, find_settled, is_open, load_settled
from tablescribe.voices import VoiceLibrary, chances

CFG = TableConfig(kind="game", host="Dana", players={"Robin": "Thistle", "Sam": "Brindle"})
PEOPLE = CFG.people


def line(i, person=None, *flags, **kw):
    return Segment(i, i * 3.0, i * 3.0 + 2, f"words {i}", "A", person=person, flags=list(flags), **kw)


@pytest.fixture
def lib(tmp_path):
    out = VoiceLibrary(tmp_path / "data" / "voices")
    for k, p in enumerate(PEOPLE):
        out.add(p, np.eye(4)[k])
    return out


@pytest.fixture
def sess(tmp_path):
    s = Session(tmp_path / "data" / "sessions" / "s04")
    s.root.mkdir(parents=True)
    return s


def said(*items):
    return json.dumps([{"line": i, "who": w, "sure": n} for i, w, n in items])


def test_only_open_lines_are_named():
    segs = [line(0, "Dana"), line(1, None, "unknown-voice"), line(2, "Dana", "crosstalk"),
            line(3, "Dana", "crosstalk"), line(4, "Sam", "unclear:Sam|Robin"),
            line(5, "Dana", "crosstalk-confirmed:Dana,Sam"), line(6, "Dana", confirmed=True),
            line(7, None, "unknown-voice")]
    one = {"who": ["Robin"], "sure": 70}
    settled = {i: dict(one) for i in range(8)}
    settled[3]["sure"] = 85
    settled[7]["sure"] = 50
    apply_settled(segs, settled, PEOPLE)
    assert [s.person for s in segs] == ["Dana", "Robin", "Dana", "Robin", "Robin", "Dana", "Dana", None]
    assert segs[1].flags == ["from-words"] and segs[3].flags == ["from-words-shared"]
    assert segs[2].flags == ["crosstalk"] and not is_open(segs[1])
    assert "Robin:** words 1 _[from the conversation]_" in to_markdown(segs)


def test_several_names_make_a_shared_line():
    segs = [line(0, None, "unknown-voice"), line(1, None, "unknown-voice")]
    apply_settled(segs, {0: {"who": ["Robin", "Sam"], "sure": 45}, 1: {"who": ["Zed"], "sure": 99}}, PEOPLE)
    assert segs[0].flags == ["several"] and segs[1].person is None  # Zed left the group


def test_the_reading_is_saved_and_only_new_lines_are_read(sess, lib):
    segs, prompts = [line(0, "Dana"), line(1, None, "unknown-voice")], []

    def runner(prompt):
        prompts.append(prompt)
        return said((0, ["Dana"], 90), (1, ["Thistle"], 80), (1, ["Nobody"], 99), (9, ["Sam"], 99))
    prints = {0: np.eye(4)[0], 1: np.eye(4)[1] * 0.1}
    got = find_settled(sess, segs, CFG, lib, runner, prints, {1: 0.4})
    assert got[1] == {"who": ["Robin"], "sure": 80} and 9 not in got  # a character is their player
    assert "0 | Dana 100 | ? | words 0" in prompts[0] and "| 40 | words 1" in prompts[0]
    find_settled(sess, segs, CFG, lib, runner, prints, {})
    assert len(prompts) == 1
    segs[1].text = "other words"
    assert 1 not in load_settled(sess, segs)


def test_a_failed_reading_leaves_the_lines_open(sess, lib):
    segs = [line(0, None, "unknown-voice")]

    def broken(prompt):
        raise RuntimeError("limit reached")
    with pytest.warns(UserWarning):
        assert find_settled(sess, segs, CFG, lib, broken, {}, {}) == {}
    assert not (sess.root / "settled.json").exists()


def test_the_chance_shown_depends_on_how_it_was_named(lib):
    a, b = line(0, "Sam", "from-words"), line(1, "Sam", "from-words-shared")
    got = chances([a, b], {}, lib)
    assert got[0] > got[1] > 0.5


def test_finish_settles_and_a_later_match_keeps_it(sess, lib):
    segs = [line(0), line(1)]
    save_json(sess.segments, segs)
    np.savez(sess.embeddings, **{"0": np.eye(4)[0], "1": np.eye(4)[3]})  # nobody's voice

    def runner(prompt):
        if "voice match" in prompt:
            return said((1, ["Robin"], 90))
        return "[]"
    match_session(sess, CFG, lib, Settings())
    assert load_segments(sess.matched)[1].person is None
    with pytest.warns(UserWarning):
        finish_session(sess, CFG, lib, runner)
    assert load_segments(sess.labeled_json)[1].person == "Robin"
    again = load_segments(sess.matched)
    rematch(sess, again, lib, Settings())
    assert [s.person for s in again] == ["Dana", "Robin"]


def test_someone_not_there_is_not_matched(sess, lib):
    segs = [line(i, "Dana") for i in range(300)] + [line(300 + i, "Sam") for i in range(20)] \
        + [line(320, "Robin"), line(321, "Robin")]
    save_json(sess.labeled_json, segs)
    assert note_absent(sess, segs, CFG) == []  # the words were not read yet
    from tablescribe.people import read_context
    read_context(sess, CFG, lambda p: "[]")
    assert note_absent(sess, segs, CFG) == ["Robin"]
    np.savez(sess.embeddings, **{"320": np.eye(4)[1] + 0.8 * np.eye(4)[2]})
    again = load_segments(sess.labeled_json)
    rematch(sess, again, lib, Settings())
    assert again[320].person == "Sam"
    sess.review.write_text(json.dumps([{"start": 0, "end": 2, "names": ["Robin"], "text": ""}]), encoding="utf-8")
    assert note_absent(sess, segs, CFG) == []  # heard by ear: they were there
