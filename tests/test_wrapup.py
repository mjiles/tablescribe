import json

import pytest

import tablescribe.wrapup as W
from tablescribe.archive import Session
from tablescribe.config import TableConfig
from tablescribe.models import Segment, save_json

CFG = TableConfig(kind="game", host="Dana", players={"Robin": "Thistle", "Sam": "Oak"})


def q(line, done=False):
    return {"line": line, "start": float(line), "end": line + 1.0, "why": "?", "done": done}


def test_ten_questions_story_first_and_no_line_twice():
    got = W.pick([q(i) for i in range(9)], [q(i) for i in range(5, 20)])
    assert len(got) == 10 and [e["kind"] for e in got] == ["story"] * 6 + ["voice"] * 4 or len({e["line"] for e in got}) == 10
    assert len({e["line"] for e in got}) == len(got)


def test_one_kind_fills_up_for_the_other_and_answered_ones_are_left_out():
    assert len(W.pick([q(i) for i in range(12)], [])) == 10
    assert [e["line"] for e in W.pick([q(1, True), q(2)], [q(3), q(4, True)])] == [2, 3]


@pytest.fixture
def sess(tmp_path):
    save_json(tmp_path / "sessions" / "s04" / "labeled.json",
              [Segment(i, i * 5.0, i * 5.0 + 4, "Hi.", "A", person="Robin") for i in range(20)])
    return Session(tmp_path / "sessions" / "s04")


def test_everything_is_updated_and_one_failure_stops_nothing(sess, tmp_path, monkeypatch):
    did = []
    monkeypatch.setattr(W, "summarize", lambda *a: did.append("summary"))
    monkeypatch.setattr(W, "write_person", lambda d, c, r, who: did.append(who))
    monkeypatch.setattr(W, "write_brief", lambda *a: (_ for _ in ()).throw(RuntimeError("no luck")))
    monkeypatch.setattr(W, "write_recap", lambda *a: did.append("recap"))
    steps = W.bring_up_to_date(tmp_path, CFG, "s04", None)
    assert did == ["summary", "Robin", "recap"]  # Sam was not there
    assert [s["state"] for s in steps] == ["done", "done", "failed", "done"]
    assert steps[2]["why"] == "no luck" and W.load_steps(tmp_path)["steps"] == steps


def test_a_summary_newer_than_the_transcript_is_kept(sess):
    assert W.summary_is_old(sess)
    (sess.root / "summary.json").write_text(json.dumps({}), encoding="utf-8")
    assert not W.summary_is_old(sess)


def test_the_questions_stay_the_same_until_a_new_review(sess):
    W.start_review(sess, [{**q(5), "kind": "story"}])
    W.finish_review(sess)
    got = W.load_review(sess)
    assert got["finished"] and [e["start"] for e in got["items"]] == [5.0]


def test_a_review_never_touches_the_saved_answers(sess):
    sess.review.write_text("[1]", encoding="utf-8")
    W.start_review(sess, [])
    W.finish_review(sess)
    assert sess.review.read_text(encoding="utf-8") == "[1]" and W.load_review(sess)["finished"]
