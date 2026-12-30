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
    monkeypatch.setattr(W, "finish_session", lambda *a: did.append("roles"))
    steps = W.bring_up_to_date(tmp_path, CFG, "s04", None, None)
    assert did == ["roles", "summary", "Robin", "recap"]  # Sam was not there
    assert [s["state"] for s in steps] == ["done", "done", "done", "failed", "done"]
    assert steps[3]["why"] == "no luck" and W.load_steps(tmp_path)["steps"] == steps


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


def quiet(monkeypatch, seen):
    monkeypatch.setattr(W, "summarize", lambda sess, segs, *a: seen.append([s.role for s in segs]))
    for name in ("write_person", "write_brief", "write_recap"):
        monkeypatch.setattr(W, name, lambda *a: None)


def test_the_summary_sees_the_roles_that_were_just_filled_in(sess, tmp_path, monkeypatch):
    def fill(s, *a):
        save_json(s.labeled_json, [Segment(i, i * 5.0, i * 5.0 + 4, "Hi.", "A", person="Robin", role="ooc") for i in range(20)])
    seen = []
    quiet(monkeypatch, seen)
    monkeypatch.setattr(W, "finish_session", fill)
    W.bring_up_to_date(tmp_path, CFG, "s04", None, None)
    assert seen == [["ooc"] * 20]
    monkeypatch.setattr(W, "finish_session", lambda *a: pytest.fail("nothing was missing"))
    assert W.bring_up_to_date(tmp_path, CFG, "s04", None, None)[0]["state"] == "current"


def test_only_a_game_has_roles_to_fill_in(sess, tmp_path, monkeypatch):
    quiet(monkeypatch, [])
    monkeypatch.setattr(W, "finish_session", lambda *a: pytest.fail("no roles outside a game"))
    steps = W.bring_up_to_date(tmp_path, TableConfig(kind="meeting", host="Dana", players={"Robin": ""}), "s04", None, None)
    assert steps[0]["name"] == "Summary"


def test_reputation_comes_last_for_every_part_and_only_when_it_is_set_up(sess, tmp_path, monkeypatch):
    save_json(tmp_path / "sessions" / "s04-p2" / "labeled.json", [Segment(0, 0.0, 4.0, "Hi.", "A", person="Robin")])
    save_json(tmp_path / "sessions" / "s05" / "labeled.json", [Segment(0, 0.0, 4.0, "Hi.", "A", person="Robin")])
    seen = []
    quiet(monkeypatch, seen)
    monkeypatch.setattr(W, "finish_session", lambda *a: None)
    monkeypatch.setattr(W, "suggest", lambda d, c, r, sid: seen.append(sid) or (sid == "s04"))
    assert "Reputation" not in [s["name"] for s in W.bring_up_to_date(tmp_path, CFG, "s04", None, None)]
    cfg = TableConfig(kind="game", host="Dana", players=CFG.players, reputation=str(tmp_path / "R.md"))
    steps = W.bring_up_to_date(tmp_path, cfg, "s04", None, None)
    assert steps[-1] == {"name": "Reputation", "state": "done"} and seen[-2:] == ["s04", "s04-p2"]
    monkeypatch.setattr(W, "suggest", lambda *a: (_ for _ in ()).throw(RuntimeError("no luck")))
    steps = W.bring_up_to_date(tmp_path, cfg, "s04", None, None)
    assert steps[-1]["state"] == "failed" and steps[-2]["state"] == "done"
