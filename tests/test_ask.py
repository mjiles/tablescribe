import json

import pytest

from tablescribe.ask import ask, asked
from tablescribe.config import TableConfig
from tablescribe.models import Segment, save_json
from tablescribe.search import Library

CFG = TableConfig(kind="game", host="Dana", players={"Robin": "Thistle"})


@pytest.fixture
def data(tmp_path):
    for sid, texts in {"s04": ["Hello."] * 40 + ["Grimsby owes you a boat."] + ["Fine."] * 40,
                       "s05": ["Nothing here."] * 30}.items():
        save_json(tmp_path / "sessions" / sid / "labeled.json",
                  [Segment(i, i * 5.0, i * 5.0 + 4, t, "A", person="Dana") for i, t in enumerate(texts)])
    return tmp_path


class Claude:
    def __init__(self, answer, words=()):
        self.answer, self.words, self.seen = answer, list(words), []

    def __call__(self, prompt):
        if '{"words"' in prompt:
            return json.dumps({"words": self.words})
        self.seen.append(prompt)
        return json.dumps(self.answer(prompt) if callable(self.answer) else self.answer)


def boat(prompt):
    ref = next(ln.split(" | ")[0] for ln in prompt.splitlines() if "owes you a boat" in ln)
    return {"found": True, "answer": "A boat.", "points": [
        {"text": "Grimsby owes a boat.", "refs": [ref, "L999"]}, {"text": "made up", "refs": ["L999"]}]}


def test_an_answer_points_at_lines_and_only_what_fits_is_sent(data):
    c = Claude(boat)
    out = ask("What does Grimsby owe us?", data, CFG, Library(data), c)
    assert out["found"] and [p["text"] for p in out["points"]] == ["Grimsby owes a boat."]
    assert out["points"][0]["from"] == [{"session": "s04", "title": "Session 4", "start": 200.0, "end": 204.0}]
    assert "Nothing here." not in c.seen[0]
    assert asked(data)[0]["question"] == "What does Grimsby owe us?"


def test_other_words_find_what_the_question_does_not_say(data):
    c = Claude(boat, ["boat"])
    assert ask("Which vessel is coming?", data, CFG, Library(data), c)["found"]


@pytest.mark.parametrize("reply", [{"found": True, "answer": "Yes!", "points": []},
                                   {"found": True, "answer": "Yes!", "points": [{"text": "x", "refs": ["L999"]}]},
                                   {"found": "yes", "answer": "Yes!", "points": "none"}])
def test_an_answer_that_rests_on_nothing_is_not_given(data, reply):
    out = ask("Is Grimsby kind?", data, CFG, Library(data), Claude(reply))
    assert not out["found"] and "Yes" not in out["answer"]


def test_nothing_is_sent_when_nothing_fits(data):
    c = Claude({})
    out = ask("Where is Zanzibar?", data, CFG, Library(data), c)
    assert not out["found"] and c.seen == []


def test_a_question_without_content_is_refused_and_a_repeat_replaces_the_old_one(data):
    with pytest.raises(ValueError):
        ask("What is it?", data, CFG, Library(data), Claude({}))
    for _ in range(2):
        ask("Is Grimsby kind?", data, CFG, Library(data), Claude({"found": False, "answer": "Not said."}))
    assert len(asked(data)) == 1
