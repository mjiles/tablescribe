import json

import pytest

from tablescribe.config import TableConfig
from tablescribe.models import Segment, save_json
from tablescribe.recap import change_recap, load_recap, write_recap

CFG = TableConfig(kind="game", host="Dana", players={"Robin": "Thistle"})


@pytest.fixture
def data(tmp_path):
    rows = [("Dana", "dm", "The door opens."), ("Dana", "ooc", "Next time the butler betrays you."),
            ("Robin", "ooc", "Pass the chips."), ("Robin", "pc", "I walk in.")]
    save_json(tmp_path / "sessions" / "s04" / "labeled.json",
              [Segment(i, i * 5.0, i * 5.0 + 4, t, "A", person=p, role=r) for i, (p, r, t) in enumerate(rows)])
    return tmp_path


def claude(prompt):
    claude.prompt = prompt
    return json.dumps({"parts": [{"text": "The door opened.", "lines": [1, 77]}, {"text": "A lie.", "lines": [77]}],
                       "check": [{"text": "Only Thistle saw it.", "line": 3}]})


def test_the_hosts_talk_outside_the_game_is_never_sent(data):
    out = write_recap(data, CFG, claude)
    assert "butler" not in claude.prompt and "I walk in." in claude.prompt
    assert out["text"] == "The door opened." and out["approved"] is None
    assert out["parts"][0]["from"] == [{"session": "s04", "start": 0.0, "end": 4.0}]
    assert out["check"][0]["from"][0]["start"] == 15.0


def test_approval_is_for_these_words_only(data):
    write_recap(data, CFG, claude)
    assert change_recap(data, "Mine.", True)["approved"]
    assert change_recap(data, "Mine, changed.", False)["approved"] is None
    with pytest.raises(ValueError):
        change_recap(data, "  ", True)


def test_a_new_draft_keeps_the_one_approved_before(data):
    write_recap(data, CFG, claude)
    change_recap(data, "Mine.", True)
    for _ in range(2):
        write_recap(data, CFG, claude)
    assert load_recap(data)["before"]["text"] == "Mine." and load_recap(data)["approved"] is None


def test_unusable_or_missing(data, tmp_path):
    with pytest.raises(RuntimeError):
        write_recap(data, CFG, lambda p: '{"parts": [{"text": "x", "lines": []}]}')
    assert load_recap(data) is None
    with pytest.raises(RuntimeError):
        write_recap(tmp_path / "none", CFG, claude)
