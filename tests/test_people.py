import json

import numpy as np
import pytest

from tablescribe.archive import Session
from tablescribe.config import TableConfig
from tablescribe.models import Segment, load_segments, save_json
from tablescribe.people import People, context_prompt, load_context, read_context, write_person
from tablescribe.voices import VoiceLibrary

CFG = TableConfig(kind="game", host="Dana", players={"Robin": "Thistle", "Sam": "Brindle"})
AXIS = {"Dana": 0, "Robin": 1, "Sam": 2}


def add(data, sid, *people):
    sess = Session(data / "sessions" / sid)
    segs = [Segment(i, i * 5.0, i * 5.0 + 4, f"line {i} has these five words", "A", person=p,
                    role="narration" if p == "Dana" else "ooc" if i % 4 == 3 else f"pc:{CFG.players[p]}")
            for i, p in enumerate(people)]
    save_json(sess.segments, segs)
    save_json(sess.labeled_json, segs)
    np.savez(sess.embeddings, **{str(s.id): np.eye(4)[AXIS[s.person]] for s in segs})
    return sess


@pytest.fixture
def data(tmp_path):
    d = tmp_path / "data"
    add(d, "s04", *["Dana", "Robin", "Sam", "Robin"] * 16)
    lib = VoiceLibrary(d / "voices")
    for p, i in AXIS.items():
        lib.add(p, np.eye(4)[i])
    return d


def said(*items):
    return lambda prompt: json.dumps([{"line": i, "who": w, "why": "answers to it", "sure": s} for i, w, s in items])


def page(data, who):
    return People(data, CFG, VoiceLibrary(data / "voices")).person(who)


def test_numbers_come_from_clear_lines(data):
    got = page(data, "Robin")
    assert got["lines"] == 32 and got["story"] == 50 and got["read"] == 0 and got["words"] == []
    assert got["over_time"][0]["name"] == "Session 4" and got["over_time"][0]["even"] == 50
    assert len(got["voice"]) == 8 and all(v["who"] == "Robin" for v in got["voice"])
    assert page(data, "Dana")["host"]


def test_the_words_agree_or_disagree_with_the_voice(data):
    sess = Session(data / "sessions" / "s04")
    # a character's name counts, an unknown name or line does not, nor does a weak guess
    read_context(sess, CFG, said((1, "Thistle", 90), (2, "Robin", 95), (5, "Zorp", 99), (7, "Robin", 40), (999, "Sam", 99)))
    got = page(data, "Robin")
    assert [d["line"] for d in got["words"]] == [1] and got["words"][0]["why"] == "answers to it"
    assert [(d["line"], d["who"], d["words"]) for d in got["unsure"]] == [(2, "Sam", "Robin")]
    assert [d["line"] for d in page(data, "Sam")["unsure"]] == [2]


def test_words_are_read_again_only_when_they_change(data):
    sess = Session(data / "sessions" / "s04")
    calls = []

    def runner(prompt):
        calls.append(prompt)
        return "[]"
    read_context(sess, CFG, runner)
    read_context(sess, CFG, runner)
    assert len(calls) == 1 and "| Robin |" not in calls[0]  # no names on the lines
    segs = load_segments(sess.labeled_json)
    segs[0].person = "Sam"  # who said it does not matter here
    save_json(sess.labeled_json, segs)
    assert load_context(sess, segs, CFG) == {}
    segs[0].text = "other words"
    assert load_context(sess, segs, CFG) is None


def test_an_unusable_reading_is_an_error_and_saves_nothing(data):
    sess = Session(data / "sessions" / "s04")
    with pytest.raises(RuntimeError, match="Try again"):
        read_context(sess, CFG, lambda p: "I cannot do that.")
    assert not (sess.root / "context.json").exists()


def test_a_write_up_rests_on_lines_and_drops_the_rest(data):
    add(data, "s05", *["Robin", "Sam"] * 16)

    def runner(prompt):
        if "LINES:" not in prompt:
            return "[]"
        return json.dumps({"story": [{"text": "Took the boat.", "refs": ["n1", "n999"]}, {"text": "Made up.", "refs": []}],
                           "play": [{"text": "Asks first.", "refs": ["n2"]}]})
    out = write_person(data, CFG, runner, "Robin")
    assert out["of"] == ["s05"] and [d["text"] for d in out["story"]] == ["Took the boat."]
    assert out["story"][0]["from"][0]["title"] == "Session 5"
    assert write_person(data, CFG, runner, "Robin", everything=True)["of"] == ["s04", "s05"]
    assert page(data, "Robin")["writeup"]["all"]


def test_only_a_game_is_asked_for_players():
    segs = [Segment(0, 0, 1, "hello", None)]
    meeting = context_prompt(segs, 0, 0, TableConfig(kind="meeting", host="Dana", players={"Robin": ""}))
    assert "work meeting" in meeting and "player" not in meeting and "plays" not in meeting
    assert "do not list lines by Dana" in context_prompt(segs, 0, 0, CFG)


def test_a_write_up_leaves_out_stray_lines(data):
    add(data, "s03", *["Dana"] * 30, "Robin", "Robin")  # Robin was not there: two wrong matches
    read_context(Session(data / "sessions" / "s04"), CFG, said((1, "Sam", 95), (3, "Sam", 60)))
    seen = []

    def runner(prompt):
        if "LINES:" not in prompt:
            return "[]"
        seen.append(prompt)
        return json.dumps({"story": [{"text": "Rowed.", "refs": ["n1"]}], "play": []})
    write_person(data, CFG, runner, "Robin", everything=True)
    assert "Session 3" not in seen[0] and "Session 4" in seen[0]
    assert "| line 1 has" not in seen[0] and "| line 3 has" in seen[0]
    got = page(data, "Robin")
    assert got["lines"] == 32 and {v["session"] for v in got["voice"]} == {"s04"}


def test_a_locked_progress_file_does_not_stop_a_write_up(data, monkeypatch):
    import tablescribe.people as people
    save = people._save

    def locked(path, d):
        if path.name == "progress.json":
            raise PermissionError("in use")
        save(path, d)
    monkeypatch.setattr(people, "_save", locked)
    reply = json.dumps({"story": [{"text": "Rowed.", "refs": ["n1"]}], "play": []})
    assert write_person(data, CFG, lambda p: reply if "LINES:" in p else "[]", "Robin")["story"]
