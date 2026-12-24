import json
import re

import pytest

from tablescribe.brief import (as_text, is_outdated, load_brief, progress, recordings,
                               write_brief)
from tablescribe.config import TableConfig
from tablescribe.models import Segment, load_segments, save_json

CFG = TableConfig(kind="game", host="Dana", players={"Robin": "Thistle"}, part_order=["s05-x", "s05"])


def add(data, sid, *texts):
    save_json(data / "sessions" / sid / "labeled.json",
              [Segment(i, i * 5.0, i * 5.0 + 4, t, "A", person="Dana") for i, t in enumerate(texts)])


@pytest.fixture
def data(tmp_path):
    d = tmp_path / "data"
    add(d, "s05", "Grimsby waits.", "He owes you a boat.")
    add(d, "s05-x", "You wake up.")
    add(d, "s04", "The door is locked.")
    (d / "sessions" / "s06").mkdir()  # not finished
    return d


class Claude:
    """Notes: one promise per line. Brief: one point per note, and one that rests on nothing."""

    def __init__(self):
        self.read, self.brief = [], ""

    def __call__(self, prompt):
        if "TRANSCRIPT:" in prompt:
            lines = [ln.split(" | ") for ln in prompt.split("TRANSCRIPT:\n")[1].splitlines()]
            self.read.append(lines[0][2])
            return json.dumps({"ending": "At " + lines[-1][2], "promises":
                               [{"line": int(i), "text": w} for i, _, w in lines] + [{"line": 99, "text": "made up"}]})
        self.brief = prompt
        refs = re.findall(r"^(n\d+) \|", prompt, re.M)
        return "Here: " + json.dumps({"promises": [{"text": "p" + r, "refs": [r, "n99"]} for r in refs],
                                      "questions": [{"text": "from nowhere", "refs": ["n77"]}],
                                      "npcs": [{"who": "Grimsby", "text": "He is late.", "refs": refs[:1]}]})


def test_recordings_are_in_the_order_they_were_played(data):
    assert recordings(data, CFG) == ["s04", "s05-x", "s05"]


def test_a_brief_points_at_lines_and_drops_what_rests_on_nothing(data):
    c = Claude()
    out = write_brief(data, CFG, c)
    assert "made up" not in c.brief and "HOW THE LAST SESSION ENDED: At He owes you a boat." in c.brief
    assert [(p["text"], p["from"][0]["session"], p["from"][0]["start"]) for p in out["promises"]] == [
        ("pn1", "s04", 0.0), ("pn2", "s05-x", 0.0), ("pn3", "s05", 0.0), ("pn4", "s05", 5.0)]
    assert out["questions"] == [] and out["last"] == 5
    assert load_brief(data) == out
    text = as_text(out)
    assert "# Before session 6" in text and "- **Grimsby:** He is late. (session 4)" in text


def test_only_changed_sessions_are_read_again(data):
    c = Claude()
    out = write_brief(data, CFG, c)
    assert len(c.read) == 3 and not is_outdated(data, CFG, out) and progress(data, CFG) == 0.9
    write_brief(data, CFG, c)
    assert len(c.read) == 3
    path = data / "sessions" / "s04" / "labeled.json"
    segs = load_segments(path)
    segs[0].text = "The door is open."
    save_json(path, segs)
    import os
    os.utime(path, (path.stat().st_atime, (data / "brief.json").stat().st_mtime + 5))
    assert is_outdated(data, CFG, out)
    write_brief(data, CFG, c)
    assert c.read[3:] == ["The door is open."]


def test_a_useless_answer_writes_no_brief(data):
    with pytest.raises(RuntimeError, match="Try again"):
        write_brief(data, CFG, lambda p: "I cannot do that.")
    assert load_brief(data) is None


def test_a_meeting_gets_an_overview_without_game_words(tmp_path):
    cfg, d = TableConfig(kind="meeting", host="Dana", players={"Robin": ""}), tmp_path / "data"
    add(d, "s01", "We ship on Friday.")
    add(d, "budget-review", "Who pays?")
    seen = []

    def claude(prompt):
        seen.append(prompt)
        if "TRANSCRIPT:" in prompt:
            return json.dumps({"ending": "Done.", "decisions": [{"line": 0, "text": "a date"}]})
        return json.dumps({"decisions": [{"text": "Ship Friday.", "refs": ["n1"]}]})
    out = write_brief(d, cfg, claude)
    assert len(out["of"]) == 2 and "## Decided" in as_text(out)
    assert not re.search(r"\b(DM|NPC|player|game|character)s?\b", " ".join(seen).replace('"characters"', ""))
    assert is_outdated(d, CFG, out)
