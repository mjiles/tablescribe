import json

import numpy as np
import pytest
import soundfile as sf

from tablescribe.archive import Session
from tablescribe.config import TableConfig
from tablescribe.evaluate import GoldLine, load_gold, score
from tablescribe.gold import label_gold
from tablescribe.models import Segment
from tests.fakes import FakeIO, FakePlayer

CFG = TableConfig(kind="game", host="Dana", players={"Eli": "Orc", "Fay": "Elf"})
SR = 16000


@pytest.fixture
def session(tmp_path):
    s = Session(tmp_path / "sess")
    s.root.mkdir()
    sf.write(s.audio, np.zeros(SR * 60, dtype="float32"), SR)
    return s


def segs():
    return [Segment(0, 1.0, 3.0, "before window", None, person="Dana", role="narration"),
            Segment(1, 10.0, 12.0, "I hit it", None, person="Fay", role="ooc"),
            Segment(2, 12.0, 14.0, "It falls", None, person="Dana", role="npc:Bob"),
            Segment(3, 14.0, 15.0, "um", None, person=None),
            Segment(4, 40.0, 42.0, "after window", None, person="Eli")]


def run(session, segments, answers, out, start=10.0, end=20.0):
    io, pl = FakeIO(answers), FakePlayer()
    n = label_gold(session, segments, CFG, io, pl, start, end, out)
    return n, io, pl


def test_labels_only_window_and_writes_gold(session, tmp_path):
    out = tmp_path / "gold.json"
    # line 1: Eli, in character, keep text; line 2: Dana as NPC "Grim"; line 3: can't tell
    n, io, pl = run(session, segs(), ["eli", "1", "", "dana", "2", "Grim", "", "?"], out)
    assert n == 3
    gold = load_gold(out)
    assert [(g.start, g.person, g.role, g.text) for g in gold] == [
        (10.0, "Eli", "pc:Orc", "I hit it"),
        (12.0, "Dana", "npc:Grim", "It falls"),
        (14.0, "?", "", "um")]
    assert len(pl.calls) == 3


def test_blind_never_shows_tool_guess(session, tmp_path):
    _, io, _ = run(session, segs(), ["eli", "1", "", "dana", "1", "", "?"], tmp_path / "g.json")
    shown = " ".join(io.said + io.prompts)
    assert "ooc" not in shown and "npc:Bob" not in shown and "[Fay]" not in shown


def test_never_changes_segments(session, tmp_path):
    segments = segs()
    before = [(s.person, s.role, s.text, list(s.flags), s.confirmed) for s in segments]
    run(session, segments, ["eli", "1", "new words", "dana", "3", "", "?"], tmp_path / "g.json")
    assert [(s.person, s.role, s.text, list(s.flags), s.confirmed) for s in segments] == before
    assert not session.labeled_json.exists() and not session.review.exists()


def test_player_role_menu_and_dm_roles(session, tmp_path):
    out = tmp_path / "g.json"
    run(session, segs(), ["fay", "2", "", "dana", "1", "", "?"], out)
    gold = load_gold(out)
    assert gold[0].role == "ooc" and gold[1].role == "narration"


def test_replay_works_at_every_question(session, tmp_path):
    out = tmp_path / "g.json"
    # player role and text, then DM role, NPC name and text: each replayed once
    n, io, pl = run(session, segs(), ["eli", "r", "1", "c", "",
                                      "dana", "r", "2", "r", "Grim", "r", "", "?"], out)
    assert n == 3 and len(pl.calls) == 3 + 5
    assert [(g.role, g.text) for g in load_gold(out)[:2]] == [
        ("pc:Orc", "I hit it"), ("npc:Grim", "It falls")]
    assert all("r) replay" in p for p in io.prompts)


def test_crosstalk_guest_and_nobody(session, tmp_path):
    out = tmp_path / "g.json"
    run(session, segs(), ["eli, fay", "", "g", "", "n"], out)
    assert [(g.person, g.role) for g in load_gold(out)] == [
        ("crosstalk", ""), ("guest", ""), ("nobody", "")]


def test_unsure_role_is_blank(session, tmp_path):
    out = tmp_path / "g.json"
    run(session, segs(), ["eli", "3", "", "q"], out)
    assert load_gold(out)[0].role == ""


def test_quit_keeps_progress_and_resume_skips_done(session, tmp_path):
    out = tmp_path / "g.json"
    n, _, _ = run(session, segs(), ["eli", "1", "", "q"], out)
    assert n == 1 and len(load_gold(out)) == 1
    n, io, _ = run(session, segs(), ["dana", "1", "", "?"], out)
    assert n == 2 and len(load_gold(out)) == 3
    assert "I hit it" not in " ".join(io.said)


def test_replay_and_bad_name(session, tmp_path):
    out = tmp_path / "g.json"
    n, io, pl = run(session, segs(), ["r", "zed", "eli", "1", "", "q"], out)
    assert len(pl.calls) == 3  # line 1, its replay, then line 2 before "q"
    assert any("Unknown name" in s for s in io.said)
    assert load_gold(out)[0].person == "Eli"


def test_unsure_gold_lines_are_not_scored():
    pred = [Segment(0, 0, 2, "a", None, person="Eli", role="pc:Orc"),
            Segment(1, 2, 4, "b", None, person="Dana", role="narration")]
    gold = [GoldLine(0, 2, "Eli", "pc:Orc", "a"), GoldLine(2, 4, "?", "", "b")]
    m = score(pred, gold)
    assert m.person_accuracy == 1.0 and m.wrong_rate == 0.0


def test_nobody_gold_counts_confident_label_as_wrong():
    pred = [Segment(0, 0, 2, "um", None, person="Eli"),
            Segment(1, 2, 4, "uh", None, person=None)]
    gold = [GoldLine(0, 2, "nobody", "", "um"), GoldLine(2, 4, "nobody", "", "uh")]
    m = score(pred, gold)
    assert m.wrong_rate == 0.5 and m.unclear_rate == 0.5
