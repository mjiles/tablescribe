import json

import pytest
from typer.testing import CliRunner

from tablescribe.cli import app
from tablescribe.evaluate import (GoldLine, Metrics, gold_from_review,
                                  load_gold, score)
from tablescribe.models import Segment, save_json


def seg(i, start, end, person, role="narration", text="x", flags=None):
    return Segment(i, start, end, text, "C0", person=person, role=role,
                   flags=flags or [])


GOLD = [GoldLine(0, 2, "Eli", "pc:Orc", "I hit it"),
        GoldLine(2, 4, "Dana", "narration", "It falls"),
        GoldLine(4, 6, "Fay", "ooc", "snack time")]


def perfect():
    return [seg(0, 0, 2, "Eli", "pc:Orc"), seg(1, 2, 4, "Dana", "narration"),
            seg(2, 4, 6, "Fay", "ooc")]


def test_perfect_prediction():
    m = score(perfect(), GOLD)
    assert (m.person_accuracy, m.role_accuracy, m.wrong_rate, m.unclear_rate) == (1.0, 1.0, 0.0, 0.0)
    assert m.name_fixes == 0


def test_role_compare_case_insensitive():
    p = perfect()
    p[0].role = "PC:orc"
    assert score(p, GOLD).role_accuracy == 1.0


def test_confident_wrong_person():
    p = perfect()
    p[1].person = "Eli"
    m = score(p, GOLD)
    assert m.wrong_rate == pytest.approx(1 / 3)
    assert m.person_accuracy == pytest.approx(2 / 3)
    assert m.unclear_rate == 0.0


def test_unknown_is_unclear_not_wrong():
    p = perfect()
    p[1].person = None
    p[1].flags = ["unknown-voice"]
    m = score(p, GOLD)
    assert m.unclear_rate == pytest.approx(1 / 3)
    assert m.wrong_rate == 0.0
    assert m.person_accuracy == pytest.approx(2 / 3)


# crosstalk-confirmed is a human answer, scored in test_crosstalk_confirmed_scored_as_human_answer
@pytest.mark.parametrize("flag", ["unknown-voice", "unclear: Eli or Fay", "crosstalk"])
def test_flags_make_unclear_even_if_person_set(flag):
    p = perfect()
    p[0].person = "Fay"  # would be wrong, but flagged
    p[0].flags = [flag]
    m = score(p, GOLD)
    assert m.wrong_rate == 0.0 and m.unclear_rate == pytest.approx(1 / 3)


def test_pred_overlapping_most_gold_wins_and_nonoverlap_unscored():
    p = [seg(0, 1.5, 4, "Dana"),           # overlaps gold1 most (2.0 vs 0.5)
         seg(1, 100, 101, "Zed")]          # overlaps nothing: unscored
    m = score(p, GOLD)
    assert m.person_accuracy == 1.0 and m.wrong_rate == 0.0


def test_empty_inputs():
    m = score([], GOLD)
    assert m == Metrics(0.0, 0.0, 0.0, 0.0, 0)


def test_role_accuracy_only_over_gold_roles():
    gold = [GoldLine(0, 2, "Eli", "", "a"), GoldLine(2, 4, "Dana", "narration", "b")]
    p = [seg(0, 0, 2, "Eli", "ooc"), seg(1, 2, 4, "Dana", "narration")]
    assert score(p, gold).role_accuracy == 1.0
    p[1].role = None
    assert score(p, gold).role_accuracy == 0.0


def test_name_fixes_whole_word_case_sensitive():
    gold = [GoldLine(0, 2, "Eli", "narration", "Zorp attacks and Zorp roars. Zorpy waits")]
    p = [seg(0, 0, 2, "Eli", text="Zorp attacks and zorp roars Zorp")]
    assert score(p, gold, glossary=["Zorp"]).name_fixes == 2  # gold has 2 whole-word, pred has 2
    assert score(p, gold).name_fixes == 0
    p2 = [seg(0, 0, 2, "Eli", text="Thorp attacks")]
    assert score(p2, gold, glossary=["Zorp"]).name_fixes == 0


def test_load_gold(tmp_path):
    f = tmp_path / "g.json"
    f.write_text(json.dumps([{"start": 0, "end": 1, "person": "Eli", "role": "ooc", "text": "hi"}]))
    assert load_gold(f) == [GoldLine(0, 1, "Eli", "ooc", "hi")]


def test_gold_from_review(tmp_path):
    f = tmp_path / "review.json"
    f.write_text(json.dumps([
        {"segment_id": 1, "start": 0, "end": 1, "names": ["Eli"], "text": "a"},
        {"segment_id": 2, "start": 1, "end": 2, "names": ["Eli", "Fay"], "text": "b"}]))
    g = gold_from_review(f)
    assert g == [GoldLine(0, 1, "Eli", "", "a"), GoldLine(1, 2, "crosstalk", "", "b")]


# ---- CLI -------------------------------------------------------------------

def _cli_env(tmp_path, labeled=True):
    data = tmp_path / "data"
    table = tmp_path / "table.toml"
    table.write_text('dm = "Dana"\nglossary = ["Zorp"]\n\n[players]\nEli = "Orc"\n', encoding="utf-8")
    sdir = data / "sessions" / "s01"
    save_json(sdir / ("labeled.json" if labeled else "matched.json"), perfect())
    gold = tmp_path / "gold.json"
    gold.write_text(json.dumps([g.__dict__ for g in GOLD]))
    return data, table, gold


def _run(tmp_path, labeled=True, sid="s01"):
    data, table, gold = _cli_env(tmp_path, labeled)
    return CliRunner().invoke(app, ["eval", sid, "--gold", str(gold),
                                    "--data", str(data), "--table", str(table)])


@pytest.mark.parametrize("labeled", [True, False])
def test_cli_eval_prints_metrics_only(tmp_path, labeled):
    r = _run(tmp_path, labeled)
    assert r.exit_code == 0, r.output
    assert "100%" in r.output
    for word in ["person", "role", "wrong", "unclear", "name"]:
        assert word in r.output.lower()
    assert "Eli" not in r.output and "Dana" not in r.output


def test_cli_eval_missing_session(tmp_path):
    r = _run(tmp_path, sid="nope")
    assert r.exit_code != 0
    assert "Traceback" not in r.output


# ---- minor: human-confirmed crosstalk and guest lines are answers, not "unclear" ----

def test_crosstalk_confirmed_scored_as_human_answer():
    gold = [GoldLine(0, 2, "crosstalk", "", "both"), GoldLine(2, 4, "Fay", "", "me too"),
            GoldLine(4, 6, "Dana", "", "no")]
    pred = [seg(0, 0, 2, "Eli", flags=["crosstalk-confirmed:Eli,Fay"]),
            seg(1, 2, 4, "Eli", flags=["crosstalk-confirmed:Eli,Fay"]),
            seg(2, 4, 6, "Eli", flags=["crosstalk-confirmed:Eli,Fay"])]
    m = score(pred, gold)
    assert m.unclear_rate == 0.0
    assert m.person_accuracy == pytest.approx(2 / 3)  # gold crosstalk, gold Fay (named)
    assert m.wrong_rate == pytest.approx(1 / 3)       # gold Dana was not named


def test_guest_confirmed_correct_only_against_guest_gold():
    gold = [GoldLine(0, 2, "guest", "", "hi"), GoldLine(2, 4, "Dana", "", "hi")]
    pred = [seg(0, 0, 2, None, flags=["guest-confirmed"]),
            seg(1, 2, 4, None, flags=["guest-confirmed"])]
    m = score(pred, gold)
    assert (m.person_accuracy, m.wrong_rate, m.unclear_rate) == (0.5, 0.5, 0.0)


def test_plain_crosstalk_still_unclear():
    m = score([seg(0, 0, 2, "Eli", flags=["crosstalk"])], [GoldLine(0, 2, "Eli", "", "x")])
    assert m.unclear_rate == 1.0


def test_unsure_role_does_not_make_person_unclear():
    pred = [seg(0, 0, 2, "Eli", None, flags=["unclear-role"])]
    m = score(pred, [GoldLine(0, 2, "Eli", "pc:Orc", "I hit it")])
    assert m.person_accuracy == 1.0 and m.unclear_rate == 0.0 and m.role_accuracy == 0.0
