import json

import pytest

from tablescribe.config import TableConfig
from tablescribe.continuity import check, conflicts, read_notes, settle, without_secrets
from tablescribe.models import Segment, save_json
from tablescribe.search import Library


@pytest.mark.parametrize("text, kept, gone", [
    ("# A\n- open\n- plot #dm-only\n  - nested\n- after", ["open", "after"], ["plot", "nested"]),
    ("# A\nfine\n## Secrets\nplot\n### More\nplot too\n## Later\nok", ["fine", "ok"], ["plot", "Secrets", "More"]),
    ("# A\nfine\n## Plans #dm-only\nplot\n# B\nok", ["fine", "ok"], ["plot", "Plans"]),
    ("# A\nfirst half\nplot #DM-Only\nsecond half\n\nok", ["ok"], ["first half", "plot", "second half"]),
    ("# A\n- **Secret:** plot\n- Hidden motive: plan\n- a secretive man", ["secretive man"], ["plot", "plan"]),
    ("# A\nfine %%plot%%\n<!-- plan -->\nok", ["fine", "ok"], ["plot", "plan"]),
    ("# A\r\n- plot #dm_only\r\n- ok", ["ok"], ["plot"]),
    ("# A\n* tag #dm-only\n\n    deep under it\n- ok", ["ok"], ["tag", "deep"])])
def test_marked_secrets_are_taken_out_with_all_that_belongs_to_them(text, kept, gone):
    out = without_secrets(text)
    assert all(k in out for k in kept) and not any(g in out for g in gone), out


@pytest.mark.parametrize("text", ["---\ntags: [npc, dm-only]\n---\n# A\nplot", "# A\n#npc #dm-only\nplot",
                                  "# Secret king\nplot"])
def test_a_note_marked_as_a_whole_is_not_sent(text):
    assert without_secrets(text) == ""


@pytest.fixture
def setup(tmp_path):
    notes = tmp_path / "notes"
    notes.mkdir()
    (notes / "Grimsby.md").write_text("# Grimsby\nGrimsby is a tall fisherman who lives by the old harbor.\n"
                                      "- He is the king's brother #dm-only\n", encoding="utf-8")
    (notes / "Velmora.md").write_text("# Velmora\nA far city of glass that nobody has talked about yet.", encoding="utf-8")
    save_json(tmp_path / "sessions" / "s04" / "labeled.json",
              [Segment(i, i * 5.0, i * 5.0 + 4, t, "A", person="Dana")
               for i, t in enumerate(["Hello.", "Grimsby is a baker.", "Good day."])])
    return tmp_path, TableConfig(kind="game", host="Dana", players={}, notes=[str(notes)])


class Claude:
    def __init__(self, quote="a tall fisherman"):
        self.seen, self.quote = [], quote

    def __call__(self, prompt):
        self.seen.append(prompt)
        ref = next(ln.split(" | ")[0] for ln in prompt.splitlines() if "is a baker" in ln)
        return json.dumps({"conflicts": [
            {"id": 1, "note": self.quote, "said": "He is a baker.", "why": "Two trades.", "refs": [ref], "sure": "clear"},
            {"id": 9, "note": "x", "said": "x", "why": "x", "refs": [ref]}]})


def test_only_open_text_about_what_was_said_is_sent(setup):
    data, cfg = setup
    c = Claude()
    found = conflicts(check(data, cfg, c, Library(data)))
    assert "brother" not in c.seen[0] and "Velmora" not in c.seen[0]
    assert [(f["name"], f["quote"], f["from"][0]["start"]) for f in found] == [("Grimsby", "a tall fisherman", 5.0)]


def test_words_that_are_not_in_the_note_are_dropped(setup):
    data, cfg = setup
    assert conflicts(check(data, cfg, Claude("a short baker"), Library(data))) == []


def test_unchanged_notes_are_not_sent_again_and_settled_ones_stay_away(setup):
    data, cfg = setup
    c = Claude()
    key = conflicts(check(data, cfg, c, Library(data)))[0]["key"]
    settle(data, key)
    assert conflicts(check(data, cfg, c, Library(data))) == [] and len(c.seen) == 1
    settle(data, key, undo=True)
    assert len(conflicts(check(data, cfg, c, Library(data)))) == 1
    with pytest.raises(ValueError):
        settle(data, "nope")


def test_the_notes_are_not_changed_and_a_missing_folder_is_said(setup):
    data, cfg = setup
    before = {p: p.read_bytes() for p in (data / "notes").iterdir()}
    check(data, cfg, Claude(), Library(data))
    assert {p: p.read_bytes() for p in (data / "notes").iterdir()} == before
    with pytest.raises(RuntimeError):
        read_notes([str(data / "gone")])
