import json

import pytest

from tablescribe.models import Segment, save_json
from tablescribe.reputation import Deed, add_deed, add_faction, set_member
from tablescribe.reputation_suggest import items, load, suggest, suggest_all
from tablescribe.reputation_vault import change
from tests.test_reputation_vault import note, vault  # noqa: F401


def deed(line=1, who="Bram", faction="Harbor Guard", points=-2, known=False, text="Hid the crates. They were looking."):
    return {"line": line, "who": who, "faction": faction, "points": points, "known": known, "text": text}


class Claude:
    def __init__(self, *deeds):
        self.deeds, self.seen = list(deeds), []

    def __call__(self, prompt):
        self.seen.append(prompt)
        return json.dumps({"deeds": self.deeds})


def talk(data, sid="s04", words="Bram hides the crates."):
    save_json(data / "sessions" / sid / "labeled.json",
              [Segment(i, i * 30.0, i * 30.0 + 4, t, "A", person="Dana") for i, t in enumerate(["Hello.", words, "Good day."])])


@pytest.fixture
def table(vault):  # noqa: F811
    talk(vault.data)
    return vault


def test_what_points_nowhere_is_dropped(table):
    c = Claude(deed(), deed(line=99), deed(who="Nobody"), deed(faction="Nowhere"), deed(points=3),
               deed(points=True), deed(text=" "), deed(), "x")
    assert suggest(table.data, table.cfg, c, "s04") == 1
    (d,) = items(table.data)
    assert (d["character"], d["faction"], d["points"], d["known"]) == ("Bram Holloway", "Harbor Guard", -2, False)
    assert (d["session"], d["start"], d["at"], d["state"]) == ("s04", 30.0, "0:00:30", "open")


@pytest.mark.parametrize("value, known", [(True, True), ("yes", False), (1, False), (None, False)])
def test_only_a_plain_true_is_known(table, value, known):
    suggest(table.data, table.cfg, Claude(deed(known=value)), "s04")
    assert items(table.data)[0]["known"] is known


def test_no_secret_is_sent(table):
    note(table.world / "Factions" / "Night Court.md", "---\ntype: faction\ntags: [dm-only]\n---\n# Night Court\nPlot.\n")

    def fill(text):
        text = set_member(set_member(text, "Captain Oda", [("Harbor Guard", False)]), "Finch", [("Baker's Guild", True)])
        text = add_faction(add_faction(text, "Smugglers"), "Night Court")
        return add_deed(text, "Harbor Guard", "Bram Holloway", Deed(3, -4, "wore a stolen uniform", known=False))[0]
    change(table.data, table.note, fill)
    c = Claude()
    suggest(table.data, table.cfg, c, "s04")
    sent = c.seen[0]
    assert all(x in sent for x in ("Captain Oda", "Smugglers", "keeps the docks", "hides the crates"))
    assert not any(x in sent for x in ("Finch", "stolen uniform", "bribed", "Night Court"))


def test_a_guess_about_a_member_is_not_sent(table):
    c = Claude()
    suggest(table.data, table.cfg, c, "s04")
    assert "Captain Oda" not in c.seen[0]


def test_an_unchanged_transcript_is_not_read_twice(table):
    c = Claude(deed())
    assert suggest(table.data, table.cfg, c, "s04") == 1 and suggest(table.data, table.cfg, c, "s04") == 0
    assert len(c.seen) == 1 and len(items(table.data)) == 1


def test_decided_ones_do_not_come_back_and_open_ones_are_replaced(table):
    suggest(table.data, table.cfg, Claude(deed(), deed(faction="Baker's Guild")), "s04")
    state = load(table.data)
    state["sessions"]["s04"]["items"][0]["state"] = "rejected"
    (table.data / "reputation.json").write_text(json.dumps(state), encoding="utf-8")
    talk(table.data, words="Bram quickly hides the crates.")
    assert suggest(table.data, table.cfg, Claude(deed(points=-4), deed(line=2)), "s04") == 1
    assert [(d["state"], d["start"]) for d in items(table.data)] == [("rejected", 30.0), ("open", 60.0)]


def test_every_recording_is_read_and_one_failure_is_said(table):
    talk(table.data, "s05", "Bram breaks a lamp.")

    def claude(prompt):
        if "lamp" in prompt:
            raise RuntimeError("no luck")
        return json.dumps({"deeds": [deed()]})
    with pytest.raises(RuntimeError, match="1 of 2"):
        suggest_all(table.data, table.cfg, claude)
    assert len(items(table.data)) == 1
    c = Claude(deed())
    assert suggest_all(table.data, table.cfg, c) == 1 and len(c.seen) == 1
    assert [d["session"] for d in items(table.data)] == ["s04", "s05"]


def test_without_factions_it_says_what_to_do(table):
    table.cfg.notes = []
    with pytest.raises(RuntimeError, match="No faction notes"):
        suggest(table.data, table.cfg, Claude(), "s04")


def test_secret_factions_are_never_sent(table):
    note(table.world / "Factions" / "Night Court.md", "---\ntype: faction\nhidden: true\nsummary: Owlish\n---\n# Night Court\nOwls.\n")
    note(table.note, "## Pale Cult #dm-only\n\n## Members\n- [[Finch]]: Pale Cult\n- [[Wren]]: Night Court\n")
    c = Claude()
    suggest(table.data, table.cfg, c, "s04")
    assert not any(w in c.seen[0] for w in ("Pale Cult", "Finch", "Night Court", "Owl", "Wren")) and "Harbor Guard" in c.seen[0]
