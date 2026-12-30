import json
import threading
import urllib.error
import urllib.request
from pathlib import Path

import pytest

import tablescribe.reputation_page as R
from tablescribe.reputation import Deed, add_deed
from tablescribe.reputation_suggest import items, load, save, suggest
from tablescribe.reputation_vault import VaultError, change, read
from tablescribe.ui import App, make_server
from tablescribe.voices import VoiceLibrary
from tests.test_reputation_suggest import Claude, deed, table, talk  # noqa: F401
from tests.test_reputation_vault import vault  # noqa: F401


@pytest.fixture
def rep(table):  # noqa: F811
    suggest(table.data, table.cfg, Claude(deed(known=True)), "s04")
    return table.data, table.cfg


def key(rep):
    return items(rep[0])[0]["key"]


def test_accepting_writes_the_deed_with_what_the_host_changed(rep):
    R.accept(*rep, key(rep), -4, "Hid the crates from the captain.", True)
    text = read(rep[1])
    assert "- [[Bram Holloway|Bram]]: -4 Wary\n\t- [Session 4] -4 (0 to -4): Hid the crates from the captain. (0:00:30)\n" in text
    assert items(rep[0])[0]["state"] == "accepted"


def test_accepting_twice_writes_once(rep):
    k = key(rep)
    R.accept(*rep, k, -2, "refused the toll", True)
    with pytest.raises(ValueError, match="decided"):
        R.accept(*rep, k, -2, "refused the toll", True)
    state = load(rep[0])        # stopped between the note and the decision
    state["sessions"]["s04"]["items"][0]["state"] = "open"
    save(rep[0], state)
    R.accept(*rep, k, -2, "refused the toll", True)
    assert read(rep[1]).count("refused the toll") == 1 and items(rep[0])[0]["state"] == "accepted"


def test_a_failed_write_leaves_it_undecided(rep, monkeypatch):
    def no(*a):
        raise VaultError("no luck")
    monkeypatch.setattr(R, "change", no)
    with pytest.raises(VaultError):
        R.accept(*rep, key(rep), -2, "refused the toll", True)
    assert items(rep[0])[0]["state"] == "open" and load(rep[0])["last"] is None


def test_undo_restores_the_note_and_the_suggestion(rep):
    R.add_by_hand(*rep, "Harbor Guard", "Bram Holloway", 2, 1, "paid a fine", True)
    R.add_by_hand(*rep, "Harbor Guard", "Bram Holloway", 3, -4, "stole a uniform", False)
    before = read(rep[1])
    R.accept(*rep, key(rep), -2, "refused the toll", True)
    R.undo(*rep)
    assert read(rep[1]) == before and items(rep[0])[0]["state"] == "open"
    R.reject(rep[0], key(rep))
    R.undo(*rep)
    assert read(rep[1]) == before and items(rep[0])[0]["state"] == "open"
    secret = next(ln for ln in before.splitlines() if "stole" in ln)
    R.found_out(*rep, "Harbor Guard", "Bram Holloway", secret, 5, -4, "found the uniform")
    assert "[Session 5] -4 (+1 to -3): found the uniform (Session 3)" in read(rep[1])
    R.undo(*rep)
    assert read(rep[1]) == before
    with pytest.raises(ValueError, match="nothing to undo"):
        R.undo(*rep)


def test_undo_leaves_a_line_the_host_has_changed(rep):
    R.accept(*rep, key(rep), -2, "refused the toll", True)
    change(rep[0], R._note(rep[1]), lambda t: t.replace("refused", "politely refused"))
    with pytest.raises(ValueError, match="changed in the note"):
        R.undo(*rep)
    assert "politely refused" in read(rep[1]) and items(rep[0])[0]["state"] == "accepted"


@pytest.mark.parametrize("change_", [
    {"text": " "}, {"points": True}, {"points": 21}, {"points": "2"}, {"faction": "Members"}, {"faction": "A\n## B"},
    {"faction": ""}, {"character": "Nobody"}, {"session": -1}, {"session": "4"}, {"known": "yes"}])
def test_nonsense_is_refused_and_nothing_is_written(rep, change_):
    good = {"faction": "Harbor Guard", "character": "Bram Holloway", "session": 4, "points": 1, "text": "x", "known": True}
    with pytest.raises(ValueError):
        R.add_by_hand(*rep, **{**good, **change_})
    assert "Bram" not in read(rep[1])


def test_the_same_change_by_hand_is_not_added_twice(rep):
    R.add_by_hand(*rep, "Smugglers", "Bram Holloway", 1, 3, "grew up there", True)
    with pytest.raises(ValueError, match="already"):
        R.add_by_hand(*rep, "Smugglers", "Bram Holloway", 1, 3, "grew up there", True)


def test_what_the_page_shows(rep):
    R.add_by_hand(*rep, "Harbor Guard", "Bram Holloway", 2, 1, "paid a fine", True)
    R.add_by_hand(*rep, "Harbor Guard", "Bram Holloway", 9, -4, "stole a uniform", False)
    R.add_by_hand(*rep, "Harbor Guard", "Bram Holloway", 8, 2, "returned a purse", True)
    got = R.view(*rep, title=str.upper)
    cell = got["table"]["Harbor Guard"]["Bram Holloway"]
    assert (cell["total"], cell["standing"]) == (3, "Liked")
    assert [d["session"] for d in cell["deeds"]] == [9, 8, 2] and cell["deeds"][0]["known"] is False
    (o,) = got["open"]
    assert (o["prior"], o["later"], o["total_after"], o["title"]) == (1, [2], 1, "S04")
    assert got["characters"] == [{"name": "Bram Holloway", "short": "Bram"}, {"name": "Thistle", "short": "Thistle"}]
    assert got["guesses"] == {"Captain Oda": [("Harbor Guard", False)], "Finch": [("Baker's Guild", True)]}
    assert got["unlinked"] == ["Baker's Guild", "Harbor Guard"] and got["last_session"] == 4
    R.accept(*rep, o["key"], -2, "hid crates", True)
    deeds = R.view(*rep, title=str.upper)["table"]["Harbor Guard"]["Bram Holloway"]["deeds"]
    assert deeds[2]["from"] == {"session": "s04", "start": 30.0, "title": "S04"} and deeds[0]["from"] is None


def test_a_line_that_cannot_be_read_is_shown_and_the_rest_works(rep):
    R.add_by_hand(*rep, "Harbor Guard", "Bram Holloway", 2, 1, "paid a fine", True)
    change(rep[0], R._note(rep[1]), lambda t: t.replace("+1 (0 to +1)", "+one"))
    got = R.view(*rep, title=str)
    assert got["broken"][0]["faction"] == "Harbor Guard" and got["open"][0]["total_after"] is None
    with pytest.raises(ValueError, match="line"):
        R.accept(*rep, key(rep), -2, "x", True)
    R.add_by_hand(*rep, "Smugglers", "Thistle", 2, 1, "bought rope", True)


def test_members_are_saved_and_can_be_nobody(rep):
    R.set_factions(*rep, "Finch", [["Baker's Guild", True]])
    got = R.view(*rep, title=str)
    assert got["members"] == {"Finch": [("Baker's Guild", True)]} and "Finch" not in got["guesses"]
    with pytest.raises(ValueError):
        R.set_factions(*rep, "Finch", [["Baker's Guild", "yes"]])
    with pytest.raises(ValueError):
        R.set_factions(*rep, "Fi]]nch", [])


@pytest.fixture
def app(rep, tmp_path):
    file = tmp_path / "table.toml"
    file.write_text('dm = "Dana"\n[players]\nRobin = "Bram"\n', encoding="utf-8")
    return App(rep[0], file, rep[1], VoiceLibrary(rep[0] / "voices"))


@pytest.fixture
def web(app):
    server = make_server(app, 0)
    threading.Thread(target=server.serve_forever, args=(0.01,), daemon=True).start()
    root = f"http://127.0.0.1:{server.server_address[1]}"
    page = urllib.request.urlopen(root + "/").read().decode()
    secret = page.split('const KEY = "')[1].split('"')[0]

    def call(body=None, with_key=True):
        req = urllib.request.Request(root + "/api/reputation", None if body is None else json.dumps(body).encode(),
                                     {"X-Key": secret} if with_key else {})
        try:
            with urllib.request.urlopen(req) as r:
                return r.status, json.loads(r.read())
        except urllib.error.HTTPError as e:
            return e.code, json.loads(e.read())
    yield call
    server.shutdown()
    server.server_close()


def test_deciding_over_the_web(web):
    k = web()[1]["open"][0]["key"]
    assert web({"accept": k, "points": -2, "text": "hid crates", "known": True}, with_key=False)[0] == 403
    status, got = web({"accept": k, "points": -2, "text": "hid crates", "known": True})
    assert status == 200 and got["open"] == [] and got["table"]["Harbor Guard"]["Bram Holloway"]["total"] == -2
    assert "hid crates" in got["undo"]
    status, got = web({"undo": True})
    assert status == 200 and len(got["open"]) == 1 and got["undo"] is None
    status, got = web({"link": ["Harbor Guard", "Baker's Guild"]})
    assert status == 200 and got["unlinked"] == []


@pytest.mark.parametrize("body", [
    {}, {"accept": 3}, {"accept": "nope", "points": 1, "text": "x", "known": True}, {"reject": "nope"},
    {"add": "x"}, {"add": {}}, {"found": {"faction": "x"}}, {"undo": True}, {"member": "Finch"},
    {"member": 3, "factions": []}, {"member": "Finch", "factions": [["x"]]}])
def test_bad_bodies_are_refused_plainly(web, body):
    status, got = web(body)
    assert status == 400 and got["error"]


def test_nothing_changes_while_suggestions_are_being_made(app, web, monkeypatch):
    k = web()[1]["open"][0]["key"]
    monkeypatch.setattr(app.jobs, "current", lambda: {"sid": "~reputation", "kind": "reputation"})
    assert web({"reject": k})[0] == 409
    monkeypatch.setattr(app.jobs, "current", lambda: {"sid": "s04", "kind": "wrapup"})
    assert web({"reject": k})[0] == 409


def test_reading_starts_a_job(app, web, monkeypatch):
    started = []
    monkeypatch.setattr(app.jobs, "start", lambda *a: started.append(a))
    assert web({"suggest": True})[0] == 200 and started == [("~reputation", ["reputation"])]


def test_it_is_for_games_and_needs_a_place(app, web):
    app.cfg.reputation = None
    assert web()[1] == {"ready": False} and web({"undo": True})[0] == 400
    app.cfg.kind = "meeting"
    assert web()[0] == 400


def test_the_page_has_the_tab_and_the_setting(app, web):
    page = (Path(R.__file__).parent / "ui.html").read_text(encoding="utf-8")
    assert "function drawReputation(" in page and '["rep", "Reputation"]' in page
    assert app.settings()["reputation"] == app.cfg.reputation and app.state()["reputation"] == {"busy": False, "error": ""}


def test_a_short_link_in_the_note_is_the_character(rep):
    change(rep[0], Path(rep[1].reputation), lambda _: "## Harbor Guard\n- [[Bram]]: -3 Wary\n\t- [Session 1] -3: x\n")
    seen = R.view(*rep, str)
    assert seen["open"][0]["prior"] == -3 and seen["table"]["Harbor Guard"]["Bram Holloway"]["total"] == -3
    R.accept(*rep, key(rep), -2, "refused the toll", True)
    assert "- [[Bram]]: -5 Wary" in read(rep[1]) and read(rep[1]).count("[[Bram") == 1
    R.undo(*rep)
    assert "- [[Bram]]: -3 Wary" in read(rep[1])


def test_stopping_before_the_decision_is_saved_never_adds_it_twice(rep, monkeypatch):
    real, calls = R.save, []

    def stops(data, state):
        calls.append(1)
        if len(calls) == 2:
            raise KeyboardInterrupt
        real(data, state)
    monkeypatch.setattr(R, "save", stops)
    with pytest.raises(KeyboardInterrupt):
        R.accept(*rep, key(rep), -4, "my own words (2 to 1)", True)
    monkeypatch.setattr(R, "save", real)
    assert items(rep[0])[0]["state"] == "open"
    R.accept(*rep, key(rep), -2, "the first words", True)
    assert read(rep[1]).count("[Session 4]") == 1 and items(rep[0])[0]["state"] == "accepted"


def test_members_changed_in_the_note_meanwhile_are_not_overwritten(rep):
    R.set_factions(*rep, "Finch", [["Smugglers", False]], [])
    change(rep[0], Path(rep[1].reputation), lambda t: t.replace("]]: Smugglers", "]]: Smugglers #dm-only"))
    with pytest.raises(ValueError, match="changed in the note"):
        R.set_factions(*rep, "Finch", [["Smugglers", False]], [["Smugglers", False]])
    assert "Smugglers #dm-only" in read(rep[1])
    R.set_factions(*rep, "Finch", [], [["Smugglers", True]])


def test_every_interrupted_try_is_remembered(rep, monkeypatch):
    real = R._changed
    monkeypatch.setattr(R, "_changed", lambda *a: (_ for _ in ()).throw(VaultError("The note could not be saved.")))
    with pytest.raises(VaultError):
        R.accept(*rep, key(rep), -1, "first", True)

    def stops(*a):
        real(*a)
        raise KeyboardInterrupt
    monkeypatch.setattr(R, "_changed", stops)
    with pytest.raises(KeyboardInterrupt):
        R.accept(*rep, key(rep), -4, "second", True)
    monkeypatch.setattr(R, "_changed", real)
    R.accept(*rep, key(rep), -2, "third", True)
    assert read(rep[1]).count("[Session 4]") == 1 and "second" in read(rep[1])
