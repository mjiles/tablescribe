import http.client
import io
import json
import re
import sys
import threading
import time

import numpy as np
import pytest
import soundfile as sf

from tablescribe import jobs as jobs_mod
from tablescribe.archive import Session
from tablescribe.config import TableConfig
from tablescribe.models import Segment, load_segments, save_json
from tablescribe.send import title_for
from tablescribe.ui import App, Problem, is_uncertain, make_server
from tablescribe.voices import VoiceLibrary

SR = 16000
CFG = TableConfig(kind="game", host="Dana", players={"Robin": "Thistle", "Sam": "Brindle"})


def seg(i, start, person="Dana", dur=2.0, **kw):
    return Segment(i, start, start + dur, f"words {i}", "A", person=person, source_text=f"words {i}", **kw)


def make_session(data, sid, segments, labeled=True):
    s = Session(data / "sessions" / sid)
    s.root.mkdir(parents=True)
    sf.write(s.audio, np.zeros(SR * 60, dtype="float32"), SR)
    save_json(s.words, [])
    save_json(s.diarization, [])
    save_json(s.segments, segments)
    np.savez(s.embeddings, **{str(x.id): np.eye(8, dtype="float32")[x.id % 8] for x in segments})
    save_json(s.matched, segments)
    if labeled:
        save_json(s.labeled_json, segments)
    return s


@pytest.fixture
def app(tmp_path):
    data = tmp_path / "data"
    make_session(data, "s04", [seg(0, 1.0, role="narration"), seg(1, 4.0, None, flags=["unknown-voice"]),
                               seg(2, 8.0, "Robin", role="pc:Thistle", flags=["crosstalk"]),
                               seg(3, 12.0, "Sam", dur=0.5, flags=["unclear:Sam|Robin"])])
    table = tmp_path / "table.toml"
    table.write_text('dm = "Dana"\n[players]\nRobin = "Thistle"\nSam = "Brindle"\n', encoding="utf-8")
    return App(data, table, CFG, VoiceLibrary(data / "voices"))


@pytest.fixture
def web(app):
    server = make_server(app, 0)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    port = server.server_address[1]

    def call(method, path, body=None, headers=None, raw=None):
        c = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
        data = raw if raw is not None else (json.dumps(body).encode() if body is not None else None)
        c.request(method, path, data, headers or {})
        r = c.getresponse()
        out = r.read()
        c.close()
        return r.status, out
    page = call("GET", "/")[1].decode()
    call.key = {"X-Key": re.search(r'KEY = "([^"]+)"', page).group(1)}
    call.port, call.page = port, page
    yield call
    server.shutdown()
    server.server_close()


# ---- sending to a vault ----

def test_send_saves_a_note_and_is_only_offered_with_a_vault(app, web, tmp_path):
    assert app.state()["vault"] is False
    status, out = web("POST", "/api/sessions/s04/send", {}, web.key)
    assert status == 400 and "No vault" in json.loads(out)["error"]
    (tmp_path / "vault").mkdir()
    app.cfg = TableConfig(kind="game", host="Dana", players=CFG.players, transcripts=str(tmp_path / "vault"))
    assert app.state()["vault"] is True
    status, out = web("POST", "/api/sessions/s04/send", {}, web.key)
    assert (status, json.loads(out)) == (200, {"note": "Session 4 Transcript", "changed": True, "parts": 1})
    assert app.send("s04", {})["changed"] is False
    app.answer("s04", {"line": 1, "names": ["Sam"]})  # a correction reaches the note
    assert app.send("s04", {})["changed"] is True
    assert "**Sam:** words 1 ✓" in (tmp_path / "vault" / "Session 4 Transcript.md").read_text(encoding="utf-8")


# ---- reading ----

def test_titles():
    assert [title_for(s) for s in ("s04", "s12-p2", "s11-extra-a", "the-heist")] == [
        "Session 4", "Session 12, part 2", "Session 11 (extra a)", "the-heist"]


def test_transcript_lines_say_who_and_what_is_uncertain(app):
    a, b, c, d = app.transcript("s04")["lines"]
    assert (a["who"], a["role"], a["uncertain"]) == (["Dana"], "narration", False)
    assert (b["who"], b["note"], b["uncertain"]) == ([], "Not sure who", True)
    assert (c["role"], c["note"]) == ("Thistle", "More than one person?")
    assert d["note"] == "Sam and Robin together?"


def test_unknown_role_alone_is_not_uncertain():
    assert not is_uncertain(seg(0, 1.0, flags=["unclear-role", "inferred-short"]))


def test_state_lists_newest_first_and_counts_uncertain(app):
    make_session(app.data, "s10", [seg(0, 1.0)])
    got = app.state()
    assert [s["id"] for s in got["sessions"]] == ["s10", "s04"]
    assert got["sessions"][1]["uncertain"] == 3 and got["people"] == ["Dana", "Robin", "Sam"]


# ---- correcting ----

def test_answer_saves_teaches_from_the_saved_voiceprint_and_undoes(app):
    before = app.transcript("s04")["lines"][1]
    line = app.answer("s04", {"line": 1, "names": ["Sam"], "text": "better  words"})
    assert line["who"] == ["Sam"] and line["checked"] and line["undo"] and line["text"] == "better words"
    sess = app.session("s04")
    assert load_segments(sess.labeled_json)[1].person == "Sam"
    assert "better words" in sess.labeled_md.read_text(encoding="utf-8")
    assert np.array_equal(np.load(app.lib._path("Sam"))[0], np.eye(8)[1])
    assert app.undo("s04", {"line": 1}) == before
    assert app.lib.count("Sam") == 0 and json.loads(sess.review.read_text()) == []
    with pytest.raises(Problem):
        app.undo("s04", {"line": 1})


def test_several_people_and_guest_teach_nothing(app):
    assert app.answer("s04", {"line": 2, "names": ["Robin", "Dana"]})["who"] == ["Robin", "Dana"]
    assert app.answer("s04", {"line": 1, "names": []})["who"] == ["Guest"]
    assert app.lib.people() == []


def test_short_lines_and_the_answer_key_never_teach(app):
    (app.session("s04").root / "gold.json").write_text(json.dumps(
        [{"start": 3.0, "end": 7.0, "person": "Sam", "role": "", "text": ""}]))
    app.answer("s04", {"line": 3, "names": ["Sam"]})  # half a second
    app.answer("s04", {"line": 1, "names": ["Sam"]})  # in the answer key
    assert app.lib.people() == []


def test_changing_an_answer_from_an_earlier_sitting_takes_the_voice_back(app):
    app.answer("s04", {"line": 1, "names": ["Sam"]})
    later = App(app.data, app.jobs.table, CFG, app.lib)  # the page was restarted
    later.answer("s04", {"line": 1, "names": ["Robin"]})
    assert (app.lib.count("Sam"), app.lib.count("Robin")) == (0, 1)
    entries = json.loads(app.session("s04").review.read_text())
    assert [e["names"] for e in entries] == [["Robin"]]
    assert later.undo("s04", {"line": 1})["who"] == ["Sam"]
    assert (app.lib.count("Sam"), app.lib.count("Robin")) == (1, 0)


def test_checked_line_can_become_a_guest_or_several_people(app):
    app.answer("s04", {"line": 0, "names": ["Dana"]})
    assert app.answer("s04", {"line": 0, "names": []})["who"] == ["Guest"]
    app.answer("s04", {"line": 0, "names": ["Dana"]})
    s = load_segments(app.session("s04").labeled_json)[0]
    app.answer("s04", {"line": 0, "names": ["Dana", "Sam"]})
    s = load_segments(app.session("s04").labeled_json)[0]
    assert not s.confirmed and s.flags == ["crosstalk-confirmed:Dana,Sam"]


def test_a_file_changed_by_another_command_is_read_again(app):
    app.transcript("s04")
    sess = app.session("s04")
    segs = load_segments(sess.labeled_json)
    segs[0].text = "changed elsewhere"
    time.sleep(0.02)
    save_json(sess.labeled_json, segs)
    app.answer("s04", {"line": 1, "names": ["Sam"]})
    assert load_segments(sess.labeled_json)[0].text == "changed elsewhere"


@pytest.mark.parametrize("body", [{"line": 1, "names": ["Zed"]}, {"line": 99, "names": []},
                                  {"line": 1, "names": "Sam"}, {"line": 1, "names": ["Sam", "Sam"]},
                                  {"line": 1, "names": ["Sam"], "text": 5}, {"names": ["Sam"]}])
def test_bad_answers_change_nothing(app, body):
    before = app.session("s04").labeled_json.read_bytes()
    with pytest.raises(Problem):
        app.answer("s04", body)
    assert app.session("s04").labeled_json.read_bytes() == before


# ---- naming ----

def test_naming_teaches_skips_undoes_and_rematches(app):
    make_session(app.data, "s05", [seg(i, 3.0 * i, None, flags=["unknown-voice"]) for i in range(4)],
                 labeled=False)
    assert app.state()["sessions"][0]["state"] == "naming"
    first = app.naming("s05")["clip"]
    v = app.name_clip("s05", {"person": "Sam"})
    assert v["people"]["Sam"] == 1 and v["clip"] != first
    v = app.undo_name("s05", {})
    assert v["people"]["Sam"] == 0 and v["clip"] == first
    app.name_clip("s05", {"person": "Robin"})
    for _ in range(3):
        v = app.name_clip("s05", {"person": None})
    assert v["clip"] is None
    assert app.undo_name("s05", {})["clip"] is not None
    app.end_naming("s05", {})
    assert [s.person for s in load_segments(app.session("s05").matched)].count("Robin") >= 1


# ---- processing ----

def wait(app, seconds=10):
    end = time.time() + seconds
    while app.jobs.current():
        assert time.time() < end
        time.sleep(0.05)


def test_failed_job_shows_its_last_message(app, monkeypatch):
    monkeypatch.setattr(app.jobs, "_command", lambda a: [
        sys.executable, "-c", "print('one'); print('no token'); raise SystemExit(2)"])
    app.finish("s04", {})
    wait(app)
    assert app.state()["sessions"][0]["error"] == "no token"


def test_a_wrapped_crash_message_is_shown_whole(app):
    app.jobs._log.write_text("| code |\nValueError: sizes differ,\nwith 256 and 16\n", encoding="utf-8")
    assert app.jobs._last_line() == "ValueError: sizes differ, with 256 and 16"


def test_one_job_at_a_time_survives_a_restart_and_can_be_stopped(app, monkeypatch):
    monkeypatch.setattr(app.jobs, "_command", lambda a: [
        sys.executable, "-c", "import time; time.sleep(60)"])
    assert app.finish("s04", {})["sessions"][0]["busy"]
    with pytest.raises(Problem):
        app.answer("s04", {"line": 1, "names": ["Sam"]})
    later = App(app.data, app.jobs.table, CFG, app.lib)
    assert later.state()["working"]
    with pytest.raises(Problem):
        later.finish("s04", {})
    assert not later.stop()["working"]


def test_a_reused_process_id_is_not_mistaken_for_the_job(app):
    import os
    app.jobs._file.write_text(json.dumps({"pid": os.getpid(), "created": 1.0, "sid": "s04", "kind": "run"}))
    assert app.jobs.current() is None


def test_real_command_line_is_used(app):
    cmd = app.jobs._command(["finish", "s04"])
    assert cmd[3:5] == ["finish", "s04"] and cmd[-4::2] == ["--data", "--table"]


def test_progress_reads_saved_chunks(tmp_path):
    s = Session(tmp_path / "x")
    assert jobs_mod.progress(s) == ("Preparing the audio", 0.0)
    s.root.mkdir()
    sf.write(s.audio, np.zeros(SR * 1500, dtype="int16"), SR)  # 25 min: 3 chunks
    s.chunks.mkdir()
    (s.chunks / "000.json").write_text("[]")
    what, share = jobs_mod.progress(s)
    assert what == "Writing down the words" and share == pytest.approx(0.35 / 3)


# ---- over http ----

def test_page_and_clip(web):
    assert "__KEY__" not in web.page
    status, wav = web("GET", "/api/sessions/s04/clip?start=4&end=6")
    assert status == 200 and sf.info(io.BytesIO(wav)).duration == pytest.approx(2.4, abs=0.01)
    status, wav = web("GET", "/api/sessions/s04/clip?start=4&end=6&around=1")
    assert sf.info(io.BytesIO(wav)).duration == pytest.approx(8.0, abs=0.01)
    assert web("GET", "/api/sessions/s04/clip?start=nan&end=6")[0] == 400


def test_changes_need_the_key(web, app):
    body = {"line": 1, "names": ["Sam"]}
    assert web("POST", "/api/sessions/s04/answer", body)[0] == 403
    assert web("POST", "/api/sessions/s04/answer", body, {"X-Key": "wrong"})[0] == 403
    assert app.transcript("s04")["lines"][1]["who"] == []
    status, out = web("POST", "/api/sessions/s04/answer", body, web.key)
    assert status == 200 and json.loads(out)["who"] == ["Sam"]


def test_other_websites_are_refused(web):
    assert web("GET", "/", headers={"Host": "evil.example"})[0] == 403
    assert web("GET", "/api/sessions/s04/transcript", headers={"Sec-Fetch-Site": "cross-site"})[0] == 403


@pytest.mark.parametrize("path", ["/api/sessions/..%2F..%2Fvoices/transcript", "/api/sessions/nope/transcript",
                                  "/ui.html", "/../table.toml"])
def test_nothing_else_is_served(web, path):
    assert web("GET", path)[0] in (400, 404)


def test_adding_a_recording(web, app, monkeypatch):
    seen = []
    monkeypatch.setattr(app.jobs, "start", lambda sid, args: seen.append((sid, args)))
    status, out = web("POST", "/api/recordings?name=Session%2018&file=New%20Recording.m4a", raw=b"abc", headers=web.key)
    assert status == 200 and json.loads(out)["id"] == "s18"
    copy = app.data / "uploads" / "s18.m4a"
    assert copy.read_bytes() == b"abc" and seen == [("s18", ["run", str(copy), "--session", "s18"])]
    assert web("POST", "/api/recordings?name=Session%2018&file=x.m4a", raw=b"abc", headers=web.key)[0] == 409
    assert web("POST", "/api/recordings?name=Notes&file=notes.txt", raw=b"abc", headers=web.key)[0] == 400
    sf.write(app.session("s18").audio, np.zeros(SR, dtype="float32"), SR)
    app.state()
    assert not copy.exists()  # converted, so the copy is gone


def test_a_second_server_cannot_share_the_port(web, app):
    with pytest.raises(OSError):
        make_server(app, web.port)


# ---- roles by hand ----

def test_a_role_can_be_set_and_undone(app):
    before = app.transcript("s04")["lines"][0]
    line = app.role("s04", {"line": 0, "role": "npc: Grimsby "})
    assert (line["role"], line["checked"], line["undo"]) == ("as Grimsby", False, True)
    sess = app.session("s04")
    assert load_segments(sess.labeled_json)[0].role == "npc:Grimsby"
    assert app.transcript("s04")["names"][0] == "Grimsby"
    assert app.undo("s04", {"line": 0}) == before


@pytest.mark.parametrize("line,role", [(0, "pc:Thistle"), (0, "unclear"), (0, "npc:"), (0, 5),
                                       (1, "ooc"), (2, "narration"), (2, "pc:Brindle")])
def test_a_role_must_fit_the_speaker(app, line, role):
    with pytest.raises(Problem):
        app.role("s04", {"line": line, "role": role})


def test_a_role_set_by_hand_survives_confirming_the_speaker_but_not_changing_it(app):
    app.role("s04", {"line": 0, "role": "npc:Grimsby"})
    assert app.answer("s04", {"line": 0, "names": ["Dana"]})["role"] == "as Grimsby"
    assert app.answer("s04", {"line": 0, "names": ["Robin"]})["role"] == ""


def test_a_role_set_by_hand_survives_finish(app):
    from tablescribe.pipeline import finish_session
    app.role("s04", {"line": 0, "role": "npc:Grimsby"})
    finish_session(app.session("s04"), CFG, app.lib, lambda prompt: "[]")
    assert load_segments(app.session("s04").labeled_json)[0].role == "npc:Grimsby"


# ---- summary and what to check ----

def reply(**kw):
    return json.dumps({"recap": "They found the door.", "events": [{"line": 0, "text": "A door."}],
                       "check": [{"line": 1, "why": "Someone made a promise."}], **kw})


def summarized(app, text):
    from tablescribe.summary import summarize
    s = app.session("s04")
    return summarize(s, load_segments(s.labeled_json), CFG, lambda prompt: text)


def test_summary_points_at_lines_and_ignores_made_up_ones(app):
    summarized(app, "Here:\n" + reply(
        events=[{"line": 99, "text": "x"}, {"line": 0, "text": "A door."}, "junk"],
        check=[{"line": 0, "why": "not in doubt"}, {"line": 1, "why": "A promise."}, {"line": True, "why": "x"}]))
    got = app.summary("s04")
    assert got["summary"]["recap"] == "They found the door."
    assert [e["line"] for e in got["summary"]["events"]] == [0]
    assert [(e["line"], e["why"]) for e in got["story"]] == [(1, "A promise.")]


def test_summary_counts_lines_checked_since_and_marks_them_done(app):
    summarized(app, reply())
    app.answer("s04", {"line": 1, "names": ["Sam"]})
    got = app.summary("s04")
    assert got["summary"]["corrected"] == 1 and got["story"][0]["done"]


def test_unusable_summary_is_an_error_and_keeps_the_old_one(app):
    summarized(app, reply())
    with pytest.raises(RuntimeError):
        summarized(app, "Sorry, no.")
    assert app.summary("s04")["summary"]["recap"] == "They found the door."


def test_summary_prompt_marks_table_talk_and_doubt():
    from tablescribe.summary import build_prompt
    p = build_prompt([seg(0, 1.0, role="ooc"), seg(1, 4.0, None),
                      seg(2, 8.0, "Sam", flags=["unclear:Sam|Robin"])], CFG)
    assert "Dana — out of character | words 0" in p and "{?voice unknown}" in p and "{?Sam and maybe Robin}" in p


def test_teaching_lines_want_one_clear_little_known_voice(app):
    from tablescribe.summary import teaching_lines
    e = np.eye(8)
    for _ in range(9):
        app.lib.add("Dana", e[0])
    app.lib.add("Robin", e[1])
    app.lib.add("Sam", e[2])
    segs = [seg(i, i * 4.0, None) for i in range(4)]
    for s in segs:
        s.text = "enough words to hear"
    blend = e[1] + e[2]  # two voices alike: most likely both, so not worth asking
    embs = {0: e[0], 1: e[1] + 0.1 * e[5], 2: blend, 3: e[2] + 0.1 * e[6]}
    got = teaching_lines(segs, embs, app.lib, app.members, set())
    assert {s.id for s, _ in got} == {0, 1, 3} and got[-1][1] == "Dana"
    assert {s.id for s, _ in teaching_lines(segs, embs, app.lib, app.members, {1})} == {0, 3}


def test_close_scores_are_offered_as_two_people(app):
    line = app.transcript("s04")["lines"][3]
    assert line["pair"] == ["Sam", "Robin"]
    line = app.answer("s04", {"line": 3, "names": line["pair"]})
    assert line["who"] == ["Sam", "Robin"] and line["pair"] == []


def test_recheck_uses_new_voices_and_keeps_answers_and_roles(app):
    app.answer("s04", {"line": 2, "names": ["Sam"]})
    app.lib.add("Dana", np.eye(8)[0])
    app.lib.add("Robin", np.eye(8)[1])
    got = app.recheck("s04", {})
    assert 1 in got["changed"] and (got["alone"], got["together"]) == (1, 0)
    a, b, c, _ = load_segments(app.session("s04").labeled_json)
    assert (a.person, a.role) == ("Dana", "narration")
    assert (b.person, b.role) == ("Robin", None)
    assert c.person == "Sam" and c.confirmed
    s = app.state()["sessions"][0]
    assert not s["outdated"] and s["missingRoles"] >= 1


# ---- character voices ----

def npc(i, start, name, dur=4.0, **kw):
    s = seg(i, start, role=f"npc:{name}", dur=dur, **kw)
    s.text = "one two three four five"
    return s


def test_characters_offer_clean_clips_from_different_sessions(app):
    make_session(app.data, "s05", [npc(0, 1, "Grimsby"), npc(1, 6, "Grimsby"),
                                   npc(2, 12, "Grimsby", flags=["crosstalk"]), npc(3, 18, "Grimsby", dur=1.0)])
    make_session(app.data, "s06", [npc(0, 1, "grimsby"), npc(1, 8, "Olla Fen"), npc(2, 14, "Olla")])
    got = {c["name"]: c for c in app.characters()["characters"]}
    assert (got["Grimsby"]["lines"], got["Grimsby"]["sessions"]) == (5, 2)
    assert [k["session"] for k in got["Grimsby"]["clips"]][:2] == ["s05", "s06"]
    assert len(got["Grimsby"]["clips"]) == 3 and got["Olla"]["maybe"] == "Olla Fen"


def test_pin_join_and_separate_characters(app):
    make_session(app.data, "s06", [npc(0, 1, "Olla Fen"), npc(1, 8, "Olla"), npc(2, 14, "Olla Fen")])
    app.note_character({"pin": ["s06", 14]})
    got = app.note_character({"name": "Olla", "same": "Olla Fen"})["characters"]
    assert [c["name"] for c in got] == ["Olla Fen"] and got[0]["joined"] == ["Olla"]
    assert got[0]["clips"][0]["pinned"] and got[0]["clips"][0]["start"] == 14
    assert len(app.note_character({"name": "Olla", "same": None})["characters"]) == 2
    with pytest.raises(Problem):
        app.note_character({"name": "Olla", "same": "olla"})


# ---- confidence and talk time ----

def test_sure_is_a_chance_and_disappears_once_checked(app):
    app.lib.add("Dana", np.eye(8)[0])
    app.lib.add("Robin", np.eye(8)[2])
    a, b, c, _ = app.transcript("s04")["lines"]
    assert a["sure"] == 79 and b["sure"] is None and c["sure"] == 26  # flagged as overlap
    assert app.answer("s04", {"line": 0, "names": ["Dana"]})["sure"] is None


def test_talk_shares_add_up_and_split_shared_lines(app):
    app.answer("s04", {"line": 2, "names": ["Robin", "Dana"]})
    talk = {t["who"]: t["share"] for t in app.summary("s04")["talk"]}
    assert talk == {"Dana": 46.2, "Robin": 15.4, "Sam": 7.7, "Unknown voice": 30.8}


# ---- accuracy check ----

def long_session(app, sid="s08", n=300):
    people = ["Dana", "Robin", "Sam"]
    segs = [seg(i, i * 3.0, "Dana" if i < 150 else people[i % 3]) for i in range(n)]
    return make_session(app.data, sid, segs)


def test_accuracy_check_is_blind_resumable_and_scores_the_tool(app):
    long_session(app)
    assert not app.key("s08")["started"]
    k = app.key_start("s08", {})
    assert set(k["line"]) == {"id", "start", "end", "text"} and k["result"] is None
    assert k["line"]["start"] >= 200  # where people take turns, not the monologue
    first, total = k["line"]["id"], k["total"]
    k = app.key_answer("s08", {"line": first, "person": "Robin", "role": "pc:Thistle"})
    assert k["done"] == 1 and k["line"]["id"] == first + 1
    assert app.key_undo("s08", {})["line"]["id"] == first
    k, people = app.key("s08"), ["Dana", "Robin", "Sam"]
    while k["line"]:
        i = k["line"]["id"]
        k = app.key_answer("s08", {"line": i, "person": people[i % 3] if i >= 150 else "Dana"})
    assert (k["done"], k["result"]["right"], k["result"]["wrong"]) == (total, 100, 0)


def test_the_check_stretch_never_teaches_and_avoids_known_lines(app):
    from tablescribe.gold import pick_stretch
    long_session(app)
    app.transcript("s08")
    line = app.key_start("s08", {})["line"]["id"]
    app.answer("s08", {"line": line, "names": ["Sam"]})
    assert app.lib.count("Sam") == 0
    segs = [seg(i, i * 3.0) for i in range(300)]
    assert pick_stretch(segs, set(range(300))) is None


@pytest.mark.parametrize("body", [{"person": "Nobody Known"}, {"person": "Robin", "role": "narration"},
                                  {"person": "?", "role": "ooc"}, {"person": "Dana", "text": 4}])
def test_bad_answers_to_the_check_are_refused(app, body):
    long_session(app)
    line = app.key_start("s08", {})["line"]["id"]
    with pytest.raises(Problem):
        app.key_answer("s08", {"line": line, **body})


def test_a_shared_line_asks_who_and_offers_no_single_name(app):
    s = app.session("s04")
    segs = load_segments(s.labeled_json)
    segs[0].flags = ["several"]
    save_json(s.labeled_json, segs)
    got = app.transcript("s04")["lines"][0]
    assert got["note"] == "Several people" and got["uncertain"] and got["pair"] == []
    assert app.answer("s04", {"line": 0, "names": ["Dana", "Robin"]})["note"] == ""


def test_a_line_with_no_length_can_be_heard(app):
    wav = app.clip("s04", 5.0, 5.0, False)
    assert sf.info(io.BytesIO(wav)).duration >= 0.8


def test_talk_does_not_credit_a_shared_line_to_one_person(tmp_path):
    data = tmp_path / "data"
    make_session(data, "s05", [seg(0, 1.0, flags=["several"]), seg(1, 4.0, "Sam")])
    app = App(data, tmp_path / "t.toml", CFG, VoiceLibrary(data / "voices"))
    assert [(t["who"], t["seconds"]) for t in app.summary("s05")["talk"]] == [
        ("Sam", 2), ("Several at once", 2)]


def test_the_dm_page_shows_the_report_and_starts_the_brief(app, monkeypatch):
    got = app.table()
    assert got["brief"] is None and got["any"] and got["spotlight"]["sessions"][0]["name"] == "Session 4"
    started = []
    monkeypatch.setattr(app.jobs, "start", lambda sid, args: started.append((sid, args)))
    assert app.write_brief()["brief"] == {"busy": False, "error": "", "share": 0}
    assert started == [("~brief", ["brief"])]


def test_backups_are_made_while_the_page_is_open(app):
    from tablescribe.backup import default_folder
    from tablescribe.ui import keep_backups
    stop = threading.Event()
    stop.set()
    keep_backups(app.data, app.data / "none.toml", stop)
    assert len(list(default_folder(app.data).glob("*.zip"))) == 1


def test_search_finds_lines_in_every_session(app, web):
    make_session(app.data, "s05", [seg(0, 1.0, "Sam", role="pc:Brindle"), seg(1, 5.0, None, flags=["unknown-voice"])])
    status, out = web("GET", "/api/search?q=words&who=&order=oldest")
    got = json.loads(out)
    assert status == 200 and [m["title"] for m in got["moments"]] == ["Session 4", "Session 5"]
    line = got["moments"][1]["lines"][0]
    assert line["who"] == ["Sam"] and line["role"] == "Brindle" and line["marks"] == [[0, 5]]
    assert got["moments"][1]["lines"][1]["note"] == "Not sure who"
    assert json.loads(web("GET", "/api/search?q=words&who=Sam")[1])["total"] == 2
    assert json.loads(web("GET", "/api/search")[1])["total"] == 0


# ---- people, settings, the index ----

def test_settings_change_the_words_and_can_be_reset(app, web):
    status, out = web("POST", "/api/settings", {"set": {"kind": "meeting"}}, web.key)
    assert status == 200 and json.loads(out)["kind"] == "meeting"
    s = app.state()
    assert s["sessions"][0]["title"] == "Meeting 4" and s["dm"] is None and s["characters"] == {}
    assert app.characters()["characters"] == []
    assert web("POST", "/api/settings", {"set": {"kind": "party"}}, web.key)[0] == 400
    assert web("POST", "/api/settings", {"set": {"kind": "game"}})[0] == 403


def test_someone_taken_out_is_no_longer_matched(app):
    for p in ("Robin", "Sam"):
        app.lib.add(p, np.eye(8)[0])
    app.change_settings({"set": {"host": "Dana", "players": {"Robin": "Thistle"}}})
    assert app.state()["people"] == ["Dana", "Robin"] and app.lib.people() == ["Robin"] and app.lib.count("Sam") == 1


def test_the_group_waits_for_a_running_recording(app, monkeypatch):
    monkeypatch.setattr(app.jobs, "current", lambda: {"sid": "s09", "kind": "run"})
    with pytest.raises(Problem, match="when it is done"):
        app.change_settings({"set": {"kind": "meeting"}})
    app.change_settings({"set": {"volume": {"Robin": 2}}})


def test_a_person_has_a_page_and_a_write_up_can_be_started(app, web, monkeypatch):
    assert json.loads(web("GET", "/api/person?who=Robin")[1])["character"] == "Thistle"
    assert web("GET", "/api/person?who=Nobody")[0] == 404
    started = []
    monkeypatch.setattr(app.jobs, "start", lambda *a: started.append(a))
    assert web("POST", "/api/person", {"who": "Robin", "all": True}, web.key)[0] == 200
    assert started == [("~person:Robin", ["person", "--all"], "Robin")]


def test_names_are_compared_with_the_index(app, tmp_path):
    note = tmp_path / "index.md"
    note.write_text("- [[Grimsby Holt]]\n", encoding="utf-8")
    app.role("s04", {"line": 0, "role": "npc:Grimsby"})
    assert app.characters()["index"] is None
    app.change_settings({"set": {"npc_index": str(note)}})
    assert app.characters()["index"]["short"] == [{"name": "Grimsby", "of": ["Grimsby Holt"]}]
    got = app.note_character({"name": "Grimsby", "same": "Grimsby Holt"})
    assert got["index"]["short"] == [] and got["characters"][0]["name"] == "Grimsby Holt"
    note.unlink()
    app.cfg.npc_index = str(note)
    assert "could not be read" in app.characters()["index"]["error"]


def test_a_clip_is_played_at_the_persons_volume(app):
    path = app.session("s04").audio
    sf.write(path, np.full(SR * 60, 0.05, dtype="float32"), SR)
    was = path.read_bytes()

    def level():
        return float(np.abs(sf.read(io.BytesIO(app.clip("s04", 8.0, 10.0, False)))[0]).max())
    app.change_settings({"set": {"even": False}})
    assert abs(level() - 0.05) < 0.001
    app.change_settings({"set": {"volume": {"Robin": 6}}})
    assert abs(level() - 0.1) < 0.002 and path.read_bytes() == was


def talk(web, method, path, body=None):
    status, out = web(method, path, body, web.key if method == "POST" else None)
    return status, json.loads(out)


def test_a_review_asks_uses_the_answers_and_updates_everything(app, web, monkeypatch):
    monkeypatch.setattr(app.jobs, "_command", lambda args: [sys.executable, "-c", "pass"])
    sid = app.state()["sessions"][0]["id"]
    assert talk(web, "POST", f"/api/sessions/{sid}/review-finish", {})[0] == 400  # not started
    segs = app.transcript(sid)["lines"]
    monkeypatch.setattr(app, "summary", lambda s: {"story": [
        {"line": x["id"], "start": x["start"], "words": x["text"], "who": x["who"], "done": False, "why": "?"} for x in segs[:2]], "teach": []})
    status, got = talk(web, "POST", f"/api/sessions/{sid}/review-start", {})
    assert status == 200 and [i["line"] for i in got["items"]] == [x["id"] for x in segs[:2]]
    app.answer(sid, {"line": segs[0]["id"], "names": ["Dana"], "text": ""})
    assert [i["done"] for i in app.review(sid)["items"]] == [True, False]
    monkeypatch.setattr(app, "recheck", lambda s, b: {"changed": [1]})
    status, got = talk(web, "POST", f"/api/sessions/{sid}/review-finish", {})
    assert status == 200 and got["changed"] == 1 and app.review(sid)["finished"]
    wait(app)


def test_ask_recap_and_continuity_over_the_web(app, web):
    app.runner = lambda: lambda prompt: '{"words": [], "found": false, "answer": "Not said."}'
    word = next(w for x in app.transcript(app.state()["sessions"][0]["id"])["lines"] for w in x["text"].split() if len(w) > 4)
    status, got = talk(web, "POST", "/api/ask", {"question": f"What about {word}?"})
    assert status == 200 and got["answer"] == "Not said." and talk(web, "GET", "/api/asked")[1]["asked"][0]["question"].endswith(f"{word}?")
    for path, body in (("ask", {"question": ""}), ("ask", {"question": 5}), ("recap", {"text": "Hi."}),
                       ("continuity", {"check": True}), ("continuity", {"key": "x"})):
        assert talk(web, "POST", "/api/" + path, body)[0] == 400, path
    assert talk(web, "GET", "/api/recap")[1] == {"recap": None}
    assert talk(web, "GET", "/api/continuity")[1]["found"] == []


def test_only_real_folders_of_notes_are_kept(app, tmp_path):
    (tmp_path / "notes").mkdir()
    assert app.change_settings({"set": {"notes": [str(tmp_path / "notes"), " "]}})["notes"] == [str(tmp_path / "notes")]
    with pytest.raises(Problem):
        app.change_settings({"set": {"notes": [str(tmp_path / "gone")]}})


def test_the_page_can_tell_which_run_it_belongs_to(app, web):
    with app.lock:      # busy is not the same as stopped
        status, out = web("GET", "/api/alive")
    run = json.loads(out)["run"]
    assert status == 200 and f'const RUN = "{run}"' in web.page
    assert run and run != web.key["X-Key"]
