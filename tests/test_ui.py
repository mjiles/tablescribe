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
from tablescribe.ui import App, Problem, is_uncertain, make_server, title_for
from tablescribe.voices import VoiceLibrary

SR = 16000
CFG = TableConfig(dm="Dana", players={"Robin": "Thistle", "Sam": "Brindle"})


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
    return App(data, tmp_path / "table.toml", CFG, VoiceLibrary(data / "voices"))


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


# ---- reading ----

def test_titles():
    assert [title_for(s) for s in ("s04", "s12-p2", "s11-extra-a", "the-heist")] == [
        "Session 4", "Session 12, part 2", "Session 11 (extra a)", "the-heist"]


def test_transcript_lines_say_who_and_what_is_uncertain(app):
    a, b, c, d = app.transcript("s04")["lines"]
    assert (a["who"], a["role"], a["uncertain"]) == (["Dana"], "narration", False)
    assert (b["who"], b["note"], b["uncertain"]) == ([], "Not sure who", True)
    assert (c["role"], c["note"]) == ("Thistle", "More than one person?")
    assert d["note"] == "Sam or Robin?"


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
