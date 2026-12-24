import json
import os
import tomllib

import numpy as np
import pytest
import soundfile as sf
from typer.testing import CliRunner

from tablescribe import cli
from tablescribe.archive import Session
from tablescribe.cli import app, session_id_for
from tablescribe.models import Segment, Turn, load_segments, save_json
from tablescribe.voices import VoiceLibrary
from tests.fakes import FakeDiarizer, FakeEmbedder, FakeIO, FakePlayer, FakeTranscriber

N = 6
TABLE = 'dm = "Dana"\nglossary = ["Zorp"]\n\n[players]\nEli = "Orc"\nFay = "Elf"\n'
runner = CliRunner()


def _unit(i):
    v = np.zeros(4)
    v[i] = 1.0
    return v


class BadReply:
    """A Claude that answers nonsense; the role pass must cope."""
    def __call__(self, prompt):
        return "not json"


def _wav(path, seconds=2 * N):
    sf.write(path, np.zeros(16000 * seconds, dtype="float32"), 16000, format="WAV")


@pytest.fixture
def env(tmp_path, monkeypatch):
    data = tmp_path / "data"
    table = tmp_path / "table.toml"
    table.write_text(TABLE, encoding="utf-8")
    state = {"owners": [0, 1, 2] * 2, "enroll": True, "claude": True, "fail": set(),
             "io": FakeIO([]), "player": FakePlayer()}

    class FailingDiarizer(FakeDiarizer):
        def diarize_span(self, wav, start, end):
            if any(k in str(wav) for k in state["fail"]):
                raise RuntimeError("model fell over")
            return super().diarize_span(wav, start, end)

    def build(cfg, names=None):
        t = FakeTranscriber([(2.0 * i, 2.0 * i + 1.8, f"w{i}") for i in range(N)])
        d = FailingDiarizer([Turn(2.0 * i, 2.0 * i + 1.8, f"C{i}") for i in range(N)])
        e = FakeEmbedder(lambda s, _e: _unit(state["owners"][int(s // 2)]))
        return (t, d, e, BadReply() if state["claude"] else None, state["player"],
                lambda samples, sr: _unit(1), state["io"])

    monkeypatch.setattr(cli, "build_deps", build)
    if state["enroll"]:
        lib = VoiceLibrary(data / "voices")
        for k, p in enumerate(["Dana", "Eli", "Fay"]):
            for _ in range(5):
                lib.add(p, _unit(k))
    state.update(data=data, table=table, tmp=tmp_path)
    return state


def _args(env, *a):
    return [*a, "--data", str(env["data"]), "--table", str(env["table"])]


def _src(env, name="Session 4.m4a"):
    p = env["tmp"] / name
    _wav(p)
    return p


# ---- session ids -----------------------------------------------------------

@pytest.mark.parametrize("name,expected", [
    ("Session 4.m4a", "s04"),
    ("Session 13 Part 2.m4a", "s13-p2"),
    ("session12 pt1.m4a", "s12-p1"),
    ("Session 7 (2).m4a", "s07-p2"),
    ("SESSION 21 p3.m4a", "s21-p3"),
    ("Session_4_Part_2.m4a", "s04-p2"),
    ("session_12_pt_1.m4a", "s12-p1"),
    ("Campfire Chat 2.m4a", "campfire-chat-2"),
    ("  Odd__name!! .mp3", "odd-name"),
])
def test_session_id_for(name, expected):
    assert session_id_for(name) == expected


# ---- run -------------------------------------------------------------------

def test_run_unknown_voices_says_name_the_voices(env):
    env["enroll"] = False
    shutil_lib = env["data"] / "voices"
    if shutil_lib.exists():
        import shutil
        shutil.rmtree(shutil_lib)
    res = runner.invoke(app, _args(env, "run", str(_src(env)), "--session", "s04"))
    assert res.exit_code == 0, res.output
    assert "name the voices" in res.output.lower()
    assert "tablescribe name s04" in res.output
    assert not (env["data"] / "sessions" / "s04" / "labeled.json").exists()


def test_run_all_known_continues_to_finish(env):
    res = runner.invoke(app, _args(env, "run", str(_src(env)), "--session", "s04"))
    assert res.exit_code == 0, res.output
    assert (env["data"] / "sessions" / "s04" / "labeled.json").exists()


def test_run_without_claude_stops_before_finish_with_hint(env):
    env["claude"] = False
    res = runner.invoke(app, _args(env, "run", str(_src(env)), "--session", "s04"))
    assert res.exit_code == 0, res.output
    assert not (env["data"] / "sessions" / "s04" / "labeled.json").exists()
    assert "tablescribe finish s04" in res.output


def test_run_force_redoes_stages_but_keeps_review_answers(env):
    src = _src(env)
    runner.invoke(app, _args(env, "run", str(src), "--session", "s04"))
    root = env["data"] / "sessions" / "s04"
    (root / "words.json").write_text("[]", encoding="utf-8")
    (root / "review.json").write_text("[]", encoding="utf-8")
    res = runner.invoke(app, _args(env, "run", str(src), "--session", "s04", "--force"))
    assert res.exit_code == 0, res.output
    assert (root / "words.json").read_text(encoding="utf-8") != "[]"
    assert (root / "review.json").exists() and (root / "labeled.json").exists()


# ---- batch -----------------------------------------------------------------

def test_batch_reports_one_failure_without_stopping(env):
    folder = env["tmp"] / "old"
    folder.mkdir()
    for i, name in enumerate(["Session 1.m4a", "Session 2.m4a", "Session 3.m4a"]):
        _wav(folder / name)
        os.utime(folder / name, (1000 + i, 1000 + i))
    env["fail"] = {"s02"}
    res = runner.invoke(app, _args(env, "batch", str(folder)))
    assert res.exit_code == 1, res.output
    assert (env["data"] / "sessions" / "s01" / "labeled.json").exists()
    assert (env["data"] / "sessions" / "s03" / "labeled.json").exists()
    assert "s02" in res.output and "model fell over" in res.output
    assert "2 done" in res.output and "1 failed" in res.output


def test_batch_runs_in_modification_order_then_name(env):
    folder = env["tmp"] / "old"
    folder.mkdir()
    for name, mt in [("Session 2.m4a", 10), ("Session 1.m4a", 20), ("Session 3.m4a", 20)]:
        _wav(folder / name)
        os.utime(folder / name, (mt, mt))
    res = runner.invoke(app, _args(env, "batch", str(folder)))
    order = [res.output.index(f"s0{k}") for k in (2, 1, 3)]
    assert order == sorted(order), res.output


def test_batch_pattern_and_colliding_ids(env):
    folder = env["tmp"] / "old"
    folder.mkdir()
    _wav(folder / "Session 1.m4a")
    _wav(folder / "session1.m4a")
    _wav(folder / "ignore.wav")
    res = runner.invoke(app, _args(env, "batch", str(folder), "--pattern", "*.m4a"))
    assert "1 failed" in res.output and "same session id" in res.output
    assert not (env["data"] / "sessions" / "ignore").exists()


# ---- name / finish / review ------------------------------------------------

def _ran_unknown(env):
    """A session whose voices are not yet named (library empty)."""
    env["owners"] = [0, 1, 2] * 2
    import shutil
    shutil.rmtree(env["data"] / "voices", ignore_errors=True)
    runner.invoke(app, _args(env, "run", str(_src(env)), "--session", "s04"))
    return Session(env["data"] / "sessions" / "s04")


def test_name_saves_matched_and_teaches_library(env):
    sess = _ran_unknown(env)
    assert all(s.person is None for s in load_segments(sess.matched))
    env["io"].answers = ["1", "2", "3", "1", "2", "3"]
    res = runner.invoke(app, _args(env, "name", "s04"))
    assert res.exit_code == 0, res.output
    lib = VoiceLibrary(env["data"] / "voices")
    assert lib.count("Dana") >= 1 and lib.count("Eli") >= 1
    assert any(s.person for s in load_segments(sess.matched))


def test_finish_refuses_when_not_ready_unless_anyway(env):
    sess = _ran_unknown(env)
    res = runner.invoke(app, _args(env, "finish", "s04"))
    assert res.exit_code == 1
    assert "tablescribe name s04" in res.output and "Dana" in res.output
    assert not sess.done("labeled")
    res = runner.invoke(app, _args(env, "finish", "s04", "--anyway"))
    assert res.exit_code == 0, res.output
    assert "warning" in res.output.lower() and sess.done("labeled")


def test_finish_ready_runs(env):
    runner.invoke(app, _args(env, "run", str(_src(env)), "--session", "s04"))
    (env["data"] / "sessions" / "s04" / "labeled.json").unlink()
    res = runner.invoke(app, _args(env, "finish", "s04"))
    assert res.exit_code == 0, res.output
    assert (env["data"] / "sessions" / "s04" / "labeled.json").exists()


def test_review_prints_done_and_remaining_and_falls_back_to_matched(env):
    env["claude"] = False
    runner.invoke(app, _args(env, "run", str(_src(env)), "--session", "s04"))
    sess = Session(env["data"] / "sessions" / "s04")
    segs = load_segments(sess.matched)
    segs[0].flags = ["unknown-voice"]
    segs[1].flags = ["unknown-voice"]
    save_json(sess.matched, segs)
    assert not sess.done("labeled")
    env["io"].answers = ["Eli", "", "q"]
    res = runner.invoke(app, _args(env, "review", "s04", "--pad", "1"))
    assert res.exit_code == 0, res.output
    assert "1 done" in res.output and "1 remaining" in res.output
    assert sess.done("labeled")


def test_unknown_session_gives_clear_error(env):
    res = runner.invoke(app, _args(env, "name", "nope"))
    assert res.exit_code == 1 and "nope" in res.output


# ---- token -----------------------------------------------------------------

def test_missing_token_message_never_echoes_value(monkeypatch):
    monkeypatch.delenv("HF_TOKEN", raising=False)
    with pytest.raises(cli.MissingToken) as e:
        cli.hf_token()
    assert "HF_TOKEN" in str(e.value)
    monkeypatch.setenv("HF_TOKEN", "hf_secretvalue")
    assert cli.hf_token() == "hf_secretvalue"


def test_missing_token_exits_cleanly(env, monkeypatch):
    def boom(cfg, names=None):
        raise cli.MissingToken("Set the HF_TOKEN environment variable.")
    monkeypatch.setattr(cli, "build_deps", boom)
    res = runner.invoke(app, _args(env, "run", str(_src(env)), "--session", "s04"))
    assert res.exit_code == 2 and "HF_TOKEN" in res.output


# ---- glossary --------------------------------------------------------------

def test_glossary_import_merges_sorted_unique(env):
    vault = env["tmp"] / "vault"
    (vault / "NPCs").mkdir(parents=True)
    for n in ["Grimsby", "Zorp", "Brindle"]:
        (vault / "NPCs" / f"{n}.md").write_text("x", encoding="utf-8")
    res = runner.invoke(app, ["glossary", "import", str(vault), "--table", str(env["table"]),
                              "--data", str(env["data"])])
    assert res.exit_code == 0, res.output
    data = tomllib.loads(env["table"].read_text(encoding="utf-8"))
    assert data["glossary"] == ["Brindle", "Grimsby", "Zorp"]
    assert data["dm"] == "Dana" and data["players"] == {"Eli": "Orc", "Fay": "Elf"}


def test_unexpected_error_does_not_leak_token(env, monkeypatch):
    monkeypatch.setenv("HF_TOKEN", "hf_SENTINEL_never_print_me")

    def build(cfg, names=None):
        tok = cli.hf_token()  # a local holding the secret, as real code does
        raise RuntimeError("boom " + str(len(tok)))
    monkeypatch.setattr(cli, "build_deps", build)
    res = runner.invoke(app, _args(env, "run", str(_src(env)), "--session", "s04"))
    assert res.exit_code != 0
    assert "SENTINEL" not in res.output
    assert "SENTINEL" not in repr(res.exception)


@pytest.mark.parametrize("bad", ["../x", "a/b", "a\\b", "..", "C:x", ""])
def test_bad_session_ids_rejected(env, bad):
    res = runner.invoke(app, _args(env, "run", str(_src(env)), "--session", bad))
    assert res.exit_code == 1 and "Invalid session id" in res.output
    res = runner.invoke(app, _args(env, "name", bad))
    assert res.exit_code == 1


# ---- C1 seam: --force after a review never pastes answers onto other lines ----

def test_force_rerun_with_new_words_keeps_answers_on_their_own_lines(env, monkeypatch):
    import json
    words = {"run": 0}

    def build(cfg, names=None):
        words["run"] += 1
        if words["run"] <= 2:  # first `run` and the `review`
            local = [(2.0 * i, 2.0 * i + 1.8, f"w{i}") for i in range(N)]
        else:  # whisper heard it differently: w0 changed, w1 lost -> ids shift
            local = [(0.0, 1.8, "v0")] + [(2.0 * i, 2.0 * i + 1.8, f"w{i}")
                                         for i in range(2, N)]
        t = FakeTranscriber(local)
        d = FakeDiarizer([Turn(2.0 * i, 2.0 * i + 1.8, f"C{i}") for i in range(N)])
        e = FakeEmbedder(lambda s, _e: _unit(env["owners"][int(s // 2)]))
        return (t, d, e, BadReply(), env["player"], lambda samples, sr: _unit(1), env["io"])

    monkeypatch.setattr(cli, "build_deps", build)
    src = _src(env)
    assert runner.invoke(app, _args(env, "run", str(src), "--session", "s04")).exit_code == 0
    # review: line 0 -> Eli (keep text), line 1 skipped, line 2 -> Fay with new text
    env["io"].answers = ["Eli", "", "s", "Fay", "Fay speaks", "q"]
    res = runner.invoke(app, _args(env, "review", "s04"))
    assert res.exit_code == 0, res.output
    res = runner.invoke(app, _args(env, "run", str(src), "--session", "s04", "--force"))
    assert res.exit_code == 0, res.output
    root = env["data"] / "sessions" / "s04"
    out = load_segments(root / "labeled.json")
    by_start = {s.start: s for s in out}
    assert by_start[4.0].text == "Fay speaks" and by_start[4.0].person == "Fay"
    assert by_start[4.0].confirmed
    assert by_start[0.0].text == "v0" and not by_start[0.0].confirmed  # words changed
    reviewed = [s for s in out if s.confirmed]
    assert [s.start for s in reviewed] == [4.0]
    assert "Fay speaks" not in [s.text for s in out if s.start != 4.0]
    entries = json.loads((root / "review.json").read_text(encoding="utf-8"))
    fay = next(e for e in entries if e["names"] == ["Fay"])
    assert out[fay["segment_id"]].start == 4.0


def test_force_clears_diarization_chunks_and_embedding_parts(env):
    src = _src(env)
    runner.invoke(app, _args(env, "run", str(src), "--session", "s04"))
    root = env["data"] / "sessions" / "s04"
    assert (root / "diarization_chunks" / "000.json").exists()
    assert (root / "embedding_parts" / "0000.npz").exists()
    (root / "diarization_chunks" / "000.json").write_text("[]", encoding="utf-8")
    res = runner.invoke(app, _args(env, "run", str(src), "--session", "s04", "--force"))
    assert res.exit_code == 0, res.output
    assert (root / "diarization.json").read_text(encoding="utf-8").strip() != "[]"


# ---- minor: stale labeled.json warning ----

@pytest.mark.parametrize("cmd", ["review", "eval"])
def test_warns_when_labeled_is_older_than_matched(env, cmd):
    runner.invoke(app, _args(env, "run", str(_src(env)), "--session", "s04"))
    root = env["data"] / "sessions" / "s04"
    lab = root / "labeled.json"
    st = lab.stat()
    os.utime(root / "matched.json", (st.st_atime + 60, st.st_mtime + 60))
    gold = env["tmp"] / "gold.json"
    gold.write_text('[{"start": 0, "end": 2, "person": "Dana", "role": "", "text": "w0"}]',
                    encoding="utf-8")
    extra = ["--gold", str(gold)] if cmd == "eval" else []
    res = runner.invoke(app, _args(env, cmd, "s04", *extra))
    assert res.exit_code == 0, res.output
    assert "older than matched.json" in res.output and "tablescribe finish s04" in res.output


def test_no_stale_warning_when_labeled_is_newer(env):
    runner.invoke(app, _args(env, "run", str(_src(env)), "--session", "s04"))
    res = runner.invoke(app, _args(env, "review", "s04"))
    assert "older than matched.json" not in res.output


def test_gold_labels_window_blind_then_eval_scores_it(env):
    env["claude"] = False
    runner.invoke(app, _args(env, "run", str(_src(env)), "--session", "s04"))
    sess = Session(env["data"] / "sessions" / "s04")
    first = load_segments(sess.matched)[0]
    before = sess.matched.read_bytes()
    env["io"].answers = ["Dana", "1", "", "q"]
    res = runner.invoke(app, _args(env, "gold", "s04", "--from", "0:00", "--to", "999"))
    assert res.exit_code == 0, res.output
    assert "1 line" in res.output
    gold = sess.root / "gold.json"
    data = json.loads(gold.read_text(encoding="utf-8"))
    assert data[0]["start"] == first.start and data[0]["person"] == "Dana"
    assert sess.matched.read_bytes() == before  # labeling never touches the session
    res = runner.invoke(app, _args(env, "eval", "s04", "--gold", str(gold)))
    assert res.exit_code == 0 and "Person accuracy" in res.output


@pytest.mark.parametrize("bad", ["abc", "5:99", "-1"])
def test_gold_rejects_bad_times(env, bad):
    env["claude"] = False
    runner.invoke(app, _args(env, "run", str(_src(env)), "--session", "s04"))
    res = runner.invoke(app, _args(env, "gold", "s04", "--from", bad, "--to", "10"))
    assert res.exit_code == 1 and "time" in res.output.lower()


def test_name_clips_option_offers_clips_when_library_is_full(env):
    env["claude"] = False
    runner.invoke(app, _args(env, "run", str(_src(env)), "--session", "s04"))
    lib = VoiceLibrary(env["data"] / "voices")
    for k, p in enumerate(["Dana", "Eli", "Fay"]):
        for _ in range(3):  # top up to the naming target of 8
            lib.add(p, _unit(k))
    env["io"].answers = ["5", "5", "q"]
    res = runner.invoke(app, _args(env, "name", "s04"))  # library already full
    assert res.exit_code == 0, res.output
    assert env["io"].answers == ["5", "5", "q"]
    res = runner.invoke(app, _args(env, "name", "s04", "--clips", "2"))
    assert res.exit_code == 0, res.output
    assert env["io"].answers == ["q"]


def test_console_drops_keys_typed_ahead(monkeypatch):
    msvcrt = pytest.importorskip("msvcrt")
    waiting = ["\r", "\r", "x"]
    monkeypatch.setattr(msvcrt, "kbhit", lambda: bool(waiting))
    monkeypatch.setattr(msvcrt, "getwch", lambda: waiting.pop(0))
    cli.ConsoleIO().discard_typed()
    assert waiting == []


def test_name_skips_lines_in_the_gold_file(env):
    env["claude"] = False
    runner.invoke(app, _args(env, "run", str(_src(env)), "--session", "s04"))
    sess = Session(env["data"] / "sessions" / "s04")
    segs = load_segments(sess.matched)
    gold = [{"start": s.start, "end": s.end, "person": "Dana", "role": "", "text": s.text}
            for s in segs]
    (sess.root / "gold.json").write_text(json.dumps(gold), encoding="utf-8")
    env["io"].answers = ["1", "q"]
    res = runner.invoke(app, _args(env, "name", "s04"))
    assert res.exit_code == 0, res.output
    assert "Named 0" in res.output and "answer key" in res.output


def test_table_commands_report_plainly(env):
    r = _invoke_all(env)
    assert "Backup: " in r["backup"] and "Nothing changed" in r["again"]
    assert "Session 4: DM" in r["spotlight"]
    assert "0 bad stretches" in r["rewords"]
    assert "Recordings: 1." in r["search"] and "s04" in r["search"]
    assert "Nothing found" in r["nowhere"]


def _invoke_all(env):
    m4a = _src(env)
    run = lambda *a: CliRunner().invoke(cli.app, _args(env, *a)).output  # noqa: E731
    run("run", str(m4a), "--session", "s04")
    usb = str(env["tmp"] / "usb")
    return {"backup": run("backup", "--to", usb), "again": run("backup", "--to", usb),
            "spotlight": run("spotlight"), "rewords": run("rewords", "s04"),
            "search": run("search", "W1"), "nowhere": run("search", "zeppelin")}
