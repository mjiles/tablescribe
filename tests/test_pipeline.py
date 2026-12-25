import numpy as np
import pytest
import soundfile as sf

from tablescribe import pipeline
from tablescribe.archive import Session
from tablescribe.config import TableConfig
from tablescribe.models import Segment, Turn, load_segments, save_json
from tablescribe.pipeline import Settings, finish_session, run_session
from tablescribe.voices import VoiceLibrary
from tests.fakes import FakeDiarizer, FakeEmbedder, FakeTranscriber, FlakyDiarizer

CFG = TableConfig(kind="game", host="Dana", players={"Eli": "Orc", "Fay": "Elf"}, glossary=["Zorp"])
N = 10  # one 1-second segment every 2 seconds


@pytest.fixture
def src(tmp_path):
    p = tmp_path / "in.wav"
    sf.write(p, np.zeros(16000 * 20, dtype="float32"), 16000)
    return p


def _unit(i):
    v = np.zeros(4)
    v[i] = 1.0
    return v


def _setup(tmp_path, owners, enroll=True):
    """owners[i] = person index (0..2) or 3 for a stranger, for segment i."""
    t = FakeTranscriber([(2.0 * i, 2.0 * i + 1.0, f"w{i}") for i in range(N)])
    d = FakeDiarizer([Turn(2.0 * i, 2.0 * i + 1.0, f"C{i}") for i in range(N)])
    e = FakeEmbedder(lambda s, _e: _unit(owners[int(s // 2)]))
    lib = VoiceLibrary(tmp_path / "voices")
    if enroll:
        for k, p in enumerate(["Dana", "Eli", "Fay"]):
            for _ in range(5):
                lib.add(p, _unit(k))
    return t, d, e, lib, Session(tmp_path / "sess")


def test_run_writes_every_stage_file(tmp_path, src):
    t, d, e, lib, sess = _setup(tmp_path, [0, 1, 2] * 3 + [0])
    run_session(src, sess, CFG, lib, t, d, e, Settings())
    for name in ["audio.wav", "words.json", "diarization.json", "segments.json",
                 "embeddings.npz", "matched.json"]:
        assert (sess.root / name).exists(), name
    assert (sess.root / "chunks" / "000.json").exists()
    assert set(np.load(sess.embeddings).files) == {str(i) for i in range(N)}
    assert not (sess.root / "labeled.json").exists()
    assert not (sess.root / "labeled.md").exists()


def test_run_resumes_after_crash(tmp_path, src):
    t, _, e, lib, sess = _setup(tmp_path, [0] * N)
    d = FlakyDiarizer([Turn(2.0 * i, 2.0 * i + 1.0, f"C{i}") for i in range(N)])
    with pytest.raises(RuntimeError):
        run_session(src, sess, CFG, lib, t, d, e, Settings())
    assert sess.done("audio") and sess.done("words") and not sess.done("diarization")
    calls = len(t.calls)
    assert calls > 0
    res = run_session(src, sess, CFG, lib, t, d, e, Settings())
    assert len(t.calls) == calls
    assert sess.done("matched")
    assert res.ready_for_roles


def test_partial_audio_is_not_trusted(tmp_path, src, monkeypatch):
    t, d, e, lib, sess = _setup(tmp_path, [0] * N)

    def dying_to_wav(s, dst):
        dst.write_bytes(b"RIFF-half-written")
        raise RuntimeError("killed mid-convert")

    monkeypatch.setattr(pipeline, "to_wav", dying_to_wav)
    with pytest.raises(RuntimeError):
        run_session(src, sess, CFG, lib, t, d, e, Settings())
    assert not sess.done("audio")
    monkeypatch.undo()
    # leftover temp file from the crash is redone, not trusted
    sess.root.joinpath("audio.tmp.wav").write_bytes(b"garbage")
    run_session(src, sess, CFG, lib, t, d, e, Settings())
    assert sess.done("audio")
    assert sf.info(sess.audio).frames == 16000 * 20
    assert not (sess.root / "audio.tmp.wav").exists()


def test_empty_library_stops_before_roles(tmp_path, src):
    t, d, e, lib, sess = _setup(tmp_path, [0] * N, enroll=False)
    res = run_session(src, sess, CFG, lib, t, d, e, Settings())
    assert res.ready_for_roles is False
    assert sorted(res.missing_voices) == ["Dana", "Eli", "Fay"]
    assert not (sess.root / "labeled.json").exists()


def test_too_much_unknown_stops(tmp_path, src):
    t, d, e, lib, sess = _setup(tmp_path, [0, 1, 2, 0, 1, 2, 0, 3, 3, 3])
    res = run_session(src, sess, CFG, lib, t, d, e, Settings())
    assert res.missing_voices == []
    assert res.unknown_share == pytest.approx(0.3)
    assert res.ready_for_roles is False


def test_all_known_is_ready(tmp_path, src):
    t, d, e, lib, sess = _setup(tmp_path, [0, 1, 2, 0, 1, 2, 0, 1, 2, 3])
    res = run_session(src, sess, CFG, lib, t, d, e, Settings())
    assert res.unknown_share == pytest.approx(0.1)
    assert res.ready_for_roles is True


def test_default_models_wires_glossary_without_loading(monkeypatch):
    t, d, e = pipeline.default_models(CFG, "tok")
    assert t.listen_for.startswith("Orc, Elf, Zorp. ")  # PC names first
    assert t._model is None and d.token == "tok" and e.token == "tok"


def test_rerun_after_naming_voices_becomes_ready(tmp_path, src):
    t, d, e, lib, sess = _setup(tmp_path, [0, 1, 2] * 3 + [0], enroll=False)
    first = run_session(src, sess, CFG, lib, t, d, e, Settings())
    assert first.ready_for_roles is False and first.unknown_share == 1.0
    for k, p in enumerate(["Dana", "Eli", "Fay"]):
        for _ in range(5):
            lib.add(p, _unit(k))
    n_t, n_e = len(t.calls), len(e.calls)
    d_calls = []
    d.diarize_span = lambda wav, s, e: d_calls.append(1)
    second = run_session(src, sess, CFG, lib, t, d, e, Settings())
    assert second.ready_for_roles is True and second.unknown_share == 0.0
    assert (len(t.calls), len(e.calls), d_calls) == (n_t, n_e, [])


def test_dm_also_a_player_is_listed_once(tmp_path, src):
    t, d, e, lib, sess = _setup(tmp_path, [0] * N, enroll=False)
    cfg = TableConfig(kind="game", host="Dana", players={"Dana": "Orc", "Eli": "Elf"})
    res = run_session(src, sess, cfg, lib, t, d, e, Settings())
    assert sorted(res.missing_voices) == ["Dana", "Eli"]


def test_finish_keeps_crosstalk_confirmed_from_labeled(tmp_path):
    from tablescribe.models import Segment, load_segments, save_json
    s = Session(tmp_path / "s")
    s.root.mkdir()
    matched = [Segment(0, 0, 2, "orig", "c", person="Dana", flags=["unknown-voice"])]
    save_json(s.matched, matched)
    answered = Segment(0, 0, 2, "both talking", "c", person="Eli",
                       flags=["crosstalk-confirmed:Eli,Fay"], source_text="orig")
    save_json(s.labeled_json, [answered])
    pipeline.finish_session(s, CFG, VoiceLibrary(tmp_path / "v"), None)
    out = load_segments(s.labeled_json)[0]
    assert out.person == "Eli" and out.text == "both talking"
    assert "crosstalk-confirmed:Eli,Fay" in out.flags


def test_role_pass_cannot_change_crosstalk_confirmed_text_or_person(tmp_path):
    import json
    from tablescribe.models import Segment, load_segments, save_json
    s = Session(tmp_path / "s")
    s.root.mkdir()
    save_json(s.matched, [Segment(0, 0, 2, "orig", "c", person="Dana")])
    save_json(s.labeled_json, [Segment(0, 0, 2, "Zorp here", "c", person="Eli",
                                       flags=["crosstalk-confirmed:Eli,Fay"],
                                       source_text="orig")])

    def sneaky(prompt):
        return json.dumps([{"id": 0, "role": "pc:Orc", "text": "Zorp there"}])
    pipeline.finish_session(s, CFG, VoiceLibrary(tmp_path / "v"), sneaky)
    out = load_segments(s.labeled_json)[0]
    assert (out.person, out.text) == ("Eli", "Zorp here")


# ---- C1: carry-over after re-transcription matches the same line, not the same id ----

def test_resume_carries_review_by_time_and_text_not_id(tmp_path):
    import json
    from tablescribe.models import Segment, load_segments, save_json
    s = Session(tmp_path / "s")
    s.root.mkdir()
    # old run: ids 0,1,2; the user confirmed line 2 ("w2" at 4 s) as Fay
    old = [Segment(0, 0, 1, "w0", "c", person="Dana", role="ooc", source_text="w0"),
           Segment(1, 2, 3, "w1", "c", person="Dana", role="ooc", source_text="w1"),
           Segment(2, 4, 5, "Fay speaks", "c", person="Fay", confirmed=True,
                   source_text="w2")]
    save_json(s.labeled_json, old)
    s.review.write_text(json.dumps([{"segment_id": 2, "start": 4, "end": 5,
                                     "names": ["Fay"], "text": "Fay speaks"}]))
    # re-transcribed: line 1 vanished, so ids shifted; line 0's words changed
    new = [Segment(0, 0, 1, "v0", "c", person="Dana", source_text="v0"),
           Segment(1, 4, 5, "w2", "c", person="Dana", source_text="w2"),
           Segment(2, 6, 7, "w3", "c", person="Dana", source_text="w3")]
    save_json(s.matched, new)
    pipeline.finish_session(s, CFG, VoiceLibrary(tmp_path / "v"), None)
    out = load_segments(s.labeled_json)
    assert (out[1].person, out[1].text, out[1].confirmed) == ("Fay", "Fay speaks", True)
    assert not out[2].confirmed and out[2].text == "w3" and out[2].person == "Dana"
    assert out[0].text == "v0" and out[0].role is None  # different words: not carried
    assert json.loads(s.review.read_text())[0]["segment_id"] == 1


def test_resume_drops_old_line_with_same_time_but_different_words(tmp_path):
    from tablescribe.models import Segment, load_segments, save_json
    s = Session(tmp_path / "s")
    s.root.mkdir()
    save_json(s.labeled_json, [Segment(0, 0, 2, "Eli here", "c", person="Eli",
                                       confirmed=True, source_text="eli hear")])
    save_json(s.matched, [Segment(0, 0, 2, "totally new", "c", person="Dana",
                                  source_text="totally new")])
    pipeline.finish_session(s, CFG, VoiceLibrary(tmp_path / "v"), None)
    out = load_segments(s.labeled_json)[0]
    assert (out.person, out.text, out.confirmed) == ("Dana", "totally new", False)


def test_assemble_records_source_text():
    from tablescribe.assemble import assemble
    from tablescribe.models import Word
    segs = assemble([Word(0, 0.5, "hi", 0.9), Word(0.6, 1.0, "there", 0.9)],
                    [Turn(0, 2, "A")])
    assert segs[0].source_text == "hi there"


def test_finish_does_not_send_unknown_voice_lines_to_claude(tmp_path):
    import json
    from tablescribe.models import Segment, load_segments, save_json
    s = Session(tmp_path / "s")
    s.root.mkdir()
    save_json(s.matched, [Segment(0, 0, 2, "who?", "c", flags=["unknown-voice"]),
                          Segment(1, 3, 5, "Zorp waves", "c", person="Dana")])
    prompts = []

    def runner(prompt):
        if "LINES:\n" not in prompt:
            return "[]"
        prompts.append(prompt)
        return json.dumps([{"id": 1, "role": "narration", "text": "Zorp waves"}])
    pipeline.finish_session(s, CFG, VoiceLibrary(tmp_path / "v"), runner)
    lines = prompts[0].split("LINES:\n")[1]
    assert "who?" not in lines and "Zorp waves" in lines
    out = load_segments(s.labeled_json)
    assert out[0].role is None and "unclear-role" in out[0].flags
    assert out[1].role == "narration"


def test_answer_given_while_finish_runs_is_kept(tmp_path):
    import json as j

    from tablescribe.review import Reviewer

    s = Session(tmp_path / "s04")
    lines = [Segment(i, i * 3.0, i * 3.0 + 2, f"words {i}", "A", person=None if i == 1 else "Dana",
                     source_text=f"words {i}") for i in range(3)]
    save_json(s.matched, lines)
    save_json(s.labeled_json, lines)
    cfg = TableConfig(kind="game", host="Dana", players={"Sam": "Brindle"})

    def runner(prompt):  # the user answers on the page while Claude is thinking
        if "You label lines" not in prompt:
            return "[]"
        segs = load_segments(s.labeled_json)
        book = Reviewer(s, segs, VoiceLibrary(tmp_path / "voices"), lambda seg, p: None)
        book.record(segs[1], ["Sam"], "I open the door")
        book.set_role(segs[2], "ooc")
        return j.dumps([{"id": i, "role": "narration", "text": f"words {i}"} for i in (0, 2)])

    finish_session(s, cfg, VoiceLibrary(tmp_path / "voices"), runner)
    out = load_segments(s.labeled_json)
    assert (out[1].person, out[1].confirmed, out[1].text) == ("Sam", True, "I open the door")
    assert out[2].role == "ooc"
    assert out[0].role == "narration"
    assert "I open the door" in s.labeled_md.read_text(encoding="utf-8")
    assert j.loads(s.review.read_text(encoding="utf-8"))[0]["segment_id"] == 1
