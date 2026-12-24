import json

import numpy as np
import pytest
import soundfile as sf

from tablescribe import pipeline
from tablescribe.archive import Session
from tablescribe.config import TableConfig
from tablescribe.models import Segment, load_segments, save_json
from tablescribe.review import ReviewResult, review
from tablescribe.voices import VoiceLibrary, apply_matches
from tests.fakes import FakeIO, FakePlayer

CFG = TableConfig(kind="game", host="Dana", players={"Eli": "Orc", "Fay": "Elf"})
SR = 16000


def embed(samples, sr):
    return np.array([float(len(samples)), 1.0])


@pytest.fixture
def session(tmp_path):
    s = Session(tmp_path / "sess")
    s.root.mkdir()
    sf.write(s.audio, np.zeros(SR * 60, dtype="float32"), SR)
    return s


def mk(starts, dur=2.0):
    return [Segment(i, st, st + dur, f"t{i}", None, person="Dana", role="ooc",
                    flags=["unknown-voice"]) for i, st in enumerate(starts)]


def run(session, segs, answers, tmp_path, pad=3.0):
    lib = VoiceLibrary(tmp_path / "v")
    io, pl = FakeIO(answers), FakePlayer()
    res = review(session, segs, lib, io, pl, embed, pad_s=pad, cfg=CFG)
    return res, lib, io, pl


def test_single_name_confirms_and_teaches_voice(session, tmp_path):
    segs = mk([10.0])
    res, lib, io, pl = run(session, segs, ["eli", "new words"], tmp_path)
    s = segs[0]
    assert s.person == "Eli" and s.confirmed and s.flags == [] and s.text == "new words"
    assert lib.count("Eli") == 1
    assert res == ReviewResult(1, 0)
    # taught embedding came from the unpadded 2 s segment
    assert np.load(lib._path("Eli"))[0][0] == 2 * SR
    entry = json.loads(session.review.read_text())[0]
    assert entry["segment_id"] == 0 and entry["names"] == ["Eli"] and entry["text"] == "new words"
    assert "1 of 1" in " ".join(io.prompts + io.said)


def test_enter_keeps_text_and_number_menu(session, tmp_path):
    segs = mk([10.0])
    run(session, segs, ["3", ""], tmp_path)
    assert segs[0].person == "Fay" and segs[0].text == "t0"


def test_unknown_name_is_reasked(session, tmp_path):
    segs = mk([10.0])
    res, lib, io, _ = run(session, segs, ["Zed", "Eli, Zed", "dana", ""], tmp_path)
    assert segs[0].person == "Dana" and lib.people() == ["Dana"]


def test_multiple_names_record_overlap_without_teaching(session, tmp_path):
    segs = mk([10.0])
    res, lib, _, _ = run(session, segs, ["Eli, Fay", ""], tmp_path)
    s = segs[0]
    assert s.person == "Eli" and s.flags == ["crosstalk-confirmed:Eli,Fay"]
    assert not s.confirmed and lib.people() == []
    assert json.loads(session.review.read_text())[0]["names"] == ["Eli", "Fay"]
    assert res.done == 1 and res.remaining == 0


def test_crosstalk_confirmed_not_reflagged(session, tmp_path):
    segs = mk([10.0])
    run(session, segs, ["Eli, Fay", ""], tmp_path)
    res, *_ = run(session, segs, [], tmp_path)
    assert res == ReviewResult(0, 0)


def test_replay_plays_again(session, tmp_path):
    segs = mk([10.0])
    _, _, _, pl = run(session, segs, ["r", "Eli", ""], tmp_path)
    assert len(pl.calls) == 2 and pl.calls[0] == pl.calls[1]


def test_replay_works_at_the_text_question(session, tmp_path):
    segs = mk([10.0])
    _, _, io, pl = run(session, segs, ["Eli", "r", "R", ""], tmp_path)
    assert len(pl.calls) == 3 and pl.calls[0] == pl.calls[2]
    assert segs[0].text == "t0" and segs[0].confirmed
    assert "r) replay" in io.prompts[1]


def test_back_at_text_question_reasks_who_spoke(session, tmp_path):
    segs = mk([10.0])
    res, lib, io, _ = run(session, segs, ["Eli", "b", "Fay", ""], tmp_path)
    assert segs[0].person == "Fay" and segs[0].text == "t0"
    assert lib.people() == ["Fay"] and res == ReviewResult(1, 0)
    assert "b) back" in io.prompts[0] and "b) back" in io.prompts[1]


def test_back_replaces_the_previous_answer(session, tmp_path):
    segs = mk([10.0, 20.0])
    res, lib, _, _ = run(session, segs, ["Eli", "fixed words", "b", "Fay", "", "Eli", ""], tmp_path)
    assert [s.person for s in segs] == ["Fay", "Eli"]
    assert segs[0].text == "fixed words"  # Enter keeps the text already corrected
    assert lib.count("Fay") == 1 and lib.count("Eli") == 1  # the wrong clip was unlearned
    entries = json.loads(session.review.read_text())
    assert [(e["segment_id"], e["names"]) for e in entries] == [(0, ["Fay"]), (1, ["Eli"])]
    assert res == ReviewResult(2, 0)
    assert [s.person for s in load_segments(session.labeled_json)] == ["Fay", "Eli"]


def test_back_then_skip_or_quit_keeps_the_answer(session, tmp_path):
    segs = mk([10.0, 20.0])
    res, lib, io, _ = run(session, segs, ["Eli", "", "b", "s", "b", "q"], tmp_path)
    assert segs[0].person == "Eli" and segs[0].confirmed and lib.count("Eli") == 1
    assert res == ReviewResult(1, 1)
    assert "answered" in " ".join(io.said).lower()


def test_back_reaches_a_skipped_line(session, tmp_path):
    segs = mk([10.0, 20.0])
    res, *_ = run(session, segs, ["s", "b", "Eli", "", "Fay", ""], tmp_path)
    assert [s.person for s in segs] == ["Eli", "Fay"] and res == ReviewResult(2, 0)


def test_back_on_the_first_line_stays_there(session, tmp_path):
    segs = mk([10.0])
    res, _, io, _ = run(session, segs, ["b", "Eli", ""], tmp_path)
    assert segs[0].person == "Eli" and res == ReviewResult(1, 0)
    assert "first line" in " ".join(io.said).lower()


def test_back_undoes_guest_and_crosstalk_answers(session, tmp_path):
    segs = mk([10.0, 20.0])
    _, lib, _, _ = run(session, segs, ["g", "b", "Dana", "", "Eli, Fay", "", ], tmp_path)
    assert segs[0].person == "Dana" and segs[0].confirmed and segs[0].flags == []
    assert segs[0].role == "ooc"  # same speaker as before the guest answer: role is back
    assert segs[1].flags == ["crosstalk-confirmed:Eli,Fay"]
    segs = mk([10.0, 20.0])
    session.review.unlink()
    run(session, segs, ["Eli, Fay", "", "b", "Eli", ""], tmp_path)
    assert segs[0].confirmed and segs[0].flags == []


def test_voice_model_loads_before_the_first_question(session, tmp_path):
    io, asked_at = FakeIO(["Eli", ""]), []

    def slow(samples, sr):
        asked_at.append(len(io.prompts))
        return np.array([1.0, 0.0])

    lib = VoiceLibrary(tmp_path / "v")
    review(session, mk([10.0]), lib, io, FakePlayer(), slow, cfg=CFG)
    assert asked_at == [0, 2]  # once up front, once to learn the answer
    assert "loading the voice model" in io.said[0].lower()
    assert lib.count("Eli") == 1  # the warm-up itself teaches nothing


def test_nothing_to_review_does_not_load_the_model(session, tmp_path):
    def never(samples, sr):
        raise AssertionError("model loaded")

    io = FakeIO([])
    review(session, [], VoiceLibrary(tmp_path / "v"), io, FakePlayer(), never, cfg=CFG)
    assert io.said == []


def test_keys_pressed_while_busy_are_dropped(session, tmp_path):
    _, _, io, _ = run(session, mk([10.0, 20.0]), ["Eli", "", "Fay", ""], tmp_path)
    assert io.discarded_at == [0, 2, 4]  # after loading, and after each saved answer


def test_plays_only_the_line_and_c_adds_context(session, tmp_path):
    segs = mk([10.0])
    _, _, io, pl = run(session, segs, ["c", "r", "Eli", "c", "r", ""], tmp_path)
    line, context = int(round(2.4 * SR)), int(round(8.0 * SR))  # 0.2 s and 3 s each side
    assert [n for n, _ in pl.calls] == [line, context, line, context, line]
    assert segs[0].text == "t0"
    assert "c) more context" in io.prompts[0]
    assert "this line only" in io.prompts[-1].lower()


def test_skip_leaves_flagged(session, tmp_path):
    segs = mk([10.0, 20.0])
    res, *_ = run(session, segs, ["s", "Eli", ""], tmp_path)
    assert res == ReviewResult(1, 1)
    assert segs[0].flags == ["unknown-voice"] and segs[1].confirmed


def test_quit_saves_progress(session, tmp_path):
    segs = mk([10.0, 20.0, 30.0])
    res, *_ = run(session, segs, ["Eli", "", "q"], tmp_path)
    assert res == ReviewResult(1, 2)
    assert len(json.loads(session.review.read_text())) == 1
    disk = load_segments(session.labeled_json)
    assert disk[0].confirmed and disk[0].person == "Eli"
    assert not disk[1].confirmed and disk[1].flags == ["unknown-voice"]
    assert "✓" in session.labeled_md.read_text(encoding="utf-8")


def test_keyboard_interrupt_behaves_like_quit(session, tmp_path):
    class Boom(FakeIO):
        def ask(self, prompt):
            if not self.answers:
                raise KeyboardInterrupt
            return super().ask(prompt)

    segs = mk([10.0, 20.0, 30.0])
    lib = VoiceLibrary(tmp_path / "v")
    res = review(session, segs, lib, Boom(["Eli", ""]), FakePlayer(), embed, cfg=CFG)
    assert res == ReviewResult(1, 2)
    assert len(json.loads(session.review.read_text())) == 1
    assert load_segments(session.labeled_json)[0].confirmed


def test_review_appends_to_existing_review_json(session, tmp_path):
    run(session, mk([10.0]), ["Eli", ""], tmp_path)
    run(session, mk([10.0]), ["Fay", ""], tmp_path)
    assert len(json.loads(session.review.read_text())) == 2


def test_padding_clamped_at_file_start(session, tmp_path):
    segs = mk([0.5])
    _, _, _, pl = run(session, segs, ["c", "q"], tmp_path)
    # context starts at 0.0 (not -2.5) and runs to end + pad = 2.5 + 3.0
    assert pl.calls[1] == (int(round(5.5 * SR)), SR)


def test_padding_clamped_at_file_end(session, tmp_path):
    segs = mk([59.0])
    _, _, _, pl = run(session, segs, ["c", "q"], tmp_path)
    assert pl.calls[1] == (int(round((60 - 56.0) * SR)), SR)


def test_apply_matches_leaves_confirmed_alone(tmp_path):
    lib = VoiceLibrary(tmp_path / "v")
    lib.add("Eli", np.array([1.0, 0.0]))
    s = Segment(0, 0, 2, "x", None, person="Fay", person_score=0.9, flags=[], confirmed=True)
    apply_matches([s], {0: np.array([1.0, 0.0])}, lib)
    assert s.person == "Fay" and s.person_score == 0.9 and s.flags == []


def test_finish_keeps_confirmed_from_labeled(tmp_path):
    s = Session(tmp_path / "s")
    s.root.mkdir()
    matched = [Segment(0, 0, 2, "orig", "c", person="Dana", flags=["unknown-voice"]),
               Segment(1, 3, 5, "two", "c", person="Dana")]
    save_json(s.matched, matched)
    labeled = [Segment(0, 0, 2, "fixed", "c", person="Eli", role="pc:Orc", flags=[],
                       confirmed=True, source_text="orig"), matched[1]]
    save_json(s.labeled_json, labeled)
    pipeline.finish_session(s, CFG, VoiceLibrary(tmp_path / "v"), None)
    out = load_segments(s.labeled_json)
    assert (out[0].person, out[0].text, out[0].role, out[0].confirmed, out[0].flags) == \
        ("Eli", "fixed", "pc:Orc", True, [])


# ---- C2: review only teaches the library from usable, finite voiceprints ----

def test_tiny_clip_confirms_without_teaching(session, tmp_path):
    segs = [Segment(0, 10.0, 10.05, "hm", None, person="Dana", flags=["unknown-voice"])]
    res, lib, io, _ = run(session, segs, ["Eli", ""], tmp_path)
    assert segs[0].person == "Eli" and segs[0].confirmed
    assert lib.people() == [] and res.done == 1
    assert any("too short" in m for m in io.said)


def test_nan_voiceprint_is_not_taught(session, tmp_path):
    segs = mk([10.0])
    lib = VoiceLibrary(tmp_path / "v")
    io = FakeIO(["Eli", ""])
    res = review(session, segs, lib, io, FakePlayer(),
                 lambda s, sr: np.array([np.nan, 1.0]), cfg=CFG)
    assert segs[0].confirmed and segs[0].person == "Eli"
    assert lib.people() == [] and res.done == 1


def test_embedder_error_confirms_without_teaching(session, tmp_path):
    def broken(samples, sr):
        raise RuntimeError("model fell over")
    segs = mk([10.0])
    lib = VoiceLibrary(tmp_path / "v")
    io = FakeIO(["Eli", ""])
    res = review(session, segs, lib, io, FakePlayer(), broken, cfg=CFG)
    assert segs[0].confirmed and lib.people() == [] and res.done == 1
    assert any("not learned" in m for m in io.said)


# ---- I3: a corrected speaker drops the old speaker's role ----

def test_changing_person_clears_role(session, tmp_path):
    segs = mk([10.0, 20.0])  # both Dana, role "ooc"
    run(session, segs, ["Eli", "", "Dana", ""], tmp_path)
    assert segs[0].person == "Eli" and segs[0].role is None
    assert segs[1].person == "Dana" and segs[1].role == "ooc"


def test_crosstalk_answer_with_new_first_person_clears_role(session, tmp_path):
    segs = mk([10.0])
    run(session, segs, ["Eli, Fay", ""], tmp_path)
    assert segs[0].role is None


def test_finish_gives_confirmed_role_none_line_a_role(tmp_path):
    s = Session(tmp_path / "s")
    s.root.mkdir()
    save_json(s.matched, [Segment(0, 0, 2, "orig", "c", person="Dana", source_text="orig")])
    save_json(s.labeled_json, [Segment(0, 0, 2, "Eli talks", "c", person="Eli",
                                       confirmed=True, source_text="orig")])
    seen = []

    def runner(prompt):
        seen.append(prompt)
        return json.dumps([{"id": 0, "role": "pc:Orc", "text": "Zorp talks"}])
    pipeline.finish_session(s, CFG, VoiceLibrary(tmp_path / "v"), runner)
    out = load_segments(s.labeled_json)[0]
    assert (out.person, out.text, out.role, out.confirmed) == ("Eli", "Eli talks", "pc:Orc", True)


# ---- I4: one question per line; a guest answer ----

def test_line_with_several_flags_is_asked_once(session, tmp_path):
    segs = mk([10.0, 20.0])
    segs[0].flags = ["unknown-voice", "crosstalk", "unclear-role"]
    res, lib, io, _ = run(session, segs, ["s", "s"], tmp_path)
    asked = [p for p in io.prompts if p.startswith("Who spoke?")]
    assert len(asked) == 2 and res == ReviewResult(0, 2)
    assert any(m.startswith("1 of 2") for m in io.said)
    assert any(m.startswith("2 of 2") for m in io.said)


def test_guest_answer_marks_line_reviewed_without_teaching(session, tmp_path):
    segs = mk([10.0, 20.0])
    res, lib, io, _ = run(session, segs, ["g", "Eli", ""], tmp_path)
    g = segs[0]
    assert g.person is None and g.flags == ["guest-confirmed"] and not g.confirmed
    assert g.role is None
    assert lib.count("Eli") == 1 and len(lib.people()) == 1  # guest taught nothing
    assert res == ReviewResult(2, 0)
    assert json.loads(session.review.read_text())[0]["names"] == ["guest"]
    res2, *_ = run(session, segs, [], tmp_path)  # not re-asked
    assert res2 == ReviewResult(0, 0)
    assert "**Guest:**" in session.labeled_md.read_text(encoding="utf-8")


def test_guest_line_survives_finish(tmp_path):
    s = Session(tmp_path / "s")
    s.root.mkdir()
    save_json(s.matched, [Segment(0, 0, 2, "hi", "c", person="Dana", source_text="hi")])
    save_json(s.labeled_json, [Segment(0, 0, 2, "hi", "c", flags=["guest-confirmed"],
                                       source_text="hi")])
    pipeline.finish_session(s, CFG, VoiceLibrary(tmp_path / "v"), None)
    out = load_segments(s.labeled_json)[0]
    assert out.person is None and out.flags == ["guest-confirmed"]
