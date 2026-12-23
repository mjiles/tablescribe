import json

import numpy as np
import pytest
import soundfile as sf
from tests.fakes import FakeEmbedder

from tablescribe.archive import Session
from tablescribe.models import Segment, Turn, Word, load_segments, save_json
from tablescribe.pipeline import load_embeddings
from tablescribe.split import centers, cut_points, split_session, undo_split
from tablescribe.voices import VoiceLibrary

A, B = np.eye(4)[0], np.eye(4)[1]


def words(n, start=0.0, step=0.5):
    return [Word(start + i * step, start + i * step + 0.4, f"w{i}", 0.9) for i in range(n)]


def test_windows_reach_both_ends_and_short_lines_get_one():
    c = centers(10.0, 14.0)
    assert c[0] == pytest.approx(10.8) and c[-1] == pytest.approx(13.2)
    assert list(centers(0.0, 1.0)) == [0.5]


def test_cut_where_the_voice_changes_and_not_for_one_voice():
    at = np.arange(0.5, 6, 0.5)
    change = np.where(at[:, None] < 3.0, [[0.7, 0.2]], [[0.2, 0.7]])
    (a, b), (c, d) = cut_points(words(12), at, change)
    assert (a, d) == (0, 12) and b == c and abs(b - 6) <= 1
    assert cut_points(words(12), at, np.tile([0.7, 0.2], (len(at), 1))) == [(0, 12)]


def test_a_brief_or_weak_change_does_not_cut():
    at = np.arange(0.5, 6, 0.5)
    weak = np.tile([0.50, 0.45], (len(at), 1))
    weak[6:] = [0.48, 0.50]
    assert cut_points(words(12), at, weak) == [(0, 12)]


@pytest.fixture
def sess(tmp_path):
    s = Session(tmp_path / "s04")
    s.root.mkdir()
    sf.write(s.audio, np.zeros(16000 * 30, dtype="float32"), 16000)
    ws = words(12) + words(12, start=10.0)
    save_json(s.words, ws)
    save_json(s.diarization, [Turn(0, 7, "X"), Turn(3.6, 3.9, "Y"), Turn(10, 17, "X")])
    text = " ".join(f"w{i}" for i in range(12))
    save_json(s.segments, [Segment(0, 0.0, 5.9, text, "X", flags=["crosstalk"], source_text=text),
                           Segment(1, 10.0, 15.9, text, "X", source_text=text)])
    np.savez(s.embeddings, **{"0": A + B, "1": A})
    return s


@pytest.fixture
def lib(tmp_path):
    lib = VoiceLibrary(tmp_path / "voices")
    for _ in range(5):
        lib.add("Dana", A)
        lib.add("Robin", B)
    return lib


def voice(start, end):  # Robin speaks from 3.0 to 6.0, Dana otherwise
    return B if 3.0 <= (start + end) / 2 <= 6.5 else A


def test_split_rewrites_lines_and_voiceprints_and_keeps_every_word(sess, lib):
    assert split_session(sess, lib, FakeEmbedder(voice)) == 1
    segs, embs = load_segments(sess.segments), load_embeddings(sess)
    assert [s.id for s in segs] == [0, 1, 2] and sorted(embs) == [0, 1, 2]
    assert " ".join(s.text for s in segs[:2]) == " ".join(f"w{i}" for i in range(12))
    assert embs[0] @ A > 0.9 and embs[1] @ B > 0.9 and np.array_equal(embs[2], A)
    assert segs[0].flags == [] and segs[1].flags == ["crosstalk"]  # only where it overlapped
    assert split_session(sess, lib, FakeEmbedder(voice)) == 0  # done once
    assert undo_split(sess) and len(load_segments(sess.segments)) == 2
    assert np.array_equal(load_embeddings(sess)[0], A + B) and not sess.done("split")


def test_checked_lines_and_answer_key_lines_stay_whole(sess, lib):
    segs = load_segments(sess.segments)
    segs[0].person, segs[0].flags = "Dana", ["crosstalk-confirmed:Dana,Robin"]
    save_json(sess.labeled_json, segs)
    assert split_session(sess, lib, FakeEmbedder(voice)) == 0
    undo_split(sess)
    sess.labeled_json.unlink()
    (sess.root / "gold.json").write_text(json.dumps(
        [{"start": 0.0, "end": 5.9, "person": "crosstalk", "role": "", "text": ""}]))
    assert split_session(sess, lib, FakeEmbedder(voice)) == 0


def test_nothing_happens_before_two_voices_are_known(sess, tmp_path):
    lib = VoiceLibrary(tmp_path / "few")
    lib.add("Dana", A)
    assert split_session(sess, lib, FakeEmbedder(voice)) == 0 and not sess.done("split")


def test_an_interrupted_split_starts_again_from_the_whole_lines(sess, lib, monkeypatch):
    import tablescribe.split as mod
    monkeypatch.setattr(mod, "save_json", lambda *a: (_ for _ in ()).throw(OSError("stopped")))
    with pytest.raises(OSError):
        split_session(sess, lib, FakeEmbedder(voice))
    monkeypatch.undo()
    e = FakeEmbedder(voice)
    assert split_session(sess, lib, e) == 1 and len(e.calls) == 1  # windows were saved
    assert len(load_segments(sess.segments)) == 3
