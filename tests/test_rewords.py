import json

import numpy as np
import pytest
import soundfile as sf

from tablescribe.archive import Session
from tablescribe.assemble import assemble
from tablescribe.models import Turn, Word, load_segments, load_words, save_json
from tablescribe.pipeline import load_embeddings
from tablescribe.rewords import bad_stretches, redo_words
from tablescribe.voices import VoiceLibrary
from tests.fakes import FakeEmbedder

A, B = np.eye(4)[0], np.eye(4)[1]


def talk(a, b, end="."):
    """A sentence of five words every three seconds from a to b."""
    return [Word(t + i * 0.5, t + i * 0.5 + 0.4, f"w{int(t)}{'abcde'[i]}" + (end if i == 4 else ""), 0.9)
            for t in np.arange(a, b, 3.0) for i in range(5)]


class Better:
    """Hears the same words, spelled `new...`, with punctuation."""

    def __init__(self, share=1.0):
        self.share, self.calls = share, []

    def transcribe_span(self, wav, start, end):
        self.calls.append((start, end))
        ws = [Word(w.start, w.end, "new" + w.text, 0.9) for w in talk(0, 240) if start <= w.start < end]
        return ws[:int(len(ws) * self.share)]


@pytest.fixture
def sess(tmp_path):
    s = Session(tmp_path / "s04")
    s.root.mkdir()
    sf.write(s.audio, np.zeros(16000 * 240, dtype="float32"), 16000)
    ws = talk(0, 60) + talk(60, 120, "") + talk(120, 240)  # the second minute lost its stops
    save_json(s.words, ws)
    save_json(s.diarization, [Turn(t, t + 2.5, "X") for t in np.arange(0, 240, 3.0)])
    segs = assemble(ws, [Turn(t, t + 2.5, "X") for t in np.arange(0, 240, 3.0)], max_gap=0.4)
    save_json(s.segments, segs)
    np.savez(s.embeddings, **{str(x.id): np.full(4, x.id, dtype=float) for x in segs})
    return s


@pytest.fixture
def lib(tmp_path):
    lib = VoiceLibrary(tmp_path / "voices")
    for _ in range(5):
        lib.add("Dana", A)
        lib.add("Robin", B)
    return lib


def e():
    return FakeEmbedder(lambda a, b: A)


def test_a_stretch_without_stops_or_in_title_case_is_found():
    assert bad_stretches(talk(0, 180)) == []
    assert bad_stretches(talk(0, 60) + talk(60, 120, "") + talk(120, 180)) == [(60, 120)]
    title = [Word(w.start, w.end, w.text.title(), 0.9) for w in talk(60, 120)]
    assert bad_stretches(talk(0, 60) + title) == [(60, 120)]
    assert bad_stretches(talk(0, 60, "") + talk(60, 120) + talk(120, 180, "")) == [(0, 180)]


def test_only_the_bad_lines_change(sess, lib):
    before, vecs = load_segments(sess.segments), load_embeddings(sess)
    got = redo_words(sess, lib, Better(), e())
    after, new_vecs = load_segments(sess.segments), load_embeddings(sess)
    assert (got.stretches, got.refused) == (1, 0) and got.old_lines == 20
    assert [s.id for s in after] == list(range(len(after)))
    assert [s.start for s in after] == sorted(s.start for s in after)
    was = {(s.start, s.text): s for s in before if not 60 <= s.start < 120}
    same = [s for s in after if not 60 <= s.start < 120]
    assert len(same) == len(was)
    for s in same:  # words, times and voiceprint
        assert np.array_equal(new_vecs[s.id], vecs[was[s.start, s.text].id])
    new = [s for s in after if 60 <= s.start < 120]
    assert all(w.startswith("new") for s in new for w in s.text.split())
    assert " ".join(w.text for w in load_words(sess.words)) == " ".join(s.text for s in after)
    assert bad_stretches(load_words(sess.words)) == []
    assert redo_words(sess, lib, Better(), e()).stretches == 0


def test_checked_and_answer_key_lines_inside_stay(sess, lib):
    segs = load_segments(sess.segments)
    a, b = [s for s in segs if 60 <= s.start < 120][3:5]
    a.person, a.confirmed = "Dana", True
    save_json(sess.labeled_json, segs)
    (sess.root / "gold.json").write_text(json.dumps(
        [{"start": b.start, "end": b.end, "person": "Dana", "role": "", "text": ""}]))
    got = redo_words(sess, lib, Better(), e())
    after = load_segments(sess.segments)
    for s in (a, b):
        assert [(x.end, x.text) for x in after if x.start == s.start] == [(s.end, s.text)]
        assert not [x for x in after if x.start < s.end and x.end > s.start and x.text != s.text]
    assert got.kept_checked == 2 and got.old_lines == 18


def test_a_redo_that_loses_speech_is_refused(sess, lib):
    before = sess.segments.read_bytes()
    got = redo_words(sess, lib, Better(share=0.6), e())
    assert (got.stretches, got.refused) == (1, 1)
    assert sess.segments.read_bytes() == before


def test_an_interrupted_redo_changes_nothing_and_continues(sess, lib):
    before = sess.segments.read_bytes()

    class Stops(FakeEmbedder):
        def embed(self, wav, spans):
            raise RuntimeError("laptop went to sleep")

    t = Better()
    with pytest.raises(RuntimeError):
        redo_words(sess, lib, t, Stops())
    assert sess.segments.read_bytes() == before
    n = len(t.calls)
    assert redo_words(sess, lib, t, e()).old_lines == 20 and len(t.calls) == n


def test_a_line_checked_while_the_redo_runs_is_kept(sess, lib):
    segs = load_segments(sess.segments)
    a = [s for s in segs if 60 <= s.start < 120][5]
    save_json(sess.labeled_json, segs)

    class Meanwhile(FakeEmbedder):
        def embed(self, wav, spans):
            a.person, a.confirmed = "Dana", True
            save_json(sess.labeled_json, segs)
            return super().embed(wav, spans)

    t = Better()
    got = redo_words(sess, lib, t, Meanwhile(lambda x, y: A))
    assert got.old_lines == 19 and len(t.calls) == 1
    assert [x.text for x in load_segments(sess.segments) if x.start == a.start] == [a.text]
