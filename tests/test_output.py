import json

import numpy as np
import pytest

from tablescribe import pipeline
from tablescribe.archive import Session
from tablescribe.config import TableConfig
from tablescribe.models import Segment, load_segments, save_json
from tablescribe.output import to_json, to_markdown
from tablescribe.pipeline import finish_session
from tablescribe.voices import VoiceLibrary

CFG = TableConfig(kind="game", host="Dana", players={"Robin": "Thistle", "Sam": "Colm"})


def seg(i, t, person, role, text="hello there", flags=(), confirmed=False):
    return Segment(i, t, t + 2, text, "C", person=person, role=role, flags=list(flags),
                   confirmed=confirmed)


def test_markdown_formats():
    segs = [seg(0, 83.0, "Dana", "npc:Grimsby"), seg(1, 90, "Robin", "pc:Thistle"),
            seg(2, 95, "Sam", "ooc"), seg(3, 100, None, None, flags=["unknown-voice"]),
            seg(4, 4000 + 3665 - 4000, "Dana", "narration"),
            seg(5, 5025, "Dana", None, flags=["crosstalk"]),
            seg(6, 5030, "Robin", "ooc", flags=["unclear:Robin|Sam"]),
            seg(7, 5035, "Sam", "ooc", confirmed=True, flags=["crosstalk"])]
    lines = to_markdown(segs).splitlines()
    assert lines[0] == "[00:01:23] **Dana — as Grimsby:** hello there"
    assert lines[1] == "[00:01:30] **Robin — Thistle:** hello there"
    assert lines[2] == "[00:01:35] **Sam — out of character:** hello there"
    assert lines[3] == "[00:01:40] **Unknown voice:** hello there"
    assert lines[4] == "[01:01:05] **Dana — narration:** hello there"
    assert lines[5] == "[01:23:45] **Dana:** hello there _[crosstalk]_"
    assert lines[6] == ("[01:23:50] **Robin — out of character:** hello there "
                        "_[unclear: Robin or Sam]_")
    assert lines[7].endswith("hello there ✓") and "crosstalk" not in lines[7]


def test_json_roundtrips():
    segs = [seg(0, 1.0, "Dana", "narration")]
    data = json.loads(to_json(segs))
    assert data[0]["person"] == "Dana" and data[0]["role"] == "narration"


def _sess(tmp_path, n=6, edits=None):
    s = Session(tmp_path / "s")
    segs = [Segment(i, 3.0 * i, 3.0 * i + 2, f"line {i}", "C", person="Dana") for i in range(n)]
    for i, k in (edits or {}).items():
        for a, b in k.items():
            setattr(segs[i], a, b)
    save_json(s.matched, segs)
    return s


class Runner:
    def __init__(self, fail_after=None):
        self.prompts = []
        self.fail_after = fail_after

    def __call__(self, prompt):
        if "LINES:\n" not in prompt:
            return "[]"  # who was there, shared lines, open lines
        if self.fail_after is not None and len(self.prompts) >= self.fail_after:
            self.prompts.append(prompt)
            raise RuntimeError("laptop slept")
        self.prompts.append(prompt)
        lines = prompt.split("LINES:\n")[1].strip().splitlines()
        out = []
        for ln in lines:
            i, _, text = [p.strip() for p in ln.split("|", 2)]
            out.append({"id": int(i), "role": "narration", "text": text})
        return json.dumps(out)


def test_finish_writes_outputs_and_keeps_person_and_confirmed(tmp_path, monkeypatch):
    s = _sess(tmp_path, edits={1: {"confirmed": True, "person": "Robin", "role": "ooc"}})
    p = finish_session(s, CFG, VoiceLibrary(tmp_path / "v"), Runner())
    assert p == s.labeled_md and s.labeled_md.exists() and s.labeled_json.exists()
    out = load_segments(s.labeled_json)
    assert [x.person for x in out] == ["Dana", "Robin"] + ["Dana"] * 4
    assert out[1].confirmed and out[1].role == "ooc"
    assert out[0].role == "narration"
    md = s.labeled_md.read_text(encoding="utf-8")
    assert "wav" not in md and "line 0" in md and "hf_" not in md


def test_finish_resumes_without_resending_done_batches(tmp_path, monkeypatch):
    import tablescribe.pipeline as pl
    monkeypatch.setattr(pl, "ROLE_BATCH", 2)
    s = _sess(tmp_path, n=6)
    r1 = Runner(fail_after=1)
    with pytest.warns(UserWarning):
        finish_session(s, CFG, VoiceLibrary(tmp_path / "v"), r1)
    mid = load_segments(s.labeled_json)
    assert [x.role for x in mid[:2]] == ["narration"] * 2
    assert all("unclear-role" in x.flags for x in mid[2:])
    r2 = Runner()
    finish_session(s, CFG, VoiceLibrary(tmp_path / "v"), r2)
    ids = [ln.split("|")[0].strip() for pr in r2.prompts
           for ln in pr.split("LINES:\n")[1].strip().splitlines()]
    assert ids == ["2", "3", "4", "5"]
    final = load_segments(s.labeled_json)
    assert all(x.role == "narration" and "unclear-role" not in x.flags for x in final)


def test_finish_without_claude_keeps_person_labels(tmp_path, monkeypatch):
    import tablescribe.roles as roles
    monkeypatch.setattr(roles, "claude_available", lambda: False)
    s = _sess(tmp_path, n=2)
    with pytest.warns(UserWarning):
        finish_session(s, CFG, VoiceLibrary(tmp_path / "v"), None)
    assert "**Dana:** line 0" in s.labeled_md.read_text(encoding="utf-8")


def test_guest_line_renders_as_guest():
    s = seg(0, 10, None, None, flags=["guest-confirmed"])
    assert to_markdown([s]).strip() == "[00:00:10] **Guest:** hello there"


def test_crosstalk_confirmed_shows_every_speaker():
    s = seg(0, 10, "Robin", None, flags=["crosstalk-confirmed:Robin,Sam"])
    assert to_markdown([s]).strip() == \
        "[00:00:10] **Robin:** hello there _[crosstalk: Robin, Sam]_"
