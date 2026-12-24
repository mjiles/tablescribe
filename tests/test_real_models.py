"""Opt-in end-to-end run with the real models. Not part of the normal suite:
    pytest -m slow
Needs HF_TOKEN and TABLESCRIBE_TEST_CLIP (a ~60 s openly licensed multi-speaker
clip stored outside the repo)."""
import os
from pathlib import Path

import pytest

from tablescribe.archive import Session
from tablescribe.cli import default_deps
from tablescribe.config import TableConfig
from tablescribe.models import load_segments
from tablescribe.pipeline import Settings, run_session
from tablescribe.voices import VoiceLibrary

pytestmark = [
    pytest.mark.slow,
    pytest.mark.skipif(not (os.environ.get("HF_TOKEN") and os.environ.get("TABLESCRIBE_TEST_CLIP")),
                       reason="needs HF_TOKEN and TABLESCRIBE_TEST_CLIP"),
]


def test_real_pipeline_on_short_clip(tmp_path):
    cfg = TableConfig(kind="game", host="Dana", players={"Eli": "Orc"})
    t, d, e, *_ = default_deps(cfg)
    sess = Session(tmp_path / "s")
    run_session(Path(os.environ["TABLESCRIBE_TEST_CLIP"]), sess, cfg,
                VoiceLibrary(tmp_path / "v"), t, d, e, Settings())
    segs = load_segments(sess.matched)
    assert len({s.cluster for s in segs}) >= 2
    assert any(s.text.strip() for s in segs)
