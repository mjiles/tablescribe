import importlib
from pathlib import Path


def test_importing_diarize_turns_off_telemetry(monkeypatch):
    monkeypatch.delenv("PYANNOTE_METRICS_ENABLED", raising=False)
    monkeypatch.delenv("HF_HUB_DISABLE_TELEMETRY", raising=False)
    import tablescribe.diarize as diarize
    importlib.reload(diarize)
    import os
    assert os.environ["PYANNOTE_METRICS_ENABLED"] == "false"
    assert os.environ["HF_HUB_DISABLE_TELEMETRY"] == "1"


# ---- I1: chunked, resumable diarization ----

import json

import pytest

from tablescribe.diarize import diarize
from tablescribe.models import Turn
from tests.fakes import FakeDiarizer, FlakyDiarizer

# 3 chunks of 900 s with 5 s overlap: [0, 900], [895, 1795], [1790, 2000]; cuts 897.5, 1792.5
DUR = 2000.0


def _turns():
    return [Turn(10, 20, "A"), Turn(896, 899, "A"), Turn(880, 905, "B"),
            Turn(1000, 1010, "A"), Turn(1900, 1950, "A")]


def test_crash_mid_chunk_resumes_from_last_finished_chunk(tmp_path):
    d = FlakyDiarizer(_turns(), fail_on=3)
    with pytest.raises(RuntimeError):
        diarize(Path("x.wav"), DUR, tmp_path / "dc", d)
    assert sorted(p.name for p in (tmp_path / "dc").glob("*.json")) == ["000.json", "001.json"]
    d.calls.clear()
    out = diarize(Path("x.wav"), DUR, tmp_path / "dc", d)
    assert d.calls == [(1790.0, 2000.0)]  # only the unfinished chunk
    assert any(t.start == 1900 for t in out)


def test_no_duplicate_turns_across_chunk_boundary(tmp_path):
    out = diarize(Path("x.wav"), DUR, tmp_path / "dc", FakeDiarizer(_turns()))
    total = sum(t.end - t.start for t in out)
    assert total == pytest.approx(sum(t.end - t.start for t in _turns()))
    b = sorted((t for t in out if t.start < 910 and t.end > 870), key=lambda t: t.start)
    # B (880-905) is cut at 897.5 into one piece per chunk, never two copies
    bs = [t for t in b if t.cluster.endswith(":B")]
    assert [(t.start, t.end) for t in bs] == [(880, 897.5), (897.5, 905)]


def test_cluster_labels_are_unique_per_chunk(tmp_path):
    out = diarize(Path("x.wav"), DUR, tmp_path / "dc", FakeDiarizer(_turns()))
    a0 = {t.cluster for t in out if t.cluster.endswith(":A") and t.end <= 897.5}
    a1 = {t.cluster for t in out if t.cluster.endswith(":A") and 897.5 <= t.start < 1792.5}
    assert len(a0) == 1 and len(a1) == 1 and a0 != a1
    saved = json.loads((tmp_path / "dc" / "000.json").read_text())
    assert all(t["cluster"].startswith("000:") for t in saved)
