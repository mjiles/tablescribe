import tomllib
from pathlib import Path


def test_pyannote_pinned_below_5():
    """diarize.py uses the pipeline's private `_embedding`; a major upgrade may drop it."""
    deps = tomllib.loads(Path("pyproject.toml").read_text())["project"]["dependencies"]
    spec = next(d for d in deps if d.startswith("pyannote-audio"))
    assert ">=4" in spec and "<5" in spec
