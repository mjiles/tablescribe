"""Session folder layout: one file per stage, so a rerun skips finished stages."""
from __future__ import annotations

from pathlib import Path

# stage name -> file that exists only once the stage finished
_STAGE_FILES = {
    "audio": "audio.wav",  # written under a temp name and renamed, so never partial
    "words": "words.json",
    "diarization": "diarization.json",
    "segments": "segments.json",
    "embeddings": "embeddings.npz",
    "split": "split.json",  # lines cut at speaker changes; written last
    "matched": "matched.json",
    "labeled": "labeled.json",
}


class Session:
    def __init__(self, root: Path):
        self.root = Path(root)

    def _p(self, name: str) -> Path:
        return self.root / name

    audio = property(lambda s: s._p("audio.wav"))
    audio_tmp = property(lambda s: s._p("audio.tmp.wav"))
    chunks = property(lambda s: s._p("chunks"))
    diar_chunks = property(lambda s: s._p("diarization_chunks"))
    embed_parts = property(lambda s: s._p("embedding_parts"))
    split_parts = property(lambda s: s._p("split_parts"))
    split_marker = property(lambda s: s._p("split.json"))
    short = property(lambda s: s._p("short.npz"))  # voiceprints of lines under a second
    several = property(lambda s: s._p("several.json"))
    whole_segments = property(lambda s: s._p("segments.whole.json"))
    whole_embeddings = property(lambda s: s._p("embeddings.whole.npz"))
    words = property(lambda s: s._p("words.json"))
    diarization = property(lambda s: s._p("diarization.json"))
    embeddings = property(lambda s: s._p("embeddings.npz"))
    segments = property(lambda s: s._p("segments.json"))
    matched = property(lambda s: s._p("matched.json"))
    labeled_json = property(lambda s: s._p("labeled.json"))
    labeled_md = property(lambda s: s._p("labeled.md"))
    review = property(lambda s: s._p("review.json"))

    def done(self, stage: str) -> bool:
        return self._p(_STAGE_FILES[stage]).exists()
