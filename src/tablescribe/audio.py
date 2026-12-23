"""Audio helpers: convert to 16 kHz mono wav, clip bounds, read and play clips."""
from __future__ import annotations

import subprocess
from pathlib import Path

import numpy as np
import soundfile as sf

SAMPLE_RATE = 16000


def to_wav(src: Path, dst: Path) -> float:
    """Convert any audio file to 16 kHz mono wav with the bundled ffmpeg; return duration (s)."""
    import imageio_ffmpeg

    dst = Path(dst)
    dst.parent.mkdir(parents=True, exist_ok=True)
    cmd = [imageio_ffmpeg.get_ffmpeg_exe(), "-y", "-loglevel", "error", "-i", str(src),
           "-ac", "1", "-ar", str(SAMPLE_RATE), str(dst)]
    subprocess.run(cmd, check=True)
    info = sf.info(dst)
    return info.frames / info.samplerate


def clip_bounds(start: float, end: float, pad: float, duration: float) -> tuple[float, float]:
    return max(0.0, start - pad), min(duration, end + pad)


def read_clip(wav: Path, start: float, end: float) -> tuple[np.ndarray, int]:
    info = sf.info(wav)
    sr = info.samplerate
    first = max(0, int(round(start * sr)))
    last = min(info.frames, int(round(end * sr)))
    samples, _ = sf.read(wav, start=first, frames=max(0, last - first), dtype="float32")
    return samples, sr


def play(samples: np.ndarray, sr: int) -> None:
    import sounddevice as sd

    sd.play(samples, sr)
    sd.wait()
