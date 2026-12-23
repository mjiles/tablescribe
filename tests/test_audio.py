import numpy as np
import soundfile as sf
from tablescribe.audio import clip_bounds, read_clip, to_wav


def test_clip_bounds_pads_and_clamps():
    assert clip_bounds(10.0, 12.0, 3.0, 100.0) == (7.0, 15.0)
    assert clip_bounds(1.0, 2.0, 3.0, 100.0) == (0.0, 5.0)
    assert clip_bounds(98.0, 99.5, 3.0, 100.0) == (95.0, 100.0)


def _sine(path, sr, secs):
    t = np.arange(int(sr * secs)) / sr
    sf.write(path, (0.3 * np.sin(2 * np.pi * 440 * t)).astype("float32"), sr)


def test_to_wav_converts_to_16k_mono(tmp_path):
    src, dst = tmp_path / "in.wav", tmp_path / "out.wav"
    _sine(src, 44100, 1.0)
    dur = to_wav(src, dst)
    info = sf.info(dst)
    assert info.samplerate == 16000 and info.channels == 1
    assert abs(dur - 1.0) < 0.05


def test_read_clip_returns_requested_span(tmp_path):
    wav = tmp_path / "a.wav"
    _sine(wav, 16000, 2.0)
    samples, sr = read_clip(wav, 0.5, 1.5)
    assert sr == 16000 and len(samples) == 16000
