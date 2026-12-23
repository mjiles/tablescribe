"""Throwaway feasibility spike: time faster-whisper + pyannote on an excerpt.

Usage: python spike/spike.py <m4a> --offset-min 30 --minutes 20 --model small
Outputs go under private/ (ignored by git). Needs HF_TOKEN in the environment.
"""
import argparse, json, os, subprocess, threading, time
from pathlib import Path
import numpy as np
import psutil

PRIV = Path("private")


class Stage:
    """Context manager: wall time + peak RSS (sampled) for a stage."""
    def __init__(self, name, log):
        self.name, self.log = name, log
    def __enter__(self):
        self.proc = psutil.Process()
        self.peak = self.proc.memory_info().rss
        self.stop = False
        def poll():
            while not self.stop:
                self.peak = max(self.peak, self.proc.memory_info().rss)
                time.sleep(0.25)
        self.t = threading.Thread(target=poll, daemon=True); self.t.start()
        self.t0 = time.time(); return self
    def __exit__(self, *a):
        self.stop = True; self.t.join()
        wall = time.time() - self.t0
        rec = {"stage": self.name, "wall_s": round(wall, 1), "peak_rss_gb": round(self.peak / 2**30, 2)}
        print("STAGE", json.dumps(rec), flush=True)
        self.log.append(rec)


def convert(src, wav, offset_min, minutes):
    import imageio_ffmpeg
    exe = imageio_ffmpeg.get_ffmpeg_exe()
    subprocess.run([exe, "-y", "-ss", str(offset_min * 60), "-t", str(minutes * 60), "-i", src,
                    "-ac", "1", "-ar", "16000", str(wav)], check=True, capture_output=True)


def transcribe(wav, model_name, out):
    from faster_whisper import WhisperModel
    model = WhisperModel(model_name, device="cpu", compute_type="int8")
    segs, info = model.transcribe(str(wav), word_timestamps=True, vad_filter=True, language="en")
    words = []
    for s in segs:
        for w in s.words or []:
            words.append({"start": w.start, "end": w.end, "word": w.word})
        print(f"  whisper at {s.end:.0f}s", flush=True)
    out.write_text(json.dumps(words))
    return words


def diarize(wav, tag, min_s, max_s):
    import soundfile as sf, torch
    from pyannote.audio import Pipeline
    pipe = Pipeline.from_pretrained("pyannote/speaker-diarization-community-1", token=os.environ["HF_TOKEN"])
    data, sr = sf.read(str(wav), dtype="float32")
    wf = torch.from_numpy(data).unsqueeze(0)
    kw = {}
    if min_s: kw["min_speakers"] = min_s
    if max_s: kw["max_speakers"] = max_s
    res = pipe({"waveform": wf, "sample_rate": sr}, **kw)
    ann = getattr(res, "exclusive_speaker_diarization", None) or res.speaker_diarization
    turns = [{"start": t.start, "end": t.end, "speaker": spk} for t, _, spk in ann.itertracks(yield_label=True)]
    (PRIV / f"spike-diar-{tag}.json").write_text(json.dumps(turns))
    emb = getattr(res, "speaker_embeddings", None)
    if emb is not None:
        np.save(PRIV / f"spike-emb-{tag}.npy", emb)
    return turns, emb


def assemble(words, turns):
    """Assign each word to the turn containing its midpoint; group consecutive same-speaker words."""
    lines, cur = [], None
    for w in words:
        mid = (w["start"] + w["end"]) / 2
        spk = next((t["speaker"] for t in turns if t["start"] <= mid <= t["end"]), None)
        if spk is None:  # fall back to nearest turn within 1.5 s, else unknown
            near = min(turns, key=lambda t: min(abs(t["start"] - mid), abs(t["end"] - mid)))
            d = min(abs(near["start"] - mid), abs(near["end"] - mid))
            spk = near["speaker"] if d <= 1.5 else "?"
        if cur and cur["spk"] == spk and w["start"] - cur["end"] < 2.0:
            cur["text"] += w["word"]; cur["end"] = w["end"]
        else:
            cur = {"spk": spk, "start": w["start"], "end": w["end"], "text": w["word"]}; lines.append(cur)
    return lines


def write_md(lines, path, offset_s):
    with open(path, "w", encoding="utf-8") as f:
        for l in lines:
            t = l["start"] + offset_s
            f.write(f"[{int(t//3600)}:{int(t%3600//60):02d}:{int(t%60):02d}] {l['spk']}: {l['text'].strip()}\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("m4a"); ap.add_argument("--minutes", type=float, default=20)
    ap.add_argument("--offset-min", type=float, default=0)
    ap.add_argument("--model", default="small")
    ap.add_argument("--diar", default="none", help="comma list of: none,5-8,off (off = skip diarization)")
    ap.add_argument("--skip-whisper", action="store_true")
    ap.add_argument("--reuse-diar", action="store_true", help="re-assemble from saved spike-diar-*.json")
    a = ap.parse_args()
    PRIV.mkdir(exist_ok=True)
    wav = PRIV / "spike-excerpt.wav"; log = []
    if not wav.exists():
        with Stage("convert", log): convert(a.m4a, wav, a.offset_min, a.minutes)
    wpath = PRIV / f"spike-words-{a.model}.json"
    if not a.skip_whisper:
        with Stage(f"transcribe-{a.model}", log): words = transcribe(wav, a.model, wpath)
    else:
        words = json.loads(wpath.read_text())
    for setting in [s for s in a.diar.split(",") if s != "off"]:
        mn, mx = (None, None) if setting == "none" else map(int, setting.split("-"))
        if a.reuse_diar:
            turns = json.loads((PRIV / f"spike-diar-{setting}.json").read_text())
        else:
            with Stage(f"diarize-{setting}", log): turns, _ = diarize(wav, setting, mn, mx)
        print(f"SPEAKERS {setting}: {len({t['speaker'] for t in turns})}", flush=True)
        write_md(assemble(words, turns), PRIV / f"spike-out-{a.model}-{setting}.md", a.offset_min * 60)
    with open(PRIV / "spike-timings.jsonl", "a") as f:
        for r in log: f.write(json.dumps({**r, "model": a.model, "minutes": a.minutes}) + "\n")


if __name__ == "__main__":
    main()
