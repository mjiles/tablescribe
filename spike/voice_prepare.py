"""Spike 2 (throwaway): pick short clips from the Task 1 excerpt and compute a voiceprint for each.

Writes private/label/clips/NN.wav (+ NN-context.wav with 3 s each side) and private/label/clips.json.
"""
import json, os, random
from pathlib import Path
import numpy as np
import soundfile as sf
import torch

ROOT = Path(__file__).resolve().parents[1]
P = ROOT / "private"
OUT = P / "label"
CLIPS = OUT / "clips"
EXCERPT_OFFSET_S = 30 * 60
N_TARGET = 48


def merged_turns(turns, gap=0.3):
    turns = sorted(turns, key=lambda t: t["start"])
    out = []
    for t in turns:
        if out and out[-1]["speaker"] == t["speaker"] and t["start"] - out[-1]["end"] <= gap:
            out[-1]["end"] = max(out[-1]["end"], t["end"])
        else:
            out.append(dict(t))
    return out


def overlaps_other(t, turns):
    return any(o is not t and o["speaker"] != t["speaker"] and o["start"] < t["end"] and o["end"] > t["start"] for o in turns)


def main():
    random.seed(13)
    audio, sr = sf.read(P / "spike-excerpt.wav", dtype="float32")
    raw = json.loads((P / "spike-diar-5-8.json").read_text())
    turns = merged_turns(raw)
    cands = [t for t in turns if 1.8 <= t["end"] - t["start"] <= 8.0 and not overlaps_other(t, turns)]
    # balance across the tool's own clusters and spread over time
    by_spk = {}
    for t in cands:
        by_spk.setdefault(t["speaker"], []).append(t)
    picked = []
    per = max(4, N_TARGET // max(1, len(by_spk)))
    for spk, ts in by_spk.items():
        ts.sort(key=lambda t: t["start"])
        step = max(1, len(ts) // per)
        picked += ts[::step][:per]
    rest = [t for t in cands if t not in picked]
    random.shuffle(rest)
    picked += rest[: max(0, N_TARGET - len(picked))]
    random.shuffle(picked)  # so the labeller doesn't hear the tool's grouping
    picked = picked[:N_TARGET]

    from pyannote.audio import Pipeline
    pipe = Pipeline.from_pretrained("pyannote/speaker-diarization-community-1", token=os.environ["HF_TOKEN"])
    emb_model = pipe._embedding

    CLIPS.mkdir(parents=True, exist_ok=True)
    meta = []
    for i, t in enumerate(picked, 1):
        a, b = int(t["start"] * sr), int(t["end"] * sr)
        seg = audio[a:b]
        ca, cb = max(0, a - 3 * sr), min(len(audio), b + 3 * sr)
        sf.write(CLIPS / f"{i:02d}.wav", seg, sr)
        sf.write(CLIPS / f"{i:02d}-context.wav", audio[ca:cb], sr)
        with torch.inference_mode():
            e = emb_model(torch.from_numpy(seg)[None, None, :])
        meta.append({
            "id": i, "start_s": EXCERPT_OFFSET_S + t["start"], "end_s": EXCERPT_OFFSET_S + t["end"],
            "dur": round(t["end"] - t["start"], 2), "tool_cluster": t["speaker"],
            "emb": np.asarray(e).reshape(-1).tolist(),
        })
        print(f"clip {i:02d} {meta[-1]['dur']}s", flush=True)
    (OUT / "clips.json").write_text(json.dumps(meta))
    print(f"wrote {len(meta)} clips from {len(by_spk)} tool clusters")


if __name__ == "__main__":
    main()
