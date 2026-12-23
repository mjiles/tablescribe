"""Spike 2 (throwaway): how often does 'closest named voice' pick the right person?

Leave-one-out: each clip is matched against the average voiceprint of every person's OTHER clips.
Also reports how mixed the tool's own groups (clusters) were, for comparison.
"""
import json
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np

OUT = Path(__file__).resolve().parents[1] / "private" / "label"


def norm(v):
    v = np.asarray(v, dtype=float)
    return v / (np.linalg.norm(v) + 1e-9)


def main(margin=0.05, threshold=0.3):
    meta = {str(m["id"]): m for m in json.loads((OUT / "clips.json").read_text())}
    labels = json.loads((OUT / "labels.json").read_text())
    usable = {k: v for k, v in labels.items() if v not in ("TWO", "SKIP")}
    by_person = defaultdict(list)
    for k, p in usable.items():
        by_person[p].append(k)
    print(f"Labelled {len(labels)}; usable single-speaker {len(usable)}; skipped {list(labels.values()).count('SKIP')}; overlap {list(labels.values()).count('TWO')}")
    print("Clips per person:", dict(Counter(usable.values())))

    right = confident_right = confident = unknown = 0
    confusion = Counter()
    rows = []
    for k, truth in usable.items():
        q = norm(meta[k]["emb"])
        scores = {}
        for p, ks in by_person.items():
            others = [norm(meta[o]["emb"]) for o in ks if o != k]
            if others:
                scores[p] = float(q @ norm(np.mean(others, axis=0)))
        ranked = sorted(scores.items(), key=lambda kv: -kv[1])
        best, s1 = ranked[0]
        s2 = ranked[1][1] if len(ranked) > 1 else -1
        right += best == truth
        confusion[(truth, best)] += 1
        if s1 < threshold:
            unknown += 1
        elif s1 - s2 >= margin:
            confident += 1
            confident_right += best == truth
        rows.append((k, truth, best, round(s1, 2), round(s1 - s2, 2), meta[k]["dur"]))

    n = len(usable)
    print(f"\nClosest-voice accuracy: {right}/{n} = {right / n:.0%}")
    print(f"Confident (margin >= {margin}, score >= {threshold}): {confident}/{n}; right when confident: {confident_right}/{max(confident,1)} = {confident_right / max(confident, 1):.0%}")
    print(f"Would be 'unknown' (score < {threshold}): {unknown}")
    print("\nMistakes (truth -> guess: count):")
    for (t, g), c in sorted(confusion.items()):
        if t != g:
            print(f"  {t} -> {g}: {c}")

    print("\nThe tool's own groups vs. your labels (how mixed each group was):")
    groups = defaultdict(Counter)
    for k, p in usable.items():
        groups[meta[k]["tool_cluster"]][p] += 1
    for g, c in sorted(groups.items()):
        print(f"  {g}: {dict(c)}")
    (OUT / "eval-rows.json").write_text(json.dumps(rows, indent=1))


if __name__ == "__main__":
    main()
