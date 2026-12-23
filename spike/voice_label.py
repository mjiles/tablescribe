"""Spike 2 (throwaway): play each clip and record who is speaking. Saves after every answer; rerun to continue."""
import json, sys, winsound
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "private" / "label"
CLIPS = OUT / "clips"
LABELS = OUT / "labels.json"

# The table's names live in private/label/people.json (gitignored), e.g. ["Robin", "Sam", ...].
_NAMES_FILE = OUT / "people.json"
_NAMES = json.loads(_NAMES_FILE.read_text()) if _NAMES_FILE.exists() else ["Robin", "Sam", "Eli", "Fay", "Jo", "Alex"]
# Order matters: keep the same order as the existing labels.json answers (key 2 = first name, ...).
# Keys 2-7 are names, 8 is "two people" and 0 is skip, so at most 6 names fit.
if len(_NAMES) > 6:
    raise SystemExit("people.json may hold at most 6 names (keys 2-7).")
PEOPLE = {"1": "DM", **{str(i + 2): n for i, n in enumerate(_NAMES)}, "8": "TWO", "0": "SKIP"}
MENU = ("  1 Me (DM)  " + "  ".join(f"{i + 2} {n}" for i, n in enumerate(_NAMES))
        + "\n  8 two people at once  0 not sure / skip\n  r replay   c replay with 3 s either side   q quit (progress is saved)")


def play(path):
    winsound.PlaySound(str(path), winsound.SND_FILENAME)


def main():
    meta = json.loads((OUT / "clips.json").read_text())
    labels = json.loads(LABELS.read_text()) if LABELS.exists() else {}
    todo = [m for m in meta if str(m["id"]) not in labels]
    print(f"\n{len(labels)} of {len(meta)} clips already labelled. {len(todo)} to go.\n")
    print(MENU)
    for n, m in enumerate(todo, len(labels) + 1):
        clip = CLIPS / f"{m['id']:02d}.wav"
        ctx = CLIPS / f"{m['id']:02d}-context.wav"
        print(f"\nClip {n} of {len(meta)} ({m['dur']} s)")
        play(clip)
        while True:
            ans = input("Who is speaking? ").strip().lower()
            if ans == "r":
                play(clip)
            elif ans == "c":
                play(ctx)
            elif ans == "q":
                print("Saved. Run the same command again to continue.")
                return
            elif ans in PEOPLE:
                labels[str(m["id"])] = PEOPLE[ans]
                LABELS.write_text(json.dumps(labels, indent=1))
                print(f"  -> {PEOPLE[ans]}")
                break
            else:
                print(MENU)
    print(f"\nAll {len(meta)} clips labelled. Thank you! Tell Claude you're done.")


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\nSaved. Run the same command again to continue.")
        sys.exit(0)
