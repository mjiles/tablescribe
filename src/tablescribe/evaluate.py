"""Score a session's labeled output against hand-labelled gold lines.

Scoring is per predicted segment (each segment counts once, regardless of its
duration). A segment is scored against the gold line it overlaps most in time;
segments overlapping no gold line are not scored, and neither are segments whose
gold line is "?" (the labeler could not tell either).

Lines answered in review are human answers, never "unclear": a crosstalk-confirmed
line is correct when the gold person is "crosstalk" or one of the people named in
the answer, otherwise wrong; a guest-confirmed line is correct when the gold
person is "guest", otherwise wrong. A line called "several" by the software is correct
when the gold person is "crosstalk", otherwise wrong.
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path

from tablescribe.models import Segment


@dataclass
class GoldLine:
    start: float
    end: float
    person: str
    role: str  # "" when unknown
    text: str


@dataclass
class Metrics:
    person_accuracy: float  # correct / all scored (unclear counts as not correct)
    role_accuracy: float    # correct roles / scored segments that have a gold role
    wrong_rate: float       # confidently labelled but wrong / all scored
    unclear_rate: float     # unclear / all scored
    name_fixes: int         # glossary names in gold text also present in predicted text


def load_gold(path: Path) -> list[GoldLine]:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    return [GoldLine(**d) for d in data]


def answer_key_ids(root: Path, segments: list[Segment]) -> set[int]:
    """Lines inside a session's answer key (gold.json, or the stretch chosen for one).
    They must never teach the voice library, or `eval` would score itself."""
    path, plan = Path(root) / "gold.json", Path(root) / "gold-plan.json"
    spans = [(g.start, g.end) for g in load_gold(path)] if path.exists() else []
    if plan.exists():
        d = json.loads(plan.read_text(encoding="utf-8"))
        spans.append((d["start"], d["end"]))
    if not spans:
        return set()
    return {s.id for s in segments if any(min(s.end, b) > max(s.start, a) for a, b in spans)}


def gold_from_review(review_json_path: Path) -> list[GoldLine]:
    """One name -> that person; several names -> "crosstalk"; role is unknown ("")."""
    out = []
    for e in json.loads(Path(review_json_path).read_text(encoding="utf-8")):
        names = e["names"]
        person = names[0] if len(names) == 1 else "crosstalk"
        out.append(GoldLine(e["start"], e["end"], person, "", e["text"]))
    return out


def _human_answer(s: Segment) -> set[str] | None:
    """Gold persons (casefolded) a review answer on this line agrees with, or None."""
    for f in s.flags:
        if f.startswith("crosstalk-confirmed:"):
            return {"crosstalk"} | {n.casefold() for n in f.split(":", 1)[1].split(",")}
        if f == "guest-confirmed":
            return {"guest"}
    return None


def _is_unclear(s: Segment) -> bool:
    if s.person is None:
        return True
    return any(f == "unknown-voice" or f == "crosstalk"
               or (f.startswith("unclear") and f != "unclear-role")
               for f in s.flags)


def _overlap(s: Segment, g: GoldLine) -> float:
    return min(s.end, g.end) - max(s.start, g.start)


def _count(name: str, text: str) -> int:
    return len(re.findall(rf"(?<!\w){re.escape(name)}(?!\w)", text))


def score(pred: list[Segment], gold: list[GoldLine],
          glossary: list[str] | None = None) -> Metrics:
    scored = correct = wrong = unclear = 0
    role_scored = role_correct = fixes = 0
    for s in pred:
        best, best_ov = None, 0.0
        for g in gold:
            ov = _overlap(s, g)
            if ov > best_ov:
                best, best_ov = g, ov
        if best is None or best.person == "?":
            continue
        scored += 1
        agrees = _human_answer(s)
        if agrees is not None:
            if best.person.casefold() in agrees:
                correct += 1
            else:
                wrong += 1
        elif "several" in s.flags:
            if best.person == "crosstalk":
                correct += 1
            else:
                wrong += 1
        elif _is_unclear(s):
            unclear += 1
        elif (s.person or "").casefold() == best.person.casefold():
            correct += 1
        else:
            wrong += 1
        if best.role:
            role_scored += 1
            if (s.role or "").casefold() == best.role.casefold():
                role_correct += 1
        for name in glossary or []:
            fixes += min(_count(name, best.text), _count(name, s.text))
    div = scored or 1
    return Metrics(correct / div, role_correct / (role_scored or 1),
                   wrong / div, unclear / div, fixes)
