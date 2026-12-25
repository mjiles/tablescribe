"""labeled.md (text only) and labeled.json."""
from __future__ import annotations

import json
from dataclasses import asdict

from tablescribe.models import Segment


def _stamp(t: float) -> str:
    t = int(t)
    return f"[{t // 3600:02d}:{t % 3600 // 60:02d}:{t % 60:02d}]"


def _speaker(s: Segment) -> str:
    if s.person is None:
        return "Guest" if "guest-confirmed" in s.flags else "Unknown voice"
    r = s.role or ""
    if r.startswith("npc:"):
        return f"{s.person} — as {r[4:]}"
    if r.startswith("pc:"):
        return f"{s.person} — {r[3:]}"
    if r == "ooc":
        return f"{s.person} — out of character"
    if r == "narration":
        return f"{s.person} — narration"
    return s.person


def _flag_text(flag: str) -> str | None:
    if flag == "several":
        return "[several people]"
    if flag == "crosstalk":
        return "[crosstalk]"
    if flag.startswith("crosstalk-confirmed:"):  # review answer: everyone who spoke
        return "[crosstalk: " + ", ".join(flag.split(":", 1)[1].split(",")) + "]"
    if flag.startswith("unclear:"):
        return "[unclear: " + flag[len("unclear:"):].replace("|", " or ") + "]"
    if flag == "unclear-role":
        return "[unclear role]"
    if flag.startswith("from-words"):
        return "[from the conversation]"
    if flag == "inferred-short":
        return "[voice inferred]"
    return None  # unknown-voice is already shown as "Unknown voice"


def to_markdown(segments: list[Segment]) -> str:
    lines = []
    for s in segments:
        line = f"{_stamp(s.start)} **{_speaker(s)}:** {s.text}"
        if s.confirmed:
            line += " ✓"
        else:
            tags = [t for t in map(_flag_text, s.flags) if t]
            if tags:
                line += " " + " ".join(f"_{t}_" for t in tags)
        lines.append(line)
    return "\n".join(lines) + ("\n" if lines else "")


def to_json(segments: list[Segment]) -> str:
    return json.dumps([asdict(s) for s in segments], indent=2, ensure_ascii=False)
