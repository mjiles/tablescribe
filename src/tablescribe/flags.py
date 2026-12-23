"""Collect the moments worth a listen, story lines first."""
from __future__ import annotations

from dataclasses import dataclass

from tablescribe.models import Segment


@dataclass
class Flag:
    segment_id: int
    kind: str
    priority: int  # 0 = story line (narration/npc/pc), 1 = everything else


GUEST = "guest-confirmed"  # review answer: someone not at the table


def is_reviewed(seg: Segment) -> bool:
    """A human answered this line in review: confirmed, crosstalk or guest."""
    return seg.confirmed or any(f.startswith("crosstalk-confirmed") or f == GUEST
                                for f in seg.flags)


def is_story(seg: Segment) -> bool:
    r = seg.role or ""
    return r == "narration" or r.startswith(("npc:", "pc:"))


def collect_flags(segments: list[Segment]) -> list[Flag]:
    """One Flag per flag string on each segment the user has not confirmed."""
    return [Flag(s.id, kind, 0 if is_story(s) else 1)
            for s in segments if not s.confirmed for kind in s.flags]


def order_flags(flags: list[Flag], segments: list[Segment]) -> list[Flag]:
    """Story lines before out-of-character talk, then by time in the recording."""
    by_id = {s.id: s for s in segments}
    return sorted(flags, key=lambda f: (0 if is_story(by_id[f.segment_id]) else 1,
                                        by_id[f.segment_id].start, f.segment_id))
