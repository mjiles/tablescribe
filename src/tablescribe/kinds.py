"""The kinds of group tablescribe can listen to: the words on the page, and what Claude
is told it is reading. Only a tabletop game has roles (narrator, characters, table talk)."""
from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(frozen=True)
class Kind:
    id: str
    name: str
    one: str                    # what a recording is called
    many: str
    host: str                   # what the person running it is called; "" if nobody does
    setting: str                # for prompts: "one ... "
    keep: str                   # what a summary should remember
    parts: dict[str, str] = field(default_factory=dict)  # the brief's sections and headings
    overview: str = "Overview"
    game: bool = False


_PARTS = {"promises": "Still to do", "decisions": "Decided", "questions": "Open questions",
          "characters": "People"}

KINDS = {k.id: k for k in (
    Kind("conversation", "Conversation", "Recording", "Recordings", "", "conversation",
         "plans, promises, news and opinions", _PARTS),
    Kind("meeting", "Meeting", "Meeting", "Meetings", "Host", "work meeting",
         "decisions, tasks and who took them, dates, risks and disagreements", _PARTS),
    Kind("interview", "Interview", "Interview", "Interviews", "Interviewer", "interview",
         "the questions asked, the answers, examples given and claims made",
         {**_PARTS, "promises": "To follow up", "decisions": "Main answers"}),
    Kind("game", "Tabletop game", "Session", "Sessions", "DM",
         "session of a tabletop role-playing game",
         "a decision, promise, threat, reveal, clue, or who took or gave something",
         {"promises": "Open promises", "questions": "Open questions", "characters": "Characters",
          "npcs": "What NPCs have told them"}, "For the DM", True),
)}
