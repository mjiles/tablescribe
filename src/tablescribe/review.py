"""Listen-and-correct review: hear each flagged moment, say who spoke and what."""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field, replace
from typing import Callable

import numpy as np
import soundfile as sf

from tablescribe.archive import Session
from tablescribe.audio import clip_bounds, read_clip
from tablescribe.config import TableConfig
from tablescribe.flags import GUEST, collect_flags, is_reviewed, order_flags
from tablescribe.models import Segment, save_json
from tablescribe.naming import IO
from tablescribe.output import to_markdown
from tablescribe.voices import VoiceLibrary

LINE_PAD_S = 0.2   # played by default: line timings can clip the edge of a word
MIN_TEACH_S = 1.0  # same minimum as embed_segments: shorter clips make poor voiceprints


@dataclass
class ReviewResult:
    done: int
    remaining: int


@dataclass
class ReviewEntry:
    segment_id: int
    start: float
    end: float
    names: list[str]
    text: str


@dataclass
class _Answer:
    """What one answer changed, so going back and answering again can undo it."""
    before: Segment
    entry: dict | None  # None when only the role was set
    taught: tuple[str, np.ndarray] | None = None
    # From an earlier sitting's answer to this line, put back if this one is undone:
    replaced: list[dict] = field(default_factory=list)
    untaught: tuple[str, np.ndarray] | None = None
    role: str | None = None  # set by hand, kept if the speaker is confirmed afterwards


def ask_or_replay(io: IO, prompt: str, keys: dict[str, Callable[[], None]]) -> str:
    """Ask until the answer is not a playback key (such as "r"), so the clip can
    be heard again at any question and a key is never saved as an answer."""
    while True:
        ans = io.ask(prompt).strip()
        action = keys.get(ans.lower())
        if action is None:
            return ans
        action()


def _parse_names(ans: str, members: list[str]) -> list[str] | None:
    """Names or menu numbers, comma-separated; None if any is unknown."""
    out: list[str] = []
    for tok in (t.strip() for t in ans.split(",")):
        if tok.isdigit() and 1 <= int(tok) <= len(members):
            name = members[int(tok) - 1]
        else:
            name = next((m for m in members if m.lower() == tok.lower()), None)
        if name is None:
            return None
        if name not in out:
            out.append(name)
    return out or None


def _persist(session: Session, segments: list[Segment], entries: list[dict]) -> None:
    session.review.parent.mkdir(parents=True, exist_ok=True)
    tmp = session.review.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(entries, indent=2, ensure_ascii=False), encoding="utf-8")
    tmp.replace(session.review)
    save_json(session.labeled_json, segments)
    md = session.labeled_md.with_suffix(".md.tmp")
    md.write_text(to_markdown(segments), encoding="utf-8")
    md.replace(session.labeled_md)


def _warm_up(embed: Callable[[np.ndarray, int], np.ndarray], io: IO) -> None:
    """Load the voice model before the first question, not in the middle of an answer."""
    io.say("Loading the voice model (this can take a minute or two)...")
    try:
        embed(np.random.default_rng(0).normal(0, 0.01, 32000).astype("float32"), 16000)
    except Exception as e:  # reviewing still works; answers just teach no voices
        io.say(f"(Voice model did not load: {type(e).__name__}. Answers will still be saved.)")
    io.discard_typed()


def _teach(session: Session, seg: Segment, person: str, lib: VoiceLibrary,
           embed: Callable[[np.ndarray, int], np.ndarray], io: IO) -> np.ndarray | None:
    """Add this line's voiceprint to the shared library, but only a usable one:
    long enough (like the per-segment voiceprints) and finite. A failure here
    never loses the answer; the line stays confirmed. Returns what was added."""
    if seg.end - seg.start < MIN_TEACH_S:
        io.say(f"(Line too short to learn {person}'s voice from; answer saved.)")
        return None
    try:
        samples, sr = read_clip(session.audio, seg.start, seg.end)
        vec = np.asarray(embed(samples, sr), dtype=float)
    except Exception as e:  # a model error must not lose the answer
        io.say(f"(Voice not learned: {type(e).__name__}; answer saved.)")
        return None
    if vec.size == 0 or not np.all(np.isfinite(vec)):
        io.say("(Voice not learned: the voiceprint was not usable; answer saved.)")
        return None
    lib.add(person, vec)
    return vec


class Reviewer:
    """Saves answers and can undo them: the rules shared by the console review and
    the browser page.

    `teach(seg, person)` adds the line's voiceprint to the library and returns it,
    or None if it was not usable. `stored(seg)` is the voiceprint such a line would
    have taught in an earlier sitting; it is taken back when the answer changes."""

    def __init__(self, session: Session, segments: list[Segment], lib: VoiceLibrary,
                 teach: Callable[[Segment, str], np.ndarray | None],
                 stored: Callable[[Segment], np.ndarray | None] = lambda seg: None):
        self.session, self.segments, self.lib = session, segments, lib
        self.teach, self.stored = teach, stored
        self.entries: list[dict] = (json.loads(session.review.read_text(encoding="utf-8"))
                                    if session.review.exists() else [])
        self.answers: dict[int, _Answer] = {}  # by segment id, this sitting only

    def _revert(self, seg: Segment) -> bool:
        old = self.answers.pop(seg.id, None)
        if old is None:
            return False
        vars(seg).update(vars(old.before))
        self.entries[:] = [e for e in self.entries if e is not old.entry] + old.replaced
        if old.taught:
            self.lib.remove(*old.taught)
        if old.untaught:
            self.lib.add(*old.untaught)
        return True

    def undo(self, seg: Segment) -> bool:
        """Put a line back as it was before this sitting; False if not answered in it."""
        if not self._revert(seg):
            return False
        _persist(self.session, self.segments, self.entries)
        return True

    def record(self, seg: Segment, names: list[str], said: str) -> None:
        """Save an answer (no names = guest), first undoing this line's earlier one."""
        text = said or seg.text
        earlier = self.answers.get(seg.id)
        by_hand = (seg.person, earlier.role) if earlier and earlier.role else None
        self._revert(seg)
        before = replace(seg, flags=list(seg.flags))
        replaced = ([e for e in self.entries if e.get("segment_id") == seg.id]
                    if is_reviewed(seg) else [])
        self.entries[:] = [e for e in self.entries if not any(e is r for r in replaced)]
        untaught = None
        if seg.confirmed and seg.person and (vec := self.stored(seg)) is not None \
                and self.lib.remove(seg.person, vec):
            untaught = (seg.person, vec)
        taught = None
        seg.text = text
        if not names:
            # Someone not at the table: no name, nothing taught, not asked again.
            seg.person, seg.person_score, seg.role = None, None, None
            seg.flags, seg.confirmed = [GUEST], False
        else:
            if names[0] != seg.person:
                seg.role = None  # the old speaker's role; finish assigns a new one
            if by_hand and by_hand[0] == names[0]:
                seg.role = by_hand[1]
            seg.person = names[0]
            if len(names) == 1:
                seg.confirmed, seg.flags = True, []
                vec = self.teach(seg, names[0])
                taught = None if vec is None else (names[0], vec)
            else:
                seg.flags, seg.confirmed = ["crosstalk-confirmed:" + ",".join(names)], False
        entry = asdict(ReviewEntry(seg.id, seg.start, seg.end, names or ["guest"], seg.text))
        self.answers[seg.id] = _Answer(before, entry, taught, replaced, untaught,
                                       by_hand[1] if by_hand and seg.role == by_hand[1] else None)
        self.entries.append(entry)
        _persist(self.session, self.segments, self.entries)

    def save(self) -> None:
        _persist(self.session, self.segments, self.entries)

    def set_role(self, seg: Segment, role: str) -> None:
        """Correct who a line is spoken as. Says nothing about who spoke it."""
        if seg.id not in self.answers:
            self.answers[seg.id] = _Answer(replace(seg, flags=list(seg.flags)), None)
        self.answers[seg.id].role = seg.role = role
        seg.flags = [f for f in seg.flags if f != "unclear-role"]
        _persist(self.session, self.segments, self.entries)


def review(session: Session, segments: list[Segment], lib: VoiceLibrary, io: IO,
           player: Callable, embed: Callable[[np.ndarray, int], np.ndarray],
           pad_s: float = 3.0, cfg: TableConfig | None = None) -> ReviewResult:
    members = (list(dict.fromkeys([cfg.dm, *cfg.players])) if cfg else lib.people())
    # One question per line, however many flags it carries; lines a human
    # already answered (crosstalk or guest) are not asked again.
    kinds: dict[int, list[str]] = {}
    for f in order_flags(collect_flags(segments), segments):
        kinds.setdefault(f.segment_id, []).append(f.kind)
    by_id = {s.id: s for s in segments}
    todo = [by_id[i] for i in kinds if not is_reviewed(by_id[i])]
    info = sf.info(session.audio)
    duration = info.frames / info.samplerate
    total = len(todo)
    book = Reviewer(session, segments, lib,
                    lambda seg, person: _teach(session, seg, person, lib, embed, io))
    answers = book.answers
    menu = "  ".join(f"{i}) {m}" for i, m in enumerate(members, 1))

    def play(seg: Segment, pad: float = LINE_PAD_S) -> None:
        a, b = clip_bounds(seg.start, seg.end, pad, duration)
        samples, sr = read_clip(session.audio, a, b)
        player(samples, sr)

    def ask_line(seg: Segment) -> tuple[str, list[str], str]:
        """("s" | "q" | "b" | "g" | "ok", who spoke, corrected text or "")."""
        keys = {"r": lambda: play(seg), "c": lambda: play(seg, pad_s)}
        while True:
            ans = ask_or_replay(
                io, f"Who spoke? (names, comma-separated)  {menu}  "
                "g) guest / not at the table  r) replay  c) more context  b) back  "
                "s) skip  q) quit > ", keys)
            if ans.lower() in ("s", "q", "b", "g"):
                return ans.lower(), [], ""
            names = _parse_names(ans, members)
            if names is None:
                io.say("Unknown name; use names or numbers from the menu.")
                continue
            said = ask_or_replay(io, "What was said on this line only? (Enter keeps current "
                                 "text)  r) replay  c) more context  b) back > ", keys)
            if said.lower() != "b":  # back from here: ask who spoke again
                return "ok", names, said

    if todo:
        _warm_up(embed, io)
    try:
        i = 0
        while i < total:
            seg = todo[i]
            label = seg.person or "Unknown voice"
            io.say(f"{i + 1} of {total}: [{label}] {seg.text}  ({', '.join(kinds[seg.id])})")
            if seg.id in answers:
                io.say(f"(You answered: {', '.join(answers[seg.id].entry['names'])}. "
                       "Answer again to change it, or s to keep it.)")
            play(seg)
            what, names, said = ask_line(seg)
            while what == "b" and i == 0:
                io.say("This is the first line of this sitting.")
                what, names, said = ask_line(seg)
            if what == "q":
                break
            if what == "b":
                i -= 1
                continue
            if what != "s":
                book.record(seg, names, said)
                io.discard_typed()
            i += 1
    except KeyboardInterrupt:
        pass
    return ReviewResult(len(answers), total - len(answers))
