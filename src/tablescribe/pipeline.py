"""The resumable `run` stage chain: convert -> transcribe -> turns -> assemble ->
voiceprints -> match. Each stage saves its output; a finished stage is skipped."""
from __future__ import annotations

import json
import warnings
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np
import soundfile as sf

from tablescribe.archive import Session
from tablescribe.assemble import assemble, embed_segments
from tablescribe.audio import to_wav
from tablescribe.config import TableConfig
from tablescribe.flags import is_reviewed
from tablescribe.diarize import (Diarizer, Embedder, PyannoteDiarizer,
                                 PyannoteEmbedder, diarize)
from tablescribe.models import Segment, load_segments, load_turns, load_words, save_json
from tablescribe.output import to_json, to_markdown
from tablescribe import roles
from tablescribe.roles import UNCLEAR, ClaudeRunner, assign_roles
from tablescribe.transcribe import FasterWhisperTranscriber, Transcriber, transcribe
from tablescribe.settings import NAMING, SHARING, WORDS
from tablescribe.settle import apply_settled, find_settled, load_absent, load_settled
from tablescribe.several import MAYBE, SURE, apply_several, find_several, load_chances
from tablescribe.split import split_session
from tablescribe.voices import VoiceLibrary, apply_matches

ROLE_BATCH = 150  # lines per Claude call; progress is saved after each


@dataclass
class Settings:
    threshold: float = 0.30
    margin: float = 0.05
    chunk_s: float = 600
    diar_chunk_s: float = 900
    pad_s: float = 3.0
    min_clips: int = 5
    max_unknown_share: float = 0.20
    several_sure: float = SURE
    several_maybe: float = MAYBE
    words: tuple[int, int, int] = WORDS["normal"]

    @classmethod
    def of(cls, cfg: TableConfig) -> "Settings":
        """With the choices made on the settings page."""
        (threshold, margin), (sure, maybe) = NAMING[cfg.naming], SHARING[cfg.sharing]
        return cls(threshold=threshold, margin=margin, several_sure=sure, several_maybe=maybe,
                   words=WORDS[cfg.naming])


@dataclass
class RunResult:
    missing_voices: list[str]
    unknown_share: float
    ready_for_roles: bool


def default_models(cfg: TableConfig, token: str,
                   names: list[str] | None = None) -> tuple[Transcriber, Diarizer, Embedder]:
    """Real models; the transcriber listens for `names`, or else for the characters and
    the glossary as written. Nothing loads until first use."""
    return (FasterWhisperTranscriber(names=names or [
                *(c or p for p, c in cfg.players.items()), *cfg.glossary]),
            PyannoteDiarizer(token), PyannoteEmbedder(token))


def load_embeddings(session: Session) -> dict[int, np.ndarray]:
    with np.load(session.embeddings) as z:
        return {int(k): z[k] for k in z.files}


def load_short(session: Session) -> dict[int, np.ndarray]:
    if not session.short.exists():
        return {}
    with np.load(session.short) as z:
        return {int(k): z[k] for k in z.files}


SHORT_PAD_S = 0.2  # sound kept on each side of a line under a second


def embed_short(session: Session, e: Embedder) -> None:
    """Voiceprints for the lines too short to have one, from a slightly wider clip. Kept
    apart from embeddings.npz: they help name a line but must never teach a voice."""
    if session.short.exists():
        return
    have = load_embeddings(session)
    lines = [s for s in load_segments(session.segments) if s.id not in have]
    rows = e.embed(session.audio, [(max(0.0, s.start - SHORT_PAD_S), s.end + SHORT_PAD_S)
                                   for s in lines]) if lines else []
    out = {str(s.id): np.asarray(r) for s, r in zip(lines, rows) if np.all(np.isfinite(r))}
    tmp = session.short.with_name("short.tmp.npz")
    np.savez(tmp, **out)
    tmp.replace(session.short)


def rematch(session: Session, segments: list[Segment], lib: VoiceLibrary,
            settings: Settings) -> None:
    """Name every line again from what is saved: voiceprints, short clips, shared lines,
    and what the conversation settled."""
    absent = load_absent(session)
    if absent:
        lib = VoiceLibrary(lib.root, [p for p in lib.people() if p not in absent])
    apply_matches(segments, load_embeddings(session), lib, settings.threshold,
                  settings.margin, load_short(session))
    apply_several(segments, load_chances(session, segments), settings.several_sure,
                  settings.several_maybe)
    apply_settled(segments, load_settled(session, segments), lib.people(), settings.words)


def _read(session: Session, segments: list[Segment], cfg: TableConfig, lib: VoiceLibrary,
          runner: ClaudeRunner, settings: Settings) -> None:
    """What the words can tell: who was not there, shared lines, and the open lines."""
    from tablescribe.people import note_absent, read_context  # it imports this module
    before = load_absent(session)
    try:
        read_context(session, cfg, runner, segments)
        if note_absent(session, segments, cfg) != before:
            rematch(session, segments, lib, settings)
    except Exception as e:  # must never stop the transcript from being written
        warnings.warn(f"reading the words: {e}")
    shared = find_several(session, segments, cfg, runner)
    apply_several(segments, shared, settings.several_sure, settings.several_maybe)
    if session.done("embeddings"):
        settled = find_settled(session, segments, cfg, lib, runner,
                               {**load_short(session), **load_embeddings(session)},
                               shared, load_absent(session))
        apply_settled(segments, settled, lib.people(), settings.words)


def _convert(m4a: Path, session: Session) -> None:
    # to_wav is not atomic: write to a temp name, rename only on success.
    # A leftover temp file from a crash is simply overwritten.
    session.root.mkdir(parents=True, exist_ok=True)
    session.audio_tmp.unlink(missing_ok=True)
    to_wav(m4a, session.audio_tmp)
    session.audio_tmp.replace(session.audio)


def readiness(segments: list[Segment], cfg: TableConfig, lib: VoiceLibrary,
              settings: Settings) -> RunResult:
    members = cfg.people
    missing = [p for p in members if lib.count(p) < settings.min_clips]
    total = sum(s.end - s.start for s in segments)
    unknown = sum(s.end - s.start for s in segments if s.person is None)
    share = unknown / total if total else 0.0
    return RunResult(missing, share, not missing and share <= settings.max_unknown_share)


def run_session(m4a: Path, session: Session, cfg: TableConfig, lib: VoiceLibrary,
                t: Transcriber, d: Diarizer, e: Embedder, settings: Settings) -> RunResult:
    if not session.done("audio"):
        _convert(m4a, session)
    info = sf.info(session.audio)
    duration = info.frames / info.samplerate
    if not session.done("words"):
        words = transcribe(session.audio, duration, session.chunks, t, chunk_s=settings.chunk_s)
        save_json(session.words, words)
    if not session.done("diarization"):
        save_json(session.diarization, diarize(session.audio, duration, session.diar_chunks, d,
                                               chunk_s=settings.diar_chunk_s))
    if not session.done("segments"):
        save_json(session.segments,
                  assemble(load_words(session.words), load_turns(session.diarization)))
    if not session.done("embeddings"):
        segments = load_segments(session.segments)
        embs = embed_segments(session.audio, segments, e, parts_dir=session.embed_parts)
        tmp = session.embeddings.with_name("embeddings.tmp.npz")
        np.savez(tmp, **{str(k): v for k, v in embs.items()})
        tmp.replace(session.embeddings)
    split_session(session, lib, e, settings.min_clips)
    embed_short(session, e)
    return match_session(session, cfg, lib, settings)


def match_session(session: Session, cfg: TableConfig, lib: VoiceLibrary,
                  settings: Settings) -> RunResult:
    segments = load_segments(session.segments)
    # Matching is an output, not a skip gate: the library changes between runs
    # (voices get named), so always re-match from segments + saved embeddings.
    rematch(session, segments, lib, settings)
    save_json(session.matched, segments)

    return readiness(segments, cfg, lib, settings)


SAME_LINE_OVERLAP = 0.5  # time overlap / union needed to call two lines the same


def _norm(text: str | None) -> str:
    return " ".join((text or "").split()).casefold()


def _source(s: Segment) -> str:
    """The transcribed words of a line, before the role pass or review edited them."""
    return s.source_text if s.source_text is not None else s.text


def _time_overlap(a, b) -> float:
    inter = min(a.end, b.end) - max(a.start, b.start)
    union = max(a.end, b.end) - min(a.start, b.start)
    return inter / union if inter > 0 and union > 0 else 0.0


def _reviewed(s: Segment) -> bool:
    return is_reviewed(s)


def _same_lines(new: list[Segment], old: list[Segment]) -> dict[int, Segment]:
    """new id -> the old line that is the same line: same transcribed words AND
    overlapping in time. Ids are list positions and shift when a re-run hears
    different words, so they are never used to pair lines."""
    by_text: dict[str, list[Segment]] = {}
    for o in old:
        by_text.setdefault(_norm(_source(o)), []).append(o)
    used: set[int] = set()
    out: dict[int, Segment] = {}
    for s in new:
        best, best_ov = None, SAME_LINE_OVERLAP
        for o in by_text.get(_norm(_source(s)), []):
            ov = _time_overlap(s, o)
            if id(o) not in used and ov >= best_ov:
                best, best_ov = o, ov
        if best is not None:
            used.add(id(best))
            out[s.id] = best
    return out


def _rekey_review(segments: list[Segment], session: Session) -> None:
    """Point each review.json answer at the line it now belongs to (by time), or
    None when that line is gone; ids from an earlier run mean nothing now."""
    if not session.review.exists():
        return
    entries = json.loads(session.review.read_text(encoding="utf-8"))
    reviewed = [s for s in segments if _reviewed(s)]
    changed = False
    for e in entries:
        span = Segment(-1, float(e["start"]), float(e["end"]), "", None)
        hit = max(reviewed, key=lambda s: _time_overlap(s, span), default=None)
        new_id = hit.id if hit is not None and _time_overlap(hit, span) >= SAME_LINE_OVERLAP \
            else None
        if e.get("segment_id") != new_id:
            e["segment_id"], changed = new_id, True
    if changed:
        tmp = session.review.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(entries, indent=2, ensure_ascii=False), encoding="utf-8")
        tmp.replace(session.review)


def _resume(segments: list[Segment], session: Session) -> None:
    """Carry answers and roles from an earlier finish/review onto freshly matched lines.

    An old line is carried over only onto the *same* line (same transcribed words,
    overlapping time); anything else is dropped, so a re-transcription can never
    paste an answer onto a different line. Reviewed lines (confirmed, or answered
    as crosstalk-confirmed or guest) are carried over whole. Otherwise only the role and
    role-pass text, and only when the speaker is unchanged, so a voice named since
    then is never given a stale role. Person, confirmed and matching flags
    otherwise come from matched.json.
    """
    if not session.done("labeled"):
        return
    pairs = _same_lines(segments, load_segments(session.labeled_json))
    for s in segments:
        old = pairs.get(s.id)
        if old is None:
            continue
        if _reviewed(old):
            # A human heard this line (review): keep their answer whole.
            s.person, s.person_score, s.text = old.person, old.person_score, old.text
            s.role, s.flags, s.confirmed = old.role, list(old.flags), old.confirmed
            continue
        if s.confirmed or old.person != s.person or old.role is None:
            continue
        if "unclear-role" in old.flags:
            continue
        s.role, s.text = old.role, old.text
    _rekey_review(segments, session)


class _Answers:
    """Keeps what the user changes while a finish is running, which can take minutes.

    Before each save the transcript is read again; a line that differs from the last
    version seen here was changed by the user, and their version of it wins."""

    def __init__(self, session: Session):
        self.path = session.labeled_json
        self.seen: dict[int, Segment] = {}
        self.stamp = 0
        self._look()

    def _look(self) -> list[Segment]:
        """The lines that changed since the last look."""
        if not self.path.exists() or self.path.stat().st_mtime_ns == self.stamp:
            return []
        self.stamp = self.path.stat().st_mtime_ns
        now = load_segments(self.path)
        changed = [s for s in now if self.seen.get(s.id) != s] if self.seen else []
        self.seen = {s.id: s for s in now}
        return changed

    def save(self, segments: list[Segment]) -> list[int]:
        """Write the transcript, keeping the user's changes. Returns the ids of those lines."""
        theirs = _same_lines(segments, self._look())
        for s in segments:
            if s.id in theirs:
                old = theirs[s.id]
                s.person, s.person_score, s.text = old.person, old.person_score, old.text
                s.role, s.flags, s.confirmed = old.role, list(old.flags), old.confirmed
        save_json(self.path, segments)
        self.seen = {s.id: s for s in load_segments(self.path)}
        self.stamp = self.path.stat().st_mtime_ns
        return list(theirs)


def finish_session(session: Session, cfg: TableConfig, lib: VoiceLibrary,
                   runner: ClaudeRunner | None) -> Path:
    """Roles (checkpointed per batch; games only) then labeled.json and labeled.md.

    Names were already applied to matched.json by `run`/naming; this never
    changes `person` or the text of a reviewed line; a reviewed line only gains a
    role when it has none.
    """
    segments = load_segments(session.matched)
    answers = _Answers(session)
    if runner is not None:
        _read(session, segments, cfg, lib, runner, Settings.of(cfg))
        save_json(session.matched, segments)
    _resume(segments, session)
    # Every line without a role, including reviewed lines whose speaker was
    # corrected (review clears the old speaker's role).
    # Lines with no known speaker can only be "unclear", so they are not sent to
    # Claude; when a role pass runs they are marked unclear here instead.
    pending = [s for s in segments if s.role is None and s.person is not None] if cfg.game else []
    if cfg.game and (runner is not None or roles.claude_available()):
        for s in segments:
            if s.person is None and not _reviewed(s) and UNCLEAR not in s.flags:
                s.role = None
                s.flags.append(UNCLEAR)
    result = {s.id: s for s in segments}

    # The user's own answers (confirmed or crosstalk-confirmed): Claude may add a
    # role, never change who or what was said.
    locked = {s.id: (s.person, s.text) for s in segments if _reviewed(s)}

    def checkpoint(done: list[Segment]) -> None:
        for s in done:
            if locked.get(s.id):
                s.person, s.text = locked[s.id]
        done = [s for s in done if s.id not in locked or locked[s.id]]
        result.update({s.id: s for s in done})
        save()

    def save() -> list[Segment]:
        final = [result[s.id] for s in segments]
        for i in answers.save(final):  # changed on the page meanwhile
            result[i] = replace(result[i], flags=list(result[i].flags))
            locked[i] = None
        return final

    if pending:
        checkpoint(assign_roles(pending, cfg, runner, batch_size=ROLE_BATCH,
                                on_batch=checkpoint, context_source=segments))
    final = save()
    _rekey_review(final, session)
    tmp = session.labeled_md.with_suffix(".md.tmp")
    tmp.write_text(to_markdown(final), encoding="utf-8")
    tmp.replace(session.labeled_md)
    return session.labeled_md
