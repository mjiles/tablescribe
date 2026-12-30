"""The short review after a session: a few questions worth answering, then everything
that is written from the transcripts brought up to date in one go."""
from __future__ import annotations

import time
from pathlib import Path

from tablescribe.archive import Session
from tablescribe.brief import _load, _save, is_outdated, load_brief, recordings, write_brief
from tablescribe.config import TableConfig
from tablescribe.models import Segment, load_segments
from tablescribe.people import write_person
from tablescribe.pipeline import finish_session
from tablescribe.recap import write_recap
from tablescribe.reputation_suggest import suggest
from tablescribe.roles import ClaudeRunner
from tablescribe.send import session_number
from tablescribe.spotlight import HERE_LINES
from tablescribe.summary import line_at, load_summary, summarize
from tablescribe.voices import VoiceLibrary

QUESTIONS = 10
STORY = 6   # at most this many about the story when others would teach the voices more


def pick(story: list[dict], teach: list[dict]) -> list[dict]:
    """The questions worth the most: who said what the story turns on, then the voices that
    are known least. If one kind is short, the other fills up."""
    story = [e for e in story if not e["done"]]
    seen = {e["line"] for e in story}
    teach = [e for e in teach if not e["done"] and e["line"] not in seen]
    first = story[:max(STORY, QUESTIONS - len(teach))]
    return [{**e, "kind": k} for k, es in (("story", first), ("voice", teach)) for e in es][:QUESTIONS]


def _path(sess: Session) -> Path:
    return sess.root / "questions.json"  # review.json holds the answers themselves


def start_review(sess: Session, items: list[dict]) -> dict:
    """Fixed when it starts, so answering one question does not bring another."""
    out = {"made": time.strftime("%Y-%m-%d %H:%M"), "finished": None,
           "items": [{"start": e["start"], "end": e["end"], "why": e["why"], "kind": e["kind"]} for e in items]}
    _save(_path(sess), out)
    return out


def load_review(sess: Session) -> dict | None:
    return _load(_path(sess))


def finish_review(sess: Session) -> None:
    if got := load_review(sess):
        _save(_path(sess), {**got, "finished": time.strftime("%Y-%m-%d %H:%M")})


def summary_is_old(sess: Session) -> bool:
    """Written before the transcript was last changed, or not at all."""
    path = sess.root / "summary.json"
    return not path.exists() or path.stat().st_mtime < sess.labeled_json.stat().st_mtime


def roles_missing(segments: list[Segment]) -> int:
    """Lines with a speaker but no role yet; "unclear-role" means it was tried."""
    return sum(s.role is None and s.person is not None and "unclear-role" not in s.flags for s in segments)


def questions(segments: list[Segment], review: dict) -> list[tuple[dict, Segment]]:
    return [(e, s) for e in review["items"] if (s := line_at(segments, e))]


def _steps_path(data: Path) -> Path:
    return Path(data) / "wrapup.json"


def load_steps(data: Path) -> dict | None:
    return _load(_steps_path(data))


def bring_up_to_date(data: Path, cfg: TableConfig, sid: str, runner: ClaudeRunner,
                     lib: VoiceLibrary) -> list[dict]:
    """Roles that are missing (a new speaker has none), then the summary, a page for everyone
    who was there, the brief, a draft recap, and suggestions for the reputation note. One that fails does not stop the others."""
    data = Path(data)
    sess = Session(data / "sessions" / sid)
    segments = load_segments(sess.labeled_json)
    here = [p for p in cfg.players if sum(s.person == p for s in segments) >= HERE_LINES]

    def fill_roles() -> bool:
        if not roles_missing(segments):
            return False
        finish_session(sess, cfg, lib, runner)
        return True

    def summary() -> bool:
        if not summary_is_old(sess):
            return False
        summarize(sess, load_segments(sess.labeled_json), cfg, runner)  # with the new roles
        return True

    def brief() -> bool:
        old = load_brief(data)
        if old and not is_outdated(data, cfg, old):
            return False
        write_brief(data, cfg, runner)
        return True

    def person(who: str) -> bool:
        write_person(data, cfg, runner, who)
        return True

    def recap() -> bool:
        write_recap(data, cfg, runner)
        return True

    def reputation() -> bool:
        parts = [s for s in recordings(data, cfg) if s == sid or session_number(s) == session_number(sid) is not None]
        return any([suggest(data, cfg, runner, s) for s in parts])
    todo = [*([("Missing roles", fill_roles)] if cfg.game else []), ("Summary", summary),
            *((cfg.players[p] or p, lambda p=p: person(p)) for p in here),
            (cfg.words.overview if not cfg.game else "Brief for the DM", brief),
            ("Previously on" if cfg.game else "Recap", recap),
            *([("Reputation", reputation)] if cfg.game and cfg.reputation else [])]
    steps = [{"name": n, "state": "waiting"} for n, _ in todo]

    def save() -> None:
        _save(_steps_path(data), {"session": sid, "steps": steps})
    save()
    for step, (_, work) in zip(steps, todo):
        step["state"] = "working"
        save()
        try:
            step["state"] = "done" if work() else "current"
        except Exception as e:  # say so on the page and go on
            step.update(state="failed", why=str(e)[:200] or type(e).__name__)
        save()
    return steps
