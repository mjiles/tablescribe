"""The browser page: a small server for this computer only, standard library only.

Every rule about answers lives in review.Reviewer and every rule about naming in
naming.NamingRound; this module only connects them to the page (ui.html)."""
from __future__ import annotations

import io
import json
import re
import secrets
import shutil
import threading
import time
import webbrowser
from collections import Counter
from dataclasses import dataclass
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, unquote, urlsplit

import numpy as np
import soundfile as sf

from tablescribe.archive import Session
from tablescribe.ask import MAX_QUESTION, ask, asked
from tablescribe.audio import clip_bounds, read_clip
from tablescribe.backup import default_folder, make_backup
from tablescribe.brief import as_text, heading, is_outdated, load_brief, recordings
from tablescribe.brief import progress as brief_progress
from tablescribe.characters import collect, load_notes, save_notes
from tablescribe.cli import _SAFE_ID, session_id_for
from tablescribe.config import TableConfig
from tablescribe.continuity import conflicts, load_check, settle
from tablescribe.evaluate import GoldLine, answer_key_ids, load_gold, score
from tablescribe.flags import GUEST, is_reviewed
from tablescribe.gold import CROSSTALK, NOBODY, UNSURE, _save, pick_stretch
from tablescribe.jobs import Jobs, progress
from tablescribe.kinds import KINDS
from tablescribe.models import Segment, load_segments, save_json
from tablescribe.npc_index import compare, read_index
from tablescribe.people import People, matching_prints
from tablescribe.people import progress as people_progress
from tablescribe.naming import NamingRound, table_members
from tablescribe.output import to_markdown
from tablescribe import reputation_page as rep
from tablescribe.recap import change_recap, load_recap
from tablescribe.pipeline import Settings, load_embeddings, readiness, rematch
from tablescribe.review import LINE_PAD_S, MIN_TEACH_S, Reviewer
from tablescribe.roles import ClaudeCodeRunner, _clean_role, _role_ok
from tablescribe.summary import is_uncertain, line_at, load_summary, teaching_lines
from tablescribe.search import Library
from tablescribe.send import SendError, parts_of, send, session_number
from tablescribe.send import title_for as _title
from tablescribe.settings import BadSetting, choose, load_choices, load_config, take_back
from tablescribe.several import load_chances
from tablescribe.spotlight import report
from tablescribe.voices import VoiceLibrary, chances
from tablescribe.volume import gains, measure, shape
from tablescribe.wrapup import (finish_review, load_review, load_steps, pick, questions, roles_missing,
                                start_review)

CONTEXT_S = 3.0
MAX_CLIP_S = 60.0
MIN_CLIP_S = 0.8
AUDIO_TYPES = {".m4a", ".mp3", ".wav", ".aac", ".flac", ".ogg", ".mp4"}
MAX_JSON = 100_000
SEVERAL_PEOPLE = "Several at once"
BRIEF = "~brief"  # the brief's place in the job list; not a possible session name
RECAP, CHECK, REPUTATION = "~recap", "~continuity", "~reputation"
PERSON = "~person:"  # followed by who the write-up is about
BACKUP_EVERY_S = 6 * 3600


class Problem(Exception):
    """An expected failure, shown to the user as is."""

    def __init__(self, message: str, status: int = 400):
        super().__init__(message)
        self.status = status


def _sort_key(sid: str):
    return [(0, int(t), "") if t.isdigit() else (1, 0, t) for t in re.split(r"(\d+)", sid) if t]


def _note(s: Segment) -> str:
    if is_reviewed(s):
        return ""
    if s.person is None and "several" not in s.flags:
        return "Not sure who"
    for f in s.flags:
        if f.startswith("unclear:"):
            return " and ".join(f[len("unclear:"):].split("|")) + " together?"
    if "several" in s.flags:
        return "Several people"
    if any(f.startswith("from-words") for f in s.flags):
        return "From the conversation"
    return "More than one person?" if "crosstalk" in s.flags else ""


def _pair(s: Segment) -> list[str]:
    """Two voices scoring alike: in practice both people are talking."""
    pair = next((f[len("unclear:"):].split("|") for f in s.flags if f.startswith("unclear:")), [])
    return [] if is_reviewed(s) else pair


def _role(s: Segment) -> str:
    r = s.role or ""
    if r.startswith("npc:"):
        return "as " + r[4:]
    if r.startswith("pc:"):
        return r[3:]
    return {"ooc": "table talk", "narration": "narration"}.get(r, "")


def _who(s: Segment) -> list[str]:
    many = next((f for f in s.flags if f.startswith("crosstalk-confirmed:")), None)
    if many:
        return many.split(":", 1)[1].split(",")
    return ["Guest"] if GUEST in s.flags else [s.person] if s.person else []


@dataclass
class _Open:
    """A transcript being corrected, and the file version it was read from."""
    book: Reviewer
    by_id: dict[int, Segment]
    version: int
    embs: dict[int, np.ndarray]  # voiceprints of lines that still match them
    shared: dict[int, float]  # chance that a line holds several people


@dataclass
class _Naming:
    round: NamingRound
    segments: list[Segment]
    clip: Segment | None
    named: list[tuple[Segment, str | None]]


class App:
    """What the page can ask for. Calls are serialised by `lock`."""

    def __init__(self, data: Path, table: Path, cfg: TableConfig, lib: VoiceLibrary):
        self.data, self.table_file, self.lib = Path(data), Path(table), lib
        self.jobs = Jobs(self.data, table)
        self.lock, self.asking = threading.RLock(), threading.Lock()
        self._use(cfg)
        self._open: dict[str, _Open] = {}
        self._naming: dict[str, _Naming] = {}
        self._counts: dict[str, tuple[tuple, dict]] = {}

    def _use(self, cfg: TableConfig) -> None:
        was = getattr(self, "cfg", None)
        same = was and (was.kind, was.host, was.players) == (cfg.kind, cfg.host, cfg.players)
        self.cfg, self.members = cfg, table_members(cfg)
        self.lib.only = self.members or None
        if same:  # what was read stays read: a volume slider must answer at once
            self.people.cfg = cfg
            return
        read = self.people.files if was else {}
        self.library = Library(self.data, cfg.part_order)
        self.people = People(self.data, cfg, self.lib)
        self.people.files = read
        self._levels: dict[str, float] | None = None
        self._spoken: dict[str, tuple[int, list[Segment]]] = {}

    def title(self, sid: str) -> str:
        return _title(sid, self.cfg.words.one)

    # ---- sessions ----

    def session(self, sid: str, must_exist: bool = True) -> Session:
        if not _SAFE_ID.fullmatch(sid) or ".." in sid:
            raise Problem("That is not a recording's name.")
        sess = Session(self.data / "sessions" / sid)
        if must_exist and not sess.root.is_dir():
            raise Problem("There is no such recording.", 404)
        return sess

    def _upload(self, sid: str) -> Path | None:
        return next((p for p in (self.data / "uploads").glob(f"{sid}.*")
                     if p.stem == sid and p.suffix.lower() in AUDIO_TYPES), None)

    def _summary(self, sid: str, sess: Session) -> dict:
        """State from the files; cached until one of them changes."""
        def stamp(p: Path) -> int:
            return p.stat().st_mtime_ns if p.exists() else 0

        voices = tuple(self.lib.count(p) for p in self.members)
        key = (stamp(sess.labeled_json), stamp(sess.matched), voices)
        if sid in self._counts and self._counts[sid][0] == key:
            return self._counts[sid][1]
        out: dict = {"state": "paused"}
        if key[0]:
            segs = load_segments(sess.labeled_json)
            out = {"state": "done", "outdated": key[0] < key[1],
                   "uncertain": sum(map(is_uncertain, segs)),
                   "missingRoles": roles_missing(segs)}
        elif key[1]:
            r = readiness(load_segments(sess.matched), self.cfg, self.lib, Settings.of(self.cfg))
            out = {"state": "ready" if r.ready_for_roles else "naming",
                   "unknown": round(r.unknown_share, 3), "missing": r.missing_voices}
        self._counts[sid] = (key, out)
        return out

    def state(self) -> dict:
        job = self.jobs.current()
        root, sessions = self.data / "sessions", []
        for p in sorted(root.iterdir() if root.is_dir() else [], key=lambda p: _sort_key(p.name),
                        reverse=True):
            if not p.is_dir() or not _SAFE_ID.fullmatch(p.name):
                continue
            sess = Session(p)
            item = {"id": p.name, "title": self.title(p.name), **self._summary(p.name, sess)}
            if job and job["sid"] == p.name:
                what, share = progress(sess)
                doing = {"finish": "Working out roles" if self.cfg.game else "Writing it up", "summary": "Writing the summary",
                         "wrapup": "Bringing everything up to date"}
                item.update(busy=True, kind=job["kind"], doing=doing.get(job["kind"], what),
                            share=None if job["kind"] in doing else round(share, 3))
            elif p.name in self.jobs.failed:
                item["error"] = self.jobs.failed[p.name]
            if sess.done("audio") and (copy := self._upload(p.name)):
                try:
                    copy.unlink()  # our own copy; audio.wav replaces it
                except OSError:
                    pass  # still being read: next time
            sessions.append(item)
        newest = recordings(self.data, self.cfg)[-1:]
        for item in sessions:
            if [item["id"]] == newest:
                item["toReview"] = not (load_review(self.session(item["id"])) or {}).get("finished")
        writing = bool(job and job["sid"] == BRIEF)
        about = job["sid"][len(PERSON):] if job and job["sid"].startswith(PERSON) else ""
        words, failed = self.cfg.words, self.jobs.failed
        return {"recap": {"busy": bool(job and job["sid"] == RECAP), "error": failed.get(RECAP, "")},
                "continuity": {"busy": bool(job and job["sid"] == CHECK), "error": failed.get(CHECK, "")},
                "reputation": {"busy": bool(job and job["sid"] == REPUTATION), "error": failed.get(REPUTATION, "")},
                "brief": {"busy": writing, "error": self.jobs.failed.get(BRIEF, ""),
                          "share": round(brief_progress(self.data, self.cfg), 3) if writing else 0},
                "person": {"busy": about, "share": round(people_progress(self.data), 3) if about else 0,
                           "errors": {k[len(PERSON):]: v for k, v in failed.items() if k.startswith(PERSON)}},
                "words": {"one": words.one, "many": words.many, "host": words.host, "game": words.game,
                          "overview": words.overview, "parts": words.parts, "kind": words.id},
                "sessions": sessions, "people": self.members,
                "characters": {p: c for p, c in self.cfg.players.items() if c} if words.game else {},
                "dm": self.cfg.host if words.game else None, "host": self.cfg.host, "working": bool(job),
                "vault": bool(self.cfg.transcripts)}

    def _not_busy(self, sid: str) -> None:
        job = self.jobs.current()
        if job and job["sid"] == sid and job["kind"] != "summary":  # that only reads
            raise Problem("This recording is being worked on. Try again when it is done.", 409)

    # ---- reading and correcting ----

    def _stored_print(self, sess: Session, segments: list[Segment]):
        """(voiceprints by line, line -> the one that may teach, or None)."""
        embs = matching_prints(sess, segments)
        blocked = answer_key_ids(sess.root, segments)

        def stored(seg: Segment) -> np.ndarray | None:
            if seg.id in blocked or seg.end - seg.start < MIN_TEACH_S:
                return None
            vec = embs.get(seg.id)
            if vec is None or not np.all(np.isfinite(vec)):
                return None
            return np.asarray(vec, dtype=float)
        return embs, stored

    def _opened(self, sid: str) -> _Open:
        sess = self.session(sid)
        if not sess.done("labeled"):
            raise Problem("This recording has no transcript yet.", 404)
        version = sess.labeled_json.stat().st_mtime_ns
        have = self._open.get(sid)
        if have is None or have.version != version:  # changed by another command: read again
            segments = load_segments(sess.labeled_json)
            embs, stored = self._stored_print(sess, segments)

            def teach(seg: Segment, person: str) -> np.ndarray | None:
                vec = stored(seg)
                if vec is not None:
                    self.lib.add(person, vec)
                return vec

            have = _Open(Reviewer(sess, segments, self.lib, teach, stored),
                         {s.id: s for s in segments}, version, embs,
                         load_chances(sess, segments))
            self._open[sid] = have
        return have

    def _line(self, o: _Open, s: Segment, sure: dict[int, float] | None = None) -> dict:
        if sure is None:
            sure = chances([s], o.embs, self.lib, o.shared)
        return {"sure": None if is_reviewed(s) or s.id not in sure else round(sure[s.id] * 100),
                "id": s.id, "start": s.start, "end": s.end, "text": s.text, "who": _who(s),
                "role": _role(s), "as": s.role or "", "note": _note(s), "pair": _pair(s), "uncertain": is_uncertain(s),
                "checked": is_reviewed(s), "undo": s.id in o.book.answers}

    def transcript(self, sid: str) -> dict:
        o = self._opened(sid)
        sure = chances(o.book.segments, o.embs, self.lib, o.shared)
        return {"id": sid, "title": self.title(sid),
                "names": self._npc_names(o.book.segments),
                "lines": [self._line(o, s, sure) for s in o.book.segments]}

    def _npc_names(self, segments: list[Segment]) -> list[str]:
        """Suggestions when correcting an NPC: this session's first, then the glossary."""
        here = Counter(s.role[4:] for s in segments if (s.role or "").startswith("npc:"))
        return list(dict.fromkeys([*(n for n, _ in here.most_common()), *self.cfg.glossary]))

    def markdown(self, sid: str) -> str:
        return to_markdown(self._opened(sid).book.segments)

    def send(self, sid: str, body: dict) -> dict:
        self.session(sid)
        if not self.cfg.transcripts:
            raise Problem("No vault is set up. Add the transcripts folder to table.toml "
                          "under [obsidian].")
        if session_number(sid) is not None:
            for part in parts_of(self.data, sid, []):
                self._not_busy(part)  # its transcript is about to change
        try:
            got = send(self.data, sid, self.cfg)
        except SendError as e:
            raise Problem(str(e)) from None
        return {"note": got.path.stem, "changed": got.changed, "parts": len(got.parts)}

    def _find(self, o: _Open, line) -> Segment:
        if not isinstance(line, int) or line not in o.by_id:
            raise Problem("That line is not in this transcript.", 404)
        return o.by_id[line]

    def answer(self, sid: str, body: dict) -> dict:
        self._not_busy(sid)
        names, text = body.get("names"), body.get("text", "")
        if (not isinstance(names, list) or any(n not in self.members for n in names)
                or len(set(names)) != len(names)):
            raise Problem("Pick people from the list.")
        if not isinstance(text, str):
            raise Problem("The words must be text.")
        o = self._opened(sid)
        seg = self._find(o, body.get("line"))
        o.book.record(seg, names, " ".join(text.split()))
        o.version = self.session(sid).labeled_json.stat().st_mtime_ns
        return self._line(o, seg)

    def role(self, sid: str, body: dict) -> dict:
        self._not_busy(sid)
        o = self._opened(sid)
        seg, role = self._find(o, body.get("line")), body.get("role")
        role = _clean_role(" ".join(role.split())) if isinstance(role, str) else ""
        if seg.person is None:
            raise Problem("Pick who spoke first.")
        if role == "unclear" or not _role_ok(role, seg, self.cfg) or len(role) > 80:
            raise Problem("That does not fit who spoke.")
        o.book.set_role(seg, role)
        o.version = self.session(sid).labeled_json.stat().st_mtime_ns
        return self._line(o, seg)

    # ---- summary and what to check ----

    def summary(self, sid: str) -> dict:
        """The saved summary, and the lines most worth an answer: those the story turns
        on (from the summary), then those that teach the voice library the most."""
        o, sess = self._opened(sid), self.session(sid)
        segs, saved = o.book.segments, load_summary(sess)

        def at(point: dict, **extra) -> dict | None:
            s = line_at(segs, point)
            return s and {"line": s.id, "start": s.start, "words": s.text, "who": _who(s),
                          "done": is_reviewed(s), **extra}

        out: dict = {"summary": None, "story": [], "teach": [], "talk": self._talk(segs)}
        sure = chances(segs, o.embs, self.lib, o.shared)
        out["sure"] = round(100 * sum(1.0 if is_reviewed(s) else sure.get(s.id, 0.0)
                                      for s in segs) / max(1, len(segs)))
        if saved:
            out["summary"] = {
                "made": saved["made"], "recap": saved["recap"],
                "events": [e for p in saved["events"] if (e := at(p, text=p["text"]))],
                "corrected": max(0, sum(map(is_reviewed, segs)) - saved["reviewed"])}
            out["story"] = [e for p in saved["check"] if (e := at(p, why=p["why"]))]
        if o.embs:
            skip = answer_key_ids(sess.root, segs) | {e["line"] for e in out["story"]}
            counts = {p: self.lib.count(p) for p in self.members}
            for s, who in teaching_lines(segs, o.embs, self.lib, self.members, skip):
                out["teach"].append(at({"start": s.start, "end": s.end},
                                       why=f"Is this {who}? "
                                         f"I know {who} from {counts[who]} "
                                         f"{'clip' if counts[who] == 1 else 'clips'}."))
        return out

    def _talk(self, segs: list[Segment]) -> list[dict]:
        """Each person's share of the talking time, by the names shown now."""
        time: Counter = Counter()
        for s in segs:
            who = _who(s) or ["Unknown voice"]
            if "several" in s.flags and not is_reviewed(s):
                who = [SEVERAL_PEOPLE]  # nobody knows how they shared it
            for p in who:
                time[p] += max(0.0, s.end - s.start) / len(who)
        total = sum(time.values()) or 1.0
        order = sorted(time, key=lambda p: (p == "Unknown voice", p == SEVERAL_PEOPLE,
                                            p == "Guest", -time[p]))
        return [{"who": p, "share": round(100 * time[p] / total, 1), "seconds": round(time[p])}
                for p in order]

    # ---- accuracy check: an answer key labelled by ear, blind ----

    def _key_lines(self, sess: Session) -> tuple[dict | None, list[Segment], list[GoldLine]]:
        plan_path, path = sess.root / "gold-plan.json", sess.root / "gold.json"
        plan = json.loads(plan_path.read_text(encoding="utf-8")) if plan_path.exists() else None
        gold = load_gold(path) if path.exists() else []
        segs = load_segments(sess.matched) if sess.done("matched") else []
        inside = [s for s in segs if plan and plan["start"] <= s.start < plan["end"]]
        return plan, inside, gold

    def key(self, sid: str) -> dict:
        """Where the check stands. Says nothing about the tool's own guesses until it is done."""
        sess = self.session(sid)
        plan, inside, gold = self._key_lines(sess)
        done = {(g.start, g.end) for g in gold}
        left = [s for s in inside if (s.start, s.end) not in done]
        out: dict = {"started": bool(plan or gold), "total": len(inside) or len(gold),
                     "done": len(inside) - len(left) if inside else len(gold),
                     "undo": bool(plan and gold), "line": None, "result": None}
        if left:
            s = left[0]
            out["line"] = {"id": s.id, "start": s.start, "end": s.end, "text": s.source_text or s.text}
        elif gold:
            out["result"] = self._key_result(sess, gold)
        return out

    def _key_result(self, sess: Session, gold: list[GoldLine]) -> dict:
        """Scores the tool's own guesses: corrections made by hand do not count for it."""
        segs = load_segments(sess.matched)
        if sess.done("labeled"):
            roles = {(s.start, s.end, s.person): s.role for s in load_segments(sess.labeled_json)}
            for s in segs:
                s.role = roles.get((s.start, s.end, s.person))
        m = score(segs, gold, self.cfg.glossary)
        return {"right": round(100 * m.person_accuracy), "wrong": round(100 * m.wrong_rate),
                "unclear": round(100 * m.unclear_rate), "role": round(100 * m.role_accuracy),
                "seconds": round(gold[-1].end - gold[0].start)}

    def key_start(self, sid: str, body: dict) -> dict:
        self._not_busy(sid)
        o, sess = self._opened(sid), self.session(sid)
        if (sess.root / "gold.json").exists() or (sess.root / "gold-plan.json").exists():
            return self.key(sid)
        known = [self.lib._load(p) for p in self.lib.people()]
        heard = {s.id for s in o.book.segments if is_reviewed(s)}
        for i, v in o.embs.items():  # lines the voice library learned from
            v = np.asarray(v, dtype=float)
            n = np.linalg.norm(v)
            if n and any(k.shape[1] == v.size and np.max(
                    k @ v / (np.linalg.norm(k, axis=1) * n + 1e-12)) > 0.95 for k in known):
                heard.add(i)
        span = pick_stretch(load_segments(sess.matched), heard)
        if span is None:
            raise Problem("There is no six-minute stretch here that I have not learned from. "
                          "Try another recording.")
        path = sess.root / "gold-plan.json"
        path.write_text(json.dumps({"start": span[0], "end": span[1]}), encoding="utf-8")
        self._open.pop(sid, None)  # these lines may not teach from now on
        self._naming.pop(sid, None)
        return self.key(sid)

    def key_answer(self, sid: str, body: dict) -> dict:
        sess = self.session(sid)
        plan, inside, gold = self._key_lines(sess)
        s = next((s for s in inside if s.id == body.get("line")), None)
        if s is None or any((g.start, g.end) == (s.start, s.end) for g in gold):
            raise Problem("That line is not waiting for an answer.", 409)
        person, role, text = body.get("person"), body.get("role", ""), body.get("text", "")
        if person not in (*self.members, CROSSTALK, "guest", NOBODY, UNSURE):
            raise Problem("Pick someone from the list.")
        if not isinstance(role, str) or not isinstance(text, str):
            raise Problem("Bad request.")
        role = _clean_role(" ".join(role.split()))
        if role and (person not in self.members or role == "unclear" or len(role) > 80
                     or not _role_ok(role, Segment(0, 0, 0, "", None, person=person), self.cfg)):
            raise Problem("That does not fit who spoke.")
        gold.append(GoldLine(s.start, s.end, person, role,
                             " ".join(text.split()) or s.source_text or s.text))
        _save(sess.root / "gold.json", gold)
        return self.key(sid)

    def key_undo(self, sid: str, body: dict) -> dict:
        """Take back the latest answer, so it is asked again."""
        sess = self.session(sid)
        plan, _, gold = self._key_lines(sess)
        if not plan or not gold:
            raise Problem("There is nothing to undo.")
        _save(sess.root / "gold.json", gold[:-1])
        return self.key(sid)

    def summarize(self, sid: str, body: dict) -> dict:
        self._opened(sid)
        return self._start(sid, ["summary", sid])

    def recheck(self, sid: str, body: dict) -> dict:
        """Match this session again with the voices learned since. Reviewed lines and
        lines whose speaker stays the same keep everything."""
        self._not_busy(sid)
        o, sess = self._opened(sid), self.session(sid)
        if not (sess.done("matched") and sess.done("embeddings")):
            raise Problem("The voiceprints for this recording are missing.")
        matched = load_segments(sess.matched)
        if [(s.id, s.start, s.end) for s in matched] != [
                (s.id, s.start, s.end) for s in o.book.segments]:
            raise Problem("This transcript is older than its voice matching. Update it first.")
        rematch(sess, matched, self.lib, Settings.of(self.cfg))
        shutil.copy2(sess.labeled_json, sess.root / "labeled.before-recheck.json")
        changed = []
        for new in matched:
            s = o.by_id[new.id]
            if is_reviewed(s):
                continue
            keep = [f for f in s.flags if f == "unclear-role" and new.person == s.person]
            flags = [*new.flags, *(f for f in keep if f not in new.flags)]
            if new.person != s.person:
                changed.append(s.id)
                s.role = None
                o.book.answers.pop(s.id, None)  # a role set by hand was for the old speaker
            s.person, s.person_score, s.flags = new.person, new.person_score, flags
        save_json(sess.matched, matched)
        o.book.save()  # after matched.json, so the transcript counts as up to date
        o.version = sess.labeled_json.stat().st_mtime_ns
        alone = sum(s.confirmed for s in o.book.segments)
        return {"changed": changed, "alone": alone,
                "together": sum(is_reviewed(s) for s in o.book.segments) - alone}

    # ---- across recordings ----

    def table(self) -> dict:
        """The spotlight report, and the last brief with where each point comes from."""
        saved = load_brief(self.data)
        if saved:
            saved = {**saved, "text": as_text(saved), "heading": heading(saved),
                     "outdated": is_outdated(self.data, self.cfg, saved)}
        got = report(self.data, self.cfg, self.lib)
        for s in got["sessions"]:
            for x in [s["monologue"], *s["players"]]:
                if x:
                    x["title"] = self.title(x["session"])
        return {"brief": saved, "spotlight": got, "any": bool(recordings(self.data, self.cfg))}

    def write_brief(self) -> dict:
        if not recordings(self.data, self.cfg):
            raise Problem("There is no finished transcript yet.")
        return self._start(BRIEF, ["brief"])

    # ---- ask, recap, continuity ----

    def ask(self, body: dict) -> dict:
        """Not under the lock and not a job: the page stays usable while Claude reads."""
        q = body.get("question")
        if not isinstance(q, str) or not q.strip() or len(q) > MAX_QUESTION:
            raise Problem("Ask a question of up to 400 letters.")
        if not recordings(self.data, self.cfg):
            raise Problem("There is no finished transcript yet.")
        if not self.asking.acquire(blocking=False):
            raise Problem("Another question is being answered. Try again in a moment.", 409)
        try:
            return ask(q, self.data, self.cfg, Library(self.data, self.cfg.part_order), self.runner())
        except (RuntimeError, ValueError) as e:
            raise Problem(str(e)) from None
        finally:
            self.asking.release()

    def runner(self):
        """Hook: tests replace this."""
        return ClaudeCodeRunner()

    def asked(self) -> dict:
        return {"asked": asked(self.data)}

    def recap(self) -> dict:
        got = load_recap(self.data)
        if got:
            newest = recordings(self.data, self.cfg)[-1:]
            titles = lambda sids: self.title(sids[0]) if sids else ""  # noqa: E731
            got = {**got, "title": titles(got["sessions"]), "outdated": newest != got["sessions"][-1:]}
            if got.get("before"):
                got["before"] = {**got["before"], "title": titles(got["before"]["sessions"])}
        return {"recap": got}

    def change_recap(self, body: dict) -> dict:
        if body.get("write"):
            if not recordings(self.data, self.cfg):
                raise Problem("There is no finished transcript yet.")
            return self._start(RECAP, ["recap"])
        if not isinstance(body.get("text"), str):
            raise Problem("Bad request.")
        try:
            change_recap(self.data, body["text"], body.get("approve") is True)
        except ValueError as e:
            raise Problem(str(e)) from None
        return self.recap()

    def continuity(self) -> dict:
        saved = load_check(self.data)
        return {"folders": self.cfg.notes, "made": saved and saved["made"],
                "compared": saved["compared"] if saved else 0, "failed": saved["failed"] if saved else 0,
                "settled": len(saved["settled"]) if saved else 0, "found": conflicts(saved) if saved else []}

    def change_continuity(self, body: dict) -> dict:
        if body.get("check"):
            if not self.cfg.notes:
                raise Problem("Choose the folders with your notes in Settings first.")
            return self._start(CHECK, ["continuity"])
        if self.jobs.current() and self.jobs.current()["sid"] == CHECK:
            raise Problem("The check is still running. Try again when it is done.", 409)
        try:
            settle(self.data, str(body.get("key")), body.get("undo") is True)
        except ValueError as e:
            raise Problem(str(e)) from None
        return self.continuity()

    def _reputation(self, work) -> dict:
        if not self.cfg.game:
            raise Problem("Reputation is only for games.")
        try:
            work()
            return rep.view(self.data, self.cfg, self.title) if self.cfg.reputation else {"ready": False}
        except (RuntimeError, ValueError) as e:
            raise Problem(str(e)) from None

    def reputation(self) -> dict:
        return self._reputation(lambda: None)

    def change_reputation(self, body: dict) -> dict:
        """One of suggest, accept, reject, add, found, undo, member and link."""
        if not self.cfg.game or not self.cfg.reputation:
            raise Problem("Choose where the reputation note goes in Settings first.")
        if body.get("suggest") is True:
            if not recordings(self.data, self.cfg):
                raise Problem("There is no finished transcript yet.")
            return self._start(REPUTATION, ["reputation"])
        job, at = self.jobs.current(), (self.data, self.cfg)
        if job and (job["sid"] == REPUTATION or job["kind"] == "wrapup"):
            raise Problem("Suggestions are still being made. Try again when that is done.", 409)
        get, names = body.get, ("faction", "character", "session", "points", "text")
        add, found = body.get("add"), body.get("found")
        if "accept" in body:
            work = lambda: rep.accept(*at, get("accept"), get("points"), get("text"), get("known"))  # noqa: E731
        elif "reject" in body:
            work = lambda: rep.reject(self.data, get("reject"))  # noqa: E731
        elif isinstance(add, dict):
            work = lambda: rep.add_by_hand(*at, **{k: add.get(k) for k in (*names, "known")})  # noqa: E731
        elif isinstance(found, dict):
            work = lambda: rep.found_out(*at, **{k: found.get(k) for k in (*names, "line")})  # noqa: E731
        elif get("undo") is True:
            work = lambda: rep.undo(*at)  # noqa: E731
        elif "member" in body:
            work = lambda: rep.set_factions(*at, get("member"), get("factions"), get("was"))  # noqa: E731
        elif "link" in body:
            work = lambda: rep.link_notes(*at, get("link"))  # noqa: E731
        else:
            raise Problem("Bad request.")
        return self._reputation(work)

    # ---- the review after a session ----

    def review(self, sid: str) -> dict:
        o, sess = self._opened(sid), self.session(sid)
        got, steps = load_review(sess), load_steps(self.data)
        return {"made": got and got["made"], "finished": got and got["finished"],
                "summary": load_summary(sess) is not None,
                "steps": steps["steps"] if steps and steps["session"] == sid else [],
                "items": [{"line": s.id, "start": s.start, "words": s.text, "who": _who(s), "why": e["why"],
                           "kind": e["kind"], "done": is_reviewed(s), "note": _note(s)}
                          for e, s in questions(o.book.segments, got)] if got else []}

    def review_start(self, sid: str, body: dict) -> dict:
        """The questions, chosen now. They come partly from the summary, so that is first."""
        got = self.summary(sid)
        by = {s.id: s for s in self._opened(sid).book.segments}
        items = [{**e, "end": by[e["line"]].end} for e in pick(got["story"], got["teach"])]
        start_review(self.session(sid), items)
        return self.review(sid)

    def review_finish(self, sid: str, body: dict) -> dict:
        """Use the answers on the rest of this session, then update all that is written from it."""
        if self.jobs.current():
            raise Problem("Something else is being worked on. Try again when it is done.", 409)
        sess, changed = self.session(sid), 0
        got = load_review(sess)
        if not got:
            raise Problem("Start the review first.")
        if any(is_reviewed(s) for _, s in questions(self._opened(sid).book.segments, got)):
            changed = len(self.recheck(sid, {})["changed"])
        finish_review(sess)
        return {**self._start(sid, ["wrapup", sid]), "changed": changed}

    # ---- one person ----

    def person(self, who: str) -> dict:
        if who not in self.members:
            raise Problem("There is nobody by that name.", 404)
        return self.people.person(who)

    def write_person(self, body: dict) -> dict:
        who = body.get("who")
        if who not in self.members:
            raise Problem("There is nobody by that name.", 404)
        if not recordings(self.data, self.cfg):
            raise Problem("There is no finished transcript yet.")
        # "--" keeps a name that starts with a dash from being taken for an option
        return self._start(PERSON + who, ["person", *(["--all"] if body.get("all") else [])], who)

    def search(self, text: str, who: str = "", oldest_first: bool = False) -> dict:
        got = self.library.search(text[:200], who, oldest_first)
        return {"total": got.total, "sessions": got.sessions, "alike": got.alike, "voices": got.voices,
                "moments": [{"session": m.session, "title": self.title(m.session), "lines": [
                    {"start": s.start, "end": s.end, "text": s.text, "marks": marks,
                     "who": _who(s), "role": _role(s), "note": _note(s)}
                    for s, marks in m.lines]} for m in got.moments]}

    # ---- character voices ----

    def characters(self) -> dict:
        found = collect(self.data, self.cfg.host) if self.cfg.game else []
        for c in found:
            for clip in c["clips"]:
                clip["title"] = self.title(clip["session"])
        return {"characters": found, "index": self._index([c["name"] for c in found])}

    def _index(self, found: list[str]) -> dict | None:
        """How the names compare with the index note, if there is one. Reads it, never writes."""
        if not self.cfg.game or not self.cfg.npc_index:
            return None
        try:
            names = read_index(Path(self.cfg.npc_index))
        except (OSError, UnicodeDecodeError):
            return {"error": "The index note could not be read. Check where it is in Settings."}
        own = load_notes(self.data)["own"]
        got = compare(found, names, {n.casefold() for n in own})
        return {"size": len(names), "matched": sum(v["is"] == "same" for v in got.values()),
                "short": [{"name": n, "of": v["of"]} for n, v in got.items() if v["is"] == "short"],
                "ask": [{"name": n, "of": v["of"]} for n, v in got.items() if v["is"] == "ask"],
                "new": [n for n, v in got.items() if v["is"] == "new"]}

    def note_character(self, body: dict) -> dict:
        """{"pin": [session, start]} toggles a clip; {"name", "same"} joins two names,
        and separates them again when "same" is null; {"own": name} says it is nobody else."""
        notes, pin = load_notes(self.data), body.get("pin")
        name, same = body.get("name"), body.get("same")
        if (isinstance(pin, list) and len(pin) == 2 and isinstance(pin[0], str)
                and isinstance(pin[1], (int, float))):
            notes["pins"].remove(pin) if pin in notes["pins"] else notes["pins"].append(pin)
        elif isinstance(own := body.get("own"), str) and own.strip():
            notes["own"] = [n for n in notes["own"] if n != own] + [own]
        elif isinstance(name, str) and same is None and name in notes["same"]:
            del notes["same"][name]
        elif isinstance(name, str) and isinstance(same, str) and name.strip() and same.strip() \
                and name.casefold() != same.casefold():
            joined = {k: same if v.casefold() == name.casefold() else v
                      for k, v in notes["same"].items() if k.casefold() != same.casefold()}
            notes["same"] = {**joined, name: same}
        else:
            raise Problem("Bad request.")
        save_notes(self.data, notes)
        return self.characters()

    def undo(self, sid: str, body: dict) -> dict:
        self._not_busy(sid)
        o = self._opened(sid)
        seg = self._find(o, body.get("line"))
        if not o.book.undo(seg):
            raise Problem("There is nothing to undo on this line.")
        o.version = self.session(sid).labeled_json.stat().st_mtime_ns
        return self._line(o, seg)

    def clip(self, sid: str, start: float, end: float, around: bool) -> bytes:
        sess = self.session(sid)
        if not sess.done("audio"):
            raise Problem("The audio for this recording is missing.", 404)
        if not (0 <= start <= end < float("inf")):
            raise Problem("That is not a stretch of the recording.")
        end = max(end, start + MIN_CLIP_S)  # some words are saved with no length at all
        info = sf.info(sess.audio)
        a, b = clip_bounds(start, min(end, start + MAX_CLIP_S), CONTEXT_S if around else LINE_PAD_S,
                           info.frames / info.samplerate)
        samples, sr = read_clip(sess.audio, a, b)
        try:
            samples = shape(samples, sr, a, self._spoken_lines(sess), self._gains())
        except (OSError, ValueError, KeyError):
            pass  # better at its own volume than not at all
        out = io.BytesIO()
        sf.write(out, samples, sr, format="WAV", subtype="PCM_16")
        return out.getvalue()

    def _spoken_lines(self, sess: Session) -> list[Segment]:
        """Who speaks when, for the volume. Read apart from corrections: clips do not wait."""
        path = sess.labeled_json
        if not path.exists():
            return []
        version, have = path.stat().st_mtime_ns, self._spoken.get(sess.root.name)
        if have is None or have[0] != version:
            have = self._spoken[sess.root.name] = (version, load_segments(path))
        return have[1]

    def _gains(self) -> dict[str, float]:
        cfg = self.cfg
        if cfg.even and self._levels is None:
            self._levels = measure(self.data, self.members)
        return gains(self._levels or {}, cfg.even, cfg.volume, self.members)

    # ---- settings ----

    def settings(self) -> dict:
        folder, cfg, chosen = default_folder(self.data), self.cfg, load_choices(self.data)
        zips = sorted(folder.glob("tablescribe-*.zip")) if folder.is_dir() else []
        samples = {p: clip for p in self.members if (clip := self.people.sample(p))}
        return {"kinds": [{"id": k.id, "name": k.name, "host": k.host} for k in KINDS.values()],
                "kind": cfg.kind, "host": cfg.host, "players": cfg.players,
                "glossary": cfg.glossary, "naming": cfg.naming, "sharing": cfg.sharing,
                "even": cfg.even, "volume": cfg.volume, "notes": cfg.notes, "npc_index": cfg.npc_index or "", "reputation": cfg.reputation or "",
                "chosen": sorted(chosen), "file": self.table_file.exists(), "samples": samples,
                "backup": {"folder": str(folder), "last": time.strftime(
                    "%Y-%m-%d %H:%M", time.localtime(zips[-1].stat().st_mtime)) if zips else ""}}

    def change_settings(self, body: dict) -> dict:
        """{"set": {name: value}} or {"reset": [names]} or {"backup": true}."""
        if body.get("backup"):
            try:
                make_backup(self.data, self.table_file)
            except OSError as e:
                raise Problem(f"The backup could not be made: {e}") from None
            return self.settings()
        change, back = body.get("set", {}), body.get("reset", [])
        if not isinstance(change, dict) or not isinstance(back, list):
            raise Problem("Bad request.")
        group = {"kind", "host", "players"}
        if (group & set(change) or group & set(back)) and self.jobs.current():
            raise Problem("A recording is being worked on. Change the group when it is done.", 409)
        try:
            for k, v in change.items():
                choose(self.data, self.table_file, k, v)
            if back:
                take_back(self.data, *map(str, back))
            cfg = load_config(self.data, self.table_file)
        except (BadSetting, ValueError) as e:
            raise Problem(str(e)) from None
        self._use(cfg)
        if group & set(change) or group & set(back):
            self._open.clear()
            self._naming.clear()
            self._counts.clear()
        return self.settings()

    # ---- naming new voices ----

    def _naming_view(self, n: _Naming) -> dict:
        c = n.clip
        return {"clip": c and {"start": c.start, "end": c.end, "text": c.text},
                "asked": len(n.named), "undo": bool(n.named),
                "people": {p: self.lib.count(p) for p in self.members},
                "enough": Settings.of(self.cfg).min_clips}

    def naming(self, sid: str) -> dict:
        self._not_busy(sid)
        n = self._naming.get(sid)
        if n is None:
            sess = self.session(sid)
            if not sess.done("matched"):
                raise Problem("This recording has not been processed yet.")
            segs = load_segments(sess.matched)
            rnd = NamingRound(segs, load_embeddings(sess), self.lib, self.cfg,
                              exclude=answer_key_ids(sess.root, segs))
            n = self._naming[sid] = _Naming(rnd, segs, rnd.next(), [])
        return self._naming_view(n)

    def name_clip(self, sid: str, body: dict) -> dict:
        """person = a table member, or null to skip (two people, or can't tell)."""
        self.naming(sid)
        n, person = self._naming[sid], body.get("person")
        if n.clip is None:
            raise Problem("There are no more clips to name.")
        if person is not None and person not in self.members:
            raise Problem("Pick someone from the list.")
        if person is not None:
            self.lib.add(person, n.round.embs[n.clip.id])
        n.named.append((n.clip, person))
        n.clip = n.round.next()
        return self._naming_view(n)

    def undo_name(self, sid: str, body: dict) -> dict:
        self.naming(sid)
        n = self._naming[sid]
        if not n.named:
            raise Problem("There is nothing to undo.")
        seg, person = n.named.pop()
        if person is not None:
            self.lib.remove(person, n.round.embs[seg.id])
        n.round.put_back(n.clip)
        n.clip = seg
        return self._naming_view(n)

    def end_naming(self, sid: str, body: dict) -> dict:
        self.naming(sid)
        n, sess = self._naming.pop(sid), self.session(sid)
        rematch(sess, n.segments, self.lib, Settings.of(self.cfg))
        save_json(sess.matched, n.segments)
        return self.state()

    # ---- heavy work ----

    def _start(self, sid: str, args: list[str], name: str | None = None) -> dict:
        self._naming.pop(sid, None)
        try:
            self.jobs.start(sid, args, *([name] if name else []))
        except RuntimeError as e:
            raise Problem(str(e), 409) from None
        return self.state()

    def finish(self, sid: str, body: dict) -> dict:
        """Write the transcript, or refresh its roles after corrections."""
        if not self.session(sid).done("matched"):
            raise Problem("This recording has not been processed yet.")
        return self._start(sid, ["finish", sid, *(["--anyway"] if body.get("anyway") else [])])

    def resume(self, sid: str, body: dict) -> dict:
        sess = self.session(sid)
        source = sess.audio if sess.done("audio") else self._upload(sid)
        if source is None:
            raise Problem("The recording is missing. Add it again under a new name.")
        return self._start(sid, ["run", str(source), "--session", sid])

    def stop(self) -> dict:
        self.jobs.stop()
        return self.state()

    def new_id(self, name: str, filename: str) -> tuple[str, str]:
        ext = Path(filename).suffix.lower()
        if ext not in AUDIO_TYPES:
            raise Problem("That does not look like a recording. Use an m4a, mp3 or wav file.")
        sid = session_id_for((name.strip() or Path(filename).stem) + ext)
        if self.session(sid, must_exist=False).root.exists():
            raise Problem(f"{self.title(sid)} already exists. Give this one another name.", 409)
        if not self.members:
            raise Problem("First say who is in the group, in Settings.")
        if self.jobs.current():
            raise Problem("Another recording is being processed. Add this one when it is done.", 409)
        return sid, ext

    def receive(self, sid: str, ext: str, stream, length: int) -> None:
        """Copy an uploaded recording into data/uploads (removed once converted)."""
        folder = self.data / "uploads"
        folder.mkdir(parents=True, exist_ok=True)
        if shutil.disk_usage(folder).free < length * 3:
            raise Problem("There is not enough free disk space for this recording.")
        part, left = folder / f"{sid}{ext}.part", length
        try:
            with open(part, "wb") as f:
                while left:
                    block = stream.read(min(left, 1 << 20))
                    if not block:
                        raise Problem("The recording did not arrive complete. Try again.")
                    f.write(block)
                    left -= len(block)
            part.replace(folder / f"{sid}{ext}")
        finally:
            part.unlink(missing_ok=True)

    def add(self, sid: str) -> dict:
        self.session(sid, must_exist=False).root.mkdir(parents=True, exist_ok=True)
        return self.resume(sid, {})


class _Body:
    """An upload that can be read to its end even when it is refused: Windows drops
    the connection, and the reason with it, if we answer with data still unread."""

    def __init__(self, stream, length: int):
        self._stream, self._left = stream, length

    def read(self, n: int) -> bytes:
        block = self._stream.read(min(n, self._left))
        self._left -= len(block)
        return block

    def drain(self) -> None:
        while self._left and self.read(1 << 20):
            pass


_ACTIONS = {"review-start": App.review_start, "review-finish": App.review_finish, "answer": App.answer, "undo": App.undo, "name": App.name_clip,
            "name-undo": App.undo_name, "name-end": App.end_naming,
            "finish": App.finish, "resume": App.resume, "role": App.role,
            "summarize": App.summarize, "recheck": App.recheck, "key-start": App.key_start,
            "key-answer": App.key_answer, "key-undo": App.key_undo,
            "send": App.send}


def make_server(app: App, port: int) -> ThreadingHTTPServer:
    key, run = secrets.token_urlsafe(24), secrets.token_hex(8)     # the run is no secret: see /api/alive
    page = (Path(__file__).with_name("ui.html").read_text(encoding="utf-8")
            .replace("__KEY__", key).replace("__RUN__", run))
    policy = ("default-src 'none'; script-src 'unsafe-inline'; style-src 'unsafe-inline'; "
                    "connect-src 'self'; media-src 'self' blob:; img-src data:; base-uri 'none'; "
                    "form-action 'none'; frame-ancestors 'none'")

    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, *a) -> None:  # nothing about the table goes to the console
            pass

        def _send(self, status: int, body: bytes, kind: str) -> None:
            self.send_response(status)
            self.send_header("Content-Type", kind)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("Content-Security-Policy", policy)
            if self.close_connection:
                self.send_header("Connection", "close")
            self.end_headers()
            self.wfile.write(body)

        def _json(self, data, status: int = 200) -> None:
            self._send(status, json.dumps(data).encode(), "application/json")

        def _local(self) -> None:
            """Refuse other websites: a wrong Host is another site's name pointed at
            this computer; Sec-Fetch-Site is set by the browser itself."""
            here = self.server.server_address[1]
            if self.headers.get("Host") not in (f"127.0.0.1:{here}", f"localhost:{here}"):
                raise Problem("Not allowed.", 403)
            if self.headers.get("Sec-Fetch-Site", "none") not in ("none", "same-origin"):
                if urlsplit(self.path).path != "/":  # following a link to the page is fine
                    raise Problem("Not allowed.", 403)

        def _handle(self, fn) -> None:
            try:
                self._local()
                fn()
            except Problem as e:
                self._json({"error": str(e)}, e.status)
            except (ConnectionError, TimeoutError):
                self.close_connection = True  # the page went away
            except Exception as e:
                self._json({"error": f"Something went wrong ({type(e).__name__})."}, 500)

        def do_GET(self) -> None:
            self._handle(self._get)

        def do_POST(self) -> None:
            self.close_connection = True  # an unread body must not be taken for a request
            try:
                length = int(self.headers.get("Content-Length", ""))
            except ValueError:
                length = -1
            self.body = _Body(self.rfile, max(length, 0))
            self._handle(lambda: self._post(length))
            if length <= MAX_JSON:
                try:
                    self.body.drain()  # refused early: see _Body
                except OSError:
                    pass

        def _get(self) -> None:
            url = urlsplit(self.path)
            parts = [unquote(p) for p in url.path.split("/") if p]
            q = {k: v[-1] for k, v in parse_qs(url.query).items()}
            if not parts:
                return self._send(200, page.encode(), "text/html; charset=utf-8")
            if parts == ["api", "alive"]:   # without the lock: busy is not stopped
                return self._json({"run": run})
            if parts == ["api", "state"]:
                with app.lock:
                    out = app.state()
                return self._json(out)
            if len(parts) == 2 and parts[0] == "api" and parts[1] in (
                    "characters", "table", "settings", "asked", "recap", "continuity", "reputation"):
                with app.lock:
                    out = getattr(app, parts[1])()
                return self._json(out)
            if parts == ["api", "person"]:
                with app.lock:
                    out = app.person(q.get("who", ""))
                return self._json(out)
            if parts == ["api", "search"]:
                with app.lock:
                    out = app.search(q.get("q", ""), q.get("who", ""), q.get("order") == "oldest")
                return self._json(out)
            if len(parts) == 4 and parts[:2] == ["api", "sessions"]:
                sid, what = parts[2:]
                if what == "clip":
                    try:
                        a, b = float(q["start"]), float(q["end"])
                    except (KeyError, ValueError):
                        raise Problem("That is not a stretch of the recording.") from None
                    return self._send(200, app.clip(sid, a, b, "around" in q), "audio/wav")
                fn = {"transcript": app.transcript, "naming": app.naming,
                      "summary": app.summary, "review": app.review, "key": app.key}.get(what)
                if fn or what == "markdown":
                    with app.lock:
                        out = fn(sid) if fn else {"text": app.markdown(sid)}
                    return self._json(out)
            raise Problem("Not found.", 404)

        def _post(self, length: int) -> None:
            if not secrets.compare_digest(self.headers.get("X-Key", "").encode(), key.encode()):
                raise Problem("This page is out of date. Reload it.", 403)
            if length < 0:
                raise Problem("Bad request.")
            url = urlsplit(self.path)
            parts = [unquote(p) for p in url.path.split("/") if p]
            if parts == ["api", "recordings"]:
                q = {k: v[-1] for k, v in parse_qs(url.query).items()}
                body = self.body
                try:
                    with app.lock:
                        sid, ext = app.new_id(q.get("name", ""), q.get("file", ""))
                    app.receive(sid, ext, body, length)
                finally:
                    body.drain()
                with app.lock:
                    return self._json({"id": sid, **app.add(sid)})
            if length > MAX_JSON:
                raise Problem("Too long.", 413)
            try:
                body = json.loads(self.body.read(length) or b"{}")
            except ValueError:
                raise Problem("Bad request.") from None
            if not isinstance(body, dict):
                raise Problem("Bad request.")
            change = {"characters": app.note_character, "settings": app.change_settings,
                      "person": app.write_person, "recap": app.change_recap,
                      "continuity": app.change_continuity, "reputation": app.change_reputation}.get(parts[-1] if parts else "")
            if len(parts) == 2 and parts[0] == "api" and change:
                with app.lock:
                    return self._json(change(body))
            if parts == ["api", "ask"]:
                return self._json(app.ask(body))
            if parts == ["api", "brief"]:
                with app.lock:
                    return self._json(app.write_brief())
            if parts == ["api", "stop"]:
                with app.lock:
                    return self._json(app.stop())
            if len(parts) == 4 and parts[:2] == ["api", "sessions"] and parts[3] in _ACTIONS:
                with app.lock:
                    return self._json(_ACTIONS[parts[3]](app, parts[2], body))
            raise Problem("Not found.", 404)

    class Server(ThreadingHTTPServer):
        daemon_threads = True
        allow_reuse_address = False  # on Windows, True lets two servers share a port

    return Server(("127.0.0.1", port), Handler)


def keep_backups(data: Path, table: Path, stop: threading.Event) -> None:
    """A backup now and every few hours while the page is open, if anything changed."""
    while True:
        try:
            make_backup(data, table)
        except OSError:
            pass  # a full disk must not stop the page
        if stop.wait(BACKUP_EVERY_S):
            return


def serve(data: Path, table: Path, cfg: TableConfig, lib: VoiceLibrary, port: int,
          browser: bool, say) -> None:
    app = App(Path(data).resolve(), Path(table).resolve(), cfg, lib)
    server = make_server(app, port)
    url = f"http://127.0.0.1:{server.server_address[1]}/"
    say(f"tablescribe is open at {url}\nLeave this window open. Press Ctrl+C to close it.")
    stop = threading.Event()
    threading.Thread(target=keep_backups, args=(app.data, app.jobs.table, stop),
                     daemon=True).start()
    if browser:
        webbrowser.open(url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        stop.set()
        server.server_close()
    if app.jobs.current():
        say("A recording is still being processed in the background. "
            "Run `tablescribe ui` again to see it or stop it.")
