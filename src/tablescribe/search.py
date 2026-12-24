"""Find words in every finished session, on this computer.

Lines are short and people finish each other's sentences, so the words of a search only
have to be said close together, not on one line. The transcriber mishears made-up names,
so words that sound like the one asked for are offered, never mixed in unasked."""
from __future__ import annotations

import re
from bisect import bisect_left
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from difflib import SequenceMatcher
from pathlib import Path

from tablescribe.characters import load_notes
from tablescribe.models import Segment, load_segments
from tablescribe.send import parts_of, session_number

NEAR_S = 20.0       # words this close belong to one search result
SPELLED = 0.8       # this alike in letters: maybe the same name misheard
SOUNDS = 0.6        # less alike will do for a name (a capital) with the same consonants
MIN_LETTERS = 4     # shorter words are alike by accident
COMMON = 200        # a word said more often than this needs no other spellings
RARE = 30           # and one said more often than this is a word of its own
OFFERS = 6

_WORD = re.compile(r"[^\W_]+(?:['\u2019][^\W_]+)*")
_PART = re.compile(r'"([^"]*)"|([^\s"]+)')
_CODES = {c: n for n, group in enumerate(("bfpvw", "cgjkqsxz", "dt", "l", "mn", "r")) for c in group}


def _plain(w: str) -> str:
    w = w.lower().replace("\u2019", "'")
    return w[:-2] if w.endswith("'s") else w


def _forms(w: str) -> list[str]:
    return [w, w + "s", w + "es", w + "ed", w + "ing", *([w[:-1] + "ies"] if w.endswith("y") else [])]


def _sound(w: str) -> str:
    """The consonants, alike-sounding ones the same, so "Carl" and "Karl" agree."""
    out = ""
    for c in w:
        n = _CODES.get(c)
        if n is not None and not out.endswith(str(n)):
            out += str(n)
    return out


@dataclass
class Moment:
    session: str
    lines: list[tuple[Segment, list[tuple[int, int]]]]  # with where in the text to mark


@dataclass
class Found:
    moments: list[Moment] = field(default_factory=list)
    total: int = 0                     # moments, before the limit
    sessions: int = 0
    alike: list[dict] = field(default_factory=list)   # {"word", "for", "count"}
    voices: list[dict] = field(default_factory=list)  # characters of that name: {"name", "count"}


class _Recording:
    def __init__(self, segments: list[Segment]):
        self.lines = segments
        self.words = [[(_plain(m.group()), m.start(), m.end()) for m in _WORD.finditer(s.text)]
                      for s in segments]
        self.where: dict[str, set[int]] = defaultdict(set)
        self.count: Counter = Counter()
        self.capital: Counter = Counter()
        for i, ws in enumerate(self.words):
            for w, a, _ in ws:
                self.where[w].add(i)
                self.count[w] += 1
                self.capital[w] += segments[i].text[a].isupper()
        self.vocabulary = sorted(self.where)

    def starting(self, w: str) -> list[str]:
        """Every word that starts with `w`."""
        at, out = bisect_left(self.vocabulary, w), []
        while at < len(self.vocabulary) and self.vocabulary[at].startswith(w):
            out.append(self.vocabulary[at])
            at += 1
        return out

    def marks(self, phrase: list[str], whole: bool) -> dict[int, list[tuple[int, int]]]:
        """Line -> where the phrase is. Its last word may have an ending ("grimoires"),
        or go on in any way if `whole` is false."""
        last = set(_forms(phrase[-1]) if whole else self.starting(phrase[-1]))
        near = set().union(*(self.where.get(w, ()) for w in (last if len(phrase) == 1 else phrase[:1])))
        out: dict[int, list[tuple[int, int]]] = {}
        for i in near:
            ws = self.words[i]
            for k in range(len(ws) - len(phrase) + 1):
                part = [w for w, _, _ in ws[k:k + len(phrase)]]
                if part[:-1] == phrase[:-1] and part[-1] in last:
                    out.setdefault(i, []).append((ws[k][1], ws[k + len(phrase) - 1][2]))
        return out


class Library:
    """Every finished transcript, read again only when it changes."""

    def __init__(self, data: Path, order: list[str] = ()):
        self.data, self.order = Path(data), list(order)
        self._read: dict[str, tuple[int, _Recording]] = {}

    def recordings(self) -> list[tuple[str, _Recording]]:
        """In the order they were played."""
        now = {}
        for path in (self.data / "sessions").glob("*/labeled.json"):
            sid, stamp = path.parent.name, path.stat().st_mtime_ns
            was = self._read.get(sid)
            now[sid] = was if was and was[0] == stamp else (stamp, _Recording(load_segments(path)))
        self._read = now
        numbers = {sid: session_number(sid) for sid in now}
        place = {}
        for n in {n for n in numbers.values() if n is not None}:
            one = next(s for s, x in numbers.items() if x == n)
            place.update({s: (n, i, s) for i, s in enumerate(parts_of(self.data, one, self.order))})
        return [(s, now[s][1]) for s in sorted(now, key=lambda s: place.get(s, (-1, 0, s)))]

    def search(self, text: str, who: str = "", oldest_first: bool = False,
               limit: int = 100) -> Found:
        """Moments where every word of `text` is said. "Quoted words" must follow each
        other; karl/carl takes either. `who` is a person at the table, or "npc:Name" for
        the DM as that character."""
        terms = _terms(text)
        same = {k.casefold(): v.casefold() for k, v in load_notes(self.data)["same"].items()}

        def character(s: Segment) -> str:
            name = s.role[4:].casefold() if (s.role or "").startswith("npc:") else ""
            return same.get(name, name)

        wanted = same.get(who[4:].casefold(), who[4:].casefold()) if who.startswith("npc:") else None
        everything = self.recordings()
        # "flint" is said, so "flintlock" is not meant; "gri" is not, so it is a start
        whole = {w for t in terms for phrase in t for w in phrase[-1:]
                 if any(w in rec.count for _, rec in everything)}
        out, voices = Found(), Counter()
        spelled: dict[str, Counter] = defaultdict(Counter)
        for sid, rec in everything if oldest_first else self._newest_first(everything):
            for s in rec.lines:
                if (s.role or "").startswith("npc:"):
                    voices[character(s)] += 1
                    spelled[character(s)][s.role[4:]] += 1
            hits = _together(rec, terms, whole)
            if hits is None:  # no words asked for: all this person said
                hits = {i: [] for i in range(len(rec.lines))} if who else {}
            if who:
                hits = {i: m for i, m in hits.items()
                        if (character(rec.lines[i]) == wanted if wanted is not None
                            else who in people(rec.lines[i]))}
            found = _moments(sid, rec, hits)
            out.total += len(found)
            out.sessions += bool(found)
            out.moments += found[:max(0, limit - len(out.moments))]
        asked = {w for t in terms for phrase in t for w in phrase if len(w) >= MIN_LETTERS}
        out.voices = [{"name": max(spelled[k], key=lambda x: (spelled[k][x], x[0].isupper())), "count": n}
                      for k, n in voices.most_common()
                      if asked & {_plain(w) for w in _WORD.findall(k)}][:3]
        out.alike = _alike(terms, [rec for _, rec in everything])
        return out

    @staticmethod
    def _newest_first(recs: list[tuple[str, _Recording]]) -> list[tuple[str, _Recording]]:
        """The latest session first, but its parts still in the order they were played."""
        return sorted(recs, key=lambda r: -(session_number(r[0]) or -1))


def people(s: Segment) -> list[str]:
    """Everyone known to be talking on a line."""
    for f in s.flags:
        if f.startswith("crosstalk-confirmed:"):
            return f.split(":", 1)[1].split(",")
    return [s.person] if s.person else []


def _terms(text: str) -> list[list[list[str]]]:
    """Each term is a list of alternatives; each alternative is words in a row."""
    out = []
    for quoted, bare in _PART.findall(re.sub("[\u201c\u201d]", '"', text)):
        if quoted:
            options = [[_plain(w) for w in _WORD.findall(quoted)]]
        else:
            options = [[_plain(w) for w in _WORD.findall(x)] for x in bare.split("/")]
        if options := [o for o in options if o]:
            out.append(options)
    return out


def _together(rec: _Recording, terms, whole: set[str]) -> dict[int, list[tuple[int, int]]] | None:
    """Lines with any of the terms where all the others are said nearby."""
    if not terms:
        return None
    each = []
    for options in terms:
        marks: dict[int, list[tuple[int, int]]] = {}
        for phrase in options:
            for i, m in rec.marks(phrase, phrase[-1] in whole).items():
                marks.setdefault(i, []).extend(m)
        each.append(marks)
    times = [sorted(rec.lines[i].start for i in m) for m in each]

    def near(ts: list[float], t: float) -> bool:
        k = bisect_left(ts, t - NEAR_S)
        return k < len(ts) and ts[k] <= t + NEAR_S

    out: dict[int, list[tuple[int, int]]] = {}
    for marks in each:
        for i, m in marks.items():
            if all(near(ts, rec.lines[i].start) for ts in times):
                out.setdefault(i, []).extend(m)
    return out


def _moments(sid: str, rec: _Recording, hits: dict[int, list[tuple[int, int]]]) -> list[Moment]:
    out: list[Moment] = []
    last = None
    for i in sorted(hits):
        s = rec.lines[i]
        if last is None or s.start - last > NEAR_S:
            out.append(Moment(sid, []))
        out[-1].lines.append((s, _merged(hits[i])))
        last = s.end
    return out


def _merged(marks: list[tuple[int, int]]) -> list[tuple[int, int]]:
    out: list[tuple[int, int]] = []
    for a, b in sorted(marks):
        if out and a <= out[-1][1]:
            out[-1] = (out[-1][0], max(b, out[-1][1]))
        else:
            out.append((a, b))
    return out


def _alike(terms, recs: list[_Recording]) -> list[dict]:
    """Words in the transcripts that may be one of the searched words, misheard."""
    count, capital = Counter(), Counter()
    for r in recs:
        count.update(r.count)
        capital.update(r.capital)
    asked = [phrase[0] for t in terms for phrase in t if len(phrase) == 1]
    known = {f for a in asked for f in (_forms(a) if a in count else [v for v in count if v.startswith(a)])}
    best: dict[str, tuple[float, str]] = {}
    for w in asked:
        said = count[w]
        if len(w) < MIN_LETTERS or said > COMMON:
            continue
        sound, m = _sound(w), SequenceMatcher(b=w)
        for v, n in count.items():
            if len(v) < MIN_LETTERS or v in known or n > RARE:
                continue
            m.set_seq1(v)
            if m.real_quick_ratio() < SOUNDS or m.quick_ratio() < SOUNDS:
                continue
            r = m.ratio()
            same = _sound(v) == sound
            if (r >= SPELLED or same and r >= SOUNDS and capital[v] > n / 2) and r + same > best.get(v, (0, ""))[0]:
                best[v] = (r + same, w)
    top = sorted(best, key=lambda v: (-best[v][0], v))[:OFFERS]
    return [{"word": v, "for": best[v][1], "count": count[v]} for v in top]
