"""Each character's standing with each faction, kept as plain text the host can edit.

Only text in and text out: no files. The bullets under a character are what counts; the
totals next to them are worked out again on every edit. Anything that is not understood
stays exactly as it is. `obsidian/reputation.js` follows the same rules."""
from __future__ import annotations

import re
from dataclasses import dataclass, field

LOW, HIGH = -10, 10
EMPTY = "---\ntype: reputation\ncssclasses: [dmf-secret]\n---\n# Reputation #dm-only\n\n## Members\n"   # the class lets DM Focus blur it
_HEAD = re.compile(r"^(#{1,6})\s+(.*?)\s*$")
_WHO = re.compile(r"^[-*+]\s+\[\[([^\]|#]+)(?:[|#]([^\]]*))?\]\]\s*:?\s*(.*)$")
_BULLET = re.compile(r"^(\s+)[-*+]\s+(.*)$")
_SECRET = re.compile(r"^not known yet\s*:\s*", re.I)
_DEED = re.compile(r"^(?:\[Session\s+(\d+)\]\s*)?([+\-\u2212\u2013]?\d+)(?![\w.])"
                   r"(?:\s*\([+-]?\d+ to [+-]?\d+\))?\s*:?\s*(.*)$", re.I)
_TAG = re.compile(r"\s*#dm-only\b", re.I)
_AT = re.compile(r"\s*\((Session \d+(?:, \d+:\d\d:\d\d)?|\d+:\d\d:\d\d)\)$")
_TOTALS = re.compile(r"\s*\([+-]?\d+ to [+-]?\d+\)")
_STANDING = re.compile(r"^[+\-\u2212\u2013]?\d+(?:\s+(?:Hostile|Wary|Neutral|Liked|Trusted)\b)?", re.I)
GONE = "That line has changed in the note, so it was left alone."


class BrokenNote(ValueError):
    """A line that cannot be read stops changes to its faction. Shown to the user as is."""


@dataclass(frozen=True)
class Deed:
    session: int | None
    points: int
    text: str
    at: str = ""        # where to hear it: "1:12:30", or "Session 16, 2:05:44" if found out later
    known: bool = True
    line: int = -1      # counts from 0


@dataclass(frozen=True)
class Trouble:
    line: int           # counts from 1, as an editor shows it
    faction: str
    why: str


@dataclass
class Book:
    factions: dict[str, dict[str, list[Deed]]] = field(default_factory=dict)
    members: dict[str, list[tuple[str, bool]]] = field(default_factory=dict)
    broken: list[Trouble] = field(default_factory=list)
    unexplained: list[Trouble] = field(default_factory=list)
    heads: dict[str, list[int]] = field(default_factory=dict)              # faction -> heading lines
    who: dict[tuple[str, str], list[int]] = field(default_factory=dict)    # -> the character's lines


def standing(points: int) -> str:
    return ("Hostile" if points <= -7 else "Wary" if points <= -3 else "Neutral" if points <= 2
            else "Liked" if points <= 6 else "Trusted")


def _sign(n: int) -> str:
    return f"{n:+d}" if n else "0"


def _hold(n: int) -> int:
    return max(LOW, min(HIGH, n))


def total(deeds: list[Deed]) -> int:
    n = 0
    for d in deeds:
        n = _hold(n + d.points) if d.known else n
    return n


def _same(names, name: str) -> str | None:
    return next((n for n in names if n.casefold() == name.casefold()), None)


def _deed(body: str, line: int) -> Deed | None:
    secret = _SECRET.match(body)
    body = _TAG.sub("", body[secret.end():] if secret else body).strip()
    m = _DEED.match(body)
    if not m:
        return None
    at = _AT.search(m[3])
    return Deed(int(m[1]) if m[1] else None, int(re.sub("[\u2212\u2013]", "-", m[2])),
                (m[3][:at.start()] if at else m[3]).strip(), at[1] if at else "", not secret, line)


def parse(text: str) -> Book:
    book, faction, who, indent = Book(), None, None, 0
    for i, raw in enumerate(text.split("\n")):
        line = raw.rstrip("\r").lstrip("\ufeff")
        if head := _HEAD.match(line):
            who = None
            if len(head[1]) <= 2:
                name = _TAG.sub("", head[2]).strip()
                faction = None if len(head[1]) == 1 or not name else name
                if faction and faction.casefold() != "members":
                    faction = _same(book.factions, faction) or faction
                    book.factions.setdefault(faction, {})
                    book.heads.setdefault(faction, []).append(i)
            continue
        if not faction:
            continue
        m = _WHO.match(line)
        if faction.casefold() == "members":
            if m and (to := _TAG.sub("", m[3]).strip().strip("[]").split("|")[0].strip()):
                name = _same(book.members, m[1].strip()) or m[1].strip()
                book.members.setdefault(name, []).append((to, bool(_TAG.search(m[3]))))
            continue
        if m:
            who = _same(book.factions[faction], m[1].strip()) or m[1].strip()
            book.factions[faction].setdefault(who, [])
            book.who.setdefault((faction, who), []).append(i)
            indent = 0
            continue
        if line.strip() and not line[0].isspace():
            who = None
        b = _BULLET.match(line)
        if not who or not b:
            continue
        deep = len(b[1].expandtabs(4))
        indent = indent or deep
        if deep > indent:
            continue        # the host's own words under a deed
        deed = _deed(b[2], i)
        if deed is None:
            book.broken.append(Trouble(i + 1, faction, "There is no number that can be read on this line."))
            continue
        book.factions[faction][who].append(deed)
        if not deed.text:
            book.unexplained.append(Trouble(i + 1, faction, "This change has no reason."))
    return book


def _newline(text: str) -> str:
    return "\r\n" if "\r\n" in text else "\n"


def _insert(text: str, at: int, *new: str) -> str:
    """New lines before line `at`, with the line endings the note already has."""
    lines, cr = text.split("\n"), "\r" if _newline(text) == "\r\n" else ""
    if at >= len(lines):    # the last line had no line ending
        lines[-1] += cr
        return "\n".join([*lines, *(n + cr for n in new), ""])
    return "\n".join([*lines[:at], *(n + cr for n in new), *lines[at:]])


def _drop(text: str, at: int) -> str:
    lines = text.split("\n")
    return "\n".join(lines[:at] + lines[at + 1:])


def _line(text: str, at: int) -> str:
    return text.split("\n")[at].rstrip("\r")


def _section_end(text: str, start: int) -> int:
    """Just after the last line with words under the heading at `start`."""
    end, lines = start + 1, text.split("\n")
    for i in range(start + 1, len(lines)):
        head = _HEAD.match(lines[i].rstrip("\r"))
        if head and len(head[1]) <= 2:
            break
        if lines[i].strip():
            end = i + 1
    return end


def _members_at(text: str) -> int | None:
    return next((i for i, ln in enumerate(text.split("\n"))
                 if (h := _HEAD.match(ln.rstrip("\r"))) and len(h[1]) == 2
                 and _TAG.sub("", h[2]).strip().casefold() == "members"), None)


def add_faction(text: str, faction: str) -> str:
    if _same(parse(text).factions, faction):
        return text
    at = _members_at(text)
    if at is not None:
        return _insert(text, at, f"## {faction}", "")
    end = len(text.split("\n")) - (1 if text.endswith("\n") else 0)
    return _insert(text, end, *([""] if text.strip() else []), f"## {faction}")


def _find(text: str, faction: str, who: str) -> tuple[Book, str, str | None]:
    book = parse(text)
    name = _same(book.factions, faction)
    if name is None:
        raise ValueError(GONE)
    if bad := next((t for t in book.broken if t.faction == name), None):
        raise BrokenNote(f"{name} cannot be changed until line {bad.line} of the note is fixed. {bad.why}")
    return book, name, _same(book.factions[name], who)


def _retotal(text: str, faction: str) -> str:
    """Put right the totals in one faction. Points and words are never touched."""
    book, lines = parse(text), text.split("\n")
    for who, deeds in book.factions[faction].items():
        n = 0
        for d in deeds:
            if not d.known:
                continue
            was, n = n, _hold(n + d.points)
            m = re.match(r"^(\s*[-*+]\s+(?:\[Session\s+\d+\]\s*)?[+\-\u2212\u2013]?\d+)", lines[d.line], re.I)
            rest = lines[d.line][m.end():]
            old = _TOTALS.match(rest)
            lines[d.line] = f"{m[1]} ({_sign(was)} to {_sign(n)}){rest[old.end():] if old else rest}"
        for i in book.who[faction, who]:
            end = "\r" if lines[i].endswith("\r") else ""
            m = _WHO.match(lines[i].rstrip("\r"))
            old = _STANDING.match(m[3])
            rest = m[3][old.end():] if old else f" {m[3]}" if m[3] else ""
            link = lines[i][:lines[i].index("]]") + 2]
            lines[i] = f"{link}: {_sign(n)} {standing(n)}{rest}{end}"
    return "\n".join(lines)


def _place(text: str, deeds: list[Deed], heads: list[int], session: int | None) -> int:
    """The line a deed belongs before: after the last one of its session or an earlier one."""
    dated = [d for d in deeds if d.session is not None]
    before = [d for d in dated if session is None or d.session <= session]
    if session is None and deeds:
        before = deeds
    if dated and not before:
        return dated[0].line
    at = (before or deeds)[-1].line if deeds else heads[-1]
    lines = text.split("\n")
    deep = len(lines[at].expandtabs(4)) - len(lines[at].expandtabs(4).lstrip())
    at += 1
    while deeds and at < len(lines) and lines[at].strip() \
            and len(lines[at].expandtabs(4)) - len(lines[at].expandtabs(4).lstrip()) > deep:
        at += 1             # the host's own words under that deed stay with it
    return at


def _why(text: str) -> str:
    out = " ".join(_TAG.sub("", text).split())
    if not out:
        raise ValueError("Say why.")
    return out


def _write(d: Deed) -> str:
    head = f"[Session {d.session}] " if d.session is not None else ""
    body = f"{head}{_sign(d.points)}: {_why(d.text)}{f' ({d.at})' if d.at else ''}"
    return f"\t- {body}" if d.known else f"\t- Not known yet: {body} #dm-only"


def _put(text: str, faction: str, who: str, bullet: str, session: int | None) -> tuple[str, str]:
    book = parse(text)
    at = _place(text, book.factions[faction][who], book.who[faction, who], session)
    text = _retotal(_insert(text, at, bullet), faction)
    return text, _line(text, at)


def add_deed(text: str, faction: str, character: str, deed: Deed, label: str = "") -> tuple[str, str]:
    """The new note, and the bullet as it was written."""
    bullet = _write(deed)
    text = add_faction(text, faction)
    book, faction, who = _find(text, faction, character)
    if who is None:
        name = f"{character}|{label}" if label and label != character else character
        text = _insert(text, _section_end(text, book.heads[faction][0]), f"- [[{name}]]: 0 Neutral")
        who = character
    return _put(text, faction, who, bullet, deed.session)


def same_line(a: str, b: str) -> bool:
    """Whatever their totals say, which change when an earlier deed is added."""
    return _TOTALS.sub("", a, count=1).strip() == _TOTALS.sub("", b, count=1).strip()


def _locate(text: str, faction: str, character: str, line: str) -> tuple[str, str, Deed]:
    book, faction, who = _find(text, faction, character)
    found = [d for d in book.factions[faction].get(who, []) if same_line(_line(text, d.line), line)]
    if not found:
        raise ValueError(GONE)
    return faction, who, found[-1]


def find_out(text: str, faction: str, character: str, line: str, session: int, points: int,
             reason: str) -> tuple[str, str]:
    """The faction learns of a deed: its line gives way to one that counts from now on."""
    faction, who, old = _locate(text, faction, character, line)
    if old.known:
        raise ValueError("The faction already knows about that.")
    at = ", ".join(x for x in (f"Session {old.session}" if old.session is not None else "", old.at) if x)
    bullet = _write(Deed(session, points, reason, at))
    return _put(_drop(text, old.line), faction, who, bullet, session)


def take_back(text: str, faction: str, character: str, line: str, put_back: str = "") -> str:
    faction, who, deed = _locate(text, faction, character, line)
    text = _drop(text, deed.line)
    if put_back:
        old = _deed(_BULLET.match(put_back)[2], 0)
        return _put(text, faction, who, put_back, old.session)[0]
    return _retotal(text, faction)


def set_member(text: str, npc: str, factions: list[tuple[str, bool]]) -> str:
    """Which factions an NPC belongs to. The lines of everyone else stay as they are."""
    if _members_at(text) is None:
        end = len(text.split("\n")) - (1 if text.endswith("\n") else 0)
        text = _insert(text, end, *([""] if text.strip() else []), "## Members")
    start = _members_at(text)
    mine = [i for i in range(start + 1, _section_end(text, start))
            if (m := _WHO.match(_line(text, i))) and m[1].strip().casefold() == npc.casefold()]
    for i in reversed(mine):
        text = _drop(text, i)
    at = mine[0] if mine else _section_end(text, start)
    new = [f"- [[{npc}]]: {name}{' #dm-only' if secret else ''}" for name, secret in factions]
    return _insert(text, at, *new) if new else text
