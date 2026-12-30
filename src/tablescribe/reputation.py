"""Each character's standing with each faction, kept as plain text the host can edit.

Only text in and text out: no files. The bullets under a character are what counts; the
totals next to them are worked out again on every edit. Anything that is not understood
stays exactly as it is. `obsidian/reputation.js` follows the same rules."""
from __future__ import annotations

import re
from collections import Counter
from dataclasses import dataclass, field, replace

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
_POINTS = re.compile(r"^\s*[-*+]\s+(?:not known yet\s*:\s*)?(?:\[Session\s+\d+\]\s*)?[+\-\u2212\u2013]?\d+", re.I)
_LOOSE = re.compile(r"^\s*[-*+]?\s*(?:not known yet\s*:\s*)?\[Session\s+\d+\]\s*[+\-\u2212\u2013]\d", re.I)
_STANDING = re.compile(r"^[+\-\u2212\u2013]?\d+(?![\w.])(?:\s+(?:Hostile|Wary|Neutral|Liked|Trusted)\b)?", re.I)
GONE = "That line has changed in the note, so it was left alone."
TANGLED = "Your own lines are too close to that one to change it safely. Change it in Obsidian."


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
    secret: set[str] = field(default_factory=set)      # factions with #dm-only on their heading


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


def _full(name: str, names: dict[str, str] | None) -> str:
    return (names or {}).get(name.casefold(), name)


def _deed(body: str, line: int) -> Deed | None:
    secret = _SECRET.match(body)
    body = _TAG.sub("", body[secret.end():] if secret else body).strip()
    m = _DEED.match(body)
    if not m:
        return None
    at = _AT.search(m[3])
    return Deed(int(m[1]) if m[1] else None, int(re.sub("[\u2212\u2013]", "-", m[2])),
                (m[3][:at.start()] if at else m[3]).strip(), at[1] if at else "", not secret, line)


def _linked(m: re.Match) -> str:
    """The note a link goes to, without the folders in front of it."""
    return m[1].strip().rsplit("/", 1)[-1].strip()


def parse(text: str, names: dict[str, str] | None = None) -> Book:
    """`names` says which short names (in small letters) are which character's note."""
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
                    if _TAG.search(head[2]):
                        book.secret.add(faction)
            continue
        if not faction:
            continue
        m = _WHO.match(line)
        if faction.casefold() == "members":
            if m and (to := _TAG.sub("", m[3]).strip().strip("[]").split("|")[0].strip()):
                name = _same(book.members, _linked(m)) or _linked(m)
                book.members.setdefault(name, []).append((to, bool(_TAG.search(m[3]))))
            continue
        if m:
            who = _full(_linked(m), names)
            who = _same(book.factions[faction], who) or who
            book.factions[faction].setdefault(who, [])
            book.who.setdefault((faction, who), []).append(i)
            indent = 0
            continue
        if line.strip() and not line[0].isspace():
            who = None
        b = _BULLET.match(line)
        if not who or not b:
            if _LOOSE.match(line):
                book.broken.append(Trouble(i + 1, faction, "This change is not a bullet, indented under a character."))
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
        lines[-1] = lines[-1].rstrip("\r") + cr
        return "\n".join([*lines, *(n + cr for n in new), ""])
    return "\n".join([*lines[:at], *(n + cr for n in new), *lines[at:]])


def _drop(text: str, at: int, end: int | None = None) -> str:
    """Without the lines from `at` to just before `end`."""
    lines = text.split("\n")
    left = "\n".join(lines[:at] + lines[at + 1 if end is None else end:])
    return left.rstrip("\r") if left.endswith("\r") else left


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
                 if (h := _HEAD.match(ln.rstrip("\r").lstrip("\ufeff"))) and len(h[1]) == 2
                 and _TAG.sub("", h[2]).strip().casefold() == "members"), None)


def add_faction(text: str, faction: str) -> str:
    if _same(parse(text).factions, faction):
        return text
    at = _members_at(text)
    if at is not None:
        return _insert(text, at, f"## {faction}", "")
    end = len(text.split("\n")) - (1 if text.endswith("\n") else 0)
    return _insert(text, end, *([""] if text.strip() else []), f"## {faction}")


def _find(text: str, faction: str, who: str, names=None) -> tuple[Book, str, str | None]:
    book = parse(text, names)
    name = _same(book.factions, faction)
    if name is None:
        raise ValueError(GONE)
    if bad := next((t for t in book.broken if t.faction == name), None):
        raise BrokenNote(f"{name} cannot be changed until line {bad.line} of the note is fixed. {bad.why}")
    return book, name, _same(book.factions[name], _full(who, names))


def _width(line: str) -> int:
    return len(_lead(line).expandtabs(4))


def _lead(line: str) -> str:
    return line[:len(line) - len(line.lstrip())]


def _below(text: str, at: int) -> int:
    """Just after the host's own words under the deed on line `at`."""
    lines, end = text.split("\n"), at + 1
    while end < len(lines) and lines[end].strip() and _width(lines[end]) > _width(lines[at]):
        end += 1
    return end


def _checked(old: str, new: str, names, minus: list, plus: list) -> str:
    """The new text, if nothing but these deeds changed in it: (faction, character, deed)."""
    def deeds(text: str) -> Counter:
        return Counter((f, who, replace(d, line=-1)) for f, of in parse(text, names).factions.items()
                       for who, ds in of.items() for d in ds)
    if deeds(new) != deeds(old) - Counter(minus) + Counter(plus) \
            or len(parse(new, names).broken) != len(parse(old, names).broken):
        raise ValueError(TANGLED)
    return new


def _retotal(text: str, faction: str, only: str, names=None) -> str:
    """Put right the totals in one faction. Points and words are never touched, nor is
    anyone without a deed, except `only`."""
    book, lines = parse(text, names), text.split("\n")
    for who, deeds in book.factions[faction].items():
        if not deeds and who != only:
            continue
        n = 0
        for d in deeds:
            if not d.known:
                continue
            was, n = n, _hold(n + d.points)
            m = _POINTS.match(lines[d.line])
            if not m:
                continue
            rest = lines[d.line][m.end():]
            old = _TOTALS.match(rest)
            lines[d.line] = f"{m[0]} ({_sign(was)} to {_sign(n)}){rest[old.end():] if old else rest}"
        for i in book.who[faction, who]:
            end = "\r" if lines[i].endswith("\r") else ""
            m = _WHO.match(lines[i].rstrip("\r"))
            old = _STANDING.match(m[3])
            rest = m[3][old.end():] if old else f" {m[3]}" if m[3] else ""
            link = lines[i][:lines[i].index("]]") + 2]
            lines[i] = f"{link}: {_sign(n)} {standing(n)}{rest}{end}"
    return "\n".join(lines)


def _place(text: str, deeds: list[Deed], heads: list[int], session: int | None) -> tuple[int, int | None]:
    """The line a deed belongs before, after the last one of its session or an earlier one,
    and the deed it stands next to."""
    dated = [d for d in deeds if d.session is not None]
    before = [d for d in dated if session is None or d.session <= session]
    if session is None and deeds:
        before = deeds
    if dated and not before:
        return dated[0].line, dated[0].line
    if not deeds:
        return heads[-1] + 1, None
    at = (before or deeds)[-1].line
    return _below(text, at), at


def _why(text: str) -> str:
    out = " ".join(_TAG.sub("", text).split())
    if not out:
        raise ValueError("Say why.")
    return out


def _write(d: Deed) -> str:
    head = f"[Session {d.session}] " if d.session is not None else ""
    body = f"{head}{_sign(d.points)}: {_why(d.text)}{f' ({d.at})' if d.at else ''}"
    return f"\t- {body}" if d.known else f"\t- Not known yet: {body} #dm-only"


def _put(text: str, faction: str, who: str, bullet: str, session: int | None, names=None,
         words: list[str] = ()) -> tuple[str, str]:
    """`words` are the host's own lines that belong under the bullet."""
    book = parse(text, names)
    at, near = _place(text, book.factions[faction][who], book.who[faction, who], session)
    if near is not None:
        bullet = _lead(_line(text, near)) + bullet.lstrip()
    text = _retotal(_insert(text, at, bullet, *words), faction, who, names)
    return text, _line(text, at)


def _read_bullet(bullet: str) -> Deed:
    return _deed(_BULLET.match(bullet)[2], -1)


def add_deed(text: str, faction: str, character: str, deed: Deed, label: str = "",
             names: dict[str, str] | None = None) -> tuple[str, str]:
    """The new note, and the bullet as it was written."""
    bullet, old = _write(deed), text
    text = add_faction(text, faction)
    book, faction, who = _find(text, faction, character, names)
    if who is None:
        name = f"{character}|{label}" if label and label != character else character
        text = _insert(text, _section_end(text, book.heads[faction][0]), f"- [[{name}]]: 0 Neutral")
        who = _full(character, names)
    text, line = _put(text, faction, who, bullet, deed.session, names)
    return _checked(old, text, names, [], [(faction, who, _read_bullet(bullet))]), line


def same_line(a: str, b: str) -> bool:
    """Whatever their totals say, which change when an earlier deed is added."""
    def bare(line: str) -> str:
        m = _POINTS.match(line)
        return (m[0] + _TOTALS.sub("", line[m.end():], count=1) if m and _TOTALS.match(line[m.end():]) else line).strip()
    return bare(a) == bare(b)


def _locate(text: str, faction: str, character: str, line: str, names) -> tuple[str, str, Deed]:
    book, faction, who = _find(text, faction, character, names)
    found = [d for d in book.factions[faction].get(who, []) if same_line(_line(text, d.line), line)]
    if not found:
        raise ValueError(GONE)
    return faction, who, found[-1]


def _swap(text: str, faction: str, who: str, old: Deed, bullet: str, names) -> tuple[str, str]:
    """One bullet for another. What the host wrote under the old one moves along."""
    lines, end = text.split("\n"), _below(text, old.line)
    words = [ln.rstrip("\r") for ln in lines[old.line + 1:end]]
    new = _read_bullet(bullet)
    out, line = _put(_drop(text, old.line, end), faction, who, bullet, new.session, names, words)
    return _checked(text, out, names, [(faction, who, replace(old, line=-1))], [(faction, who, new)]), line


def find_out(text: str, faction: str, character: str, line: str, session: int, points: int,
             reason: str, names: dict[str, str] | None = None) -> tuple[str, str]:
    """The faction learns of a deed: its line gives way to one that counts from now on."""
    faction, who, old = _locate(text, faction, character, line, names)
    if old.known:
        raise ValueError("The faction already knows about that.")
    at = ", ".join(x for x in (f"Session {old.session}" if old.session is not None else "", old.at) if x)
    bullet = _lead(_line(text, old.line)) + _write(Deed(session, points, reason, at)).lstrip()
    return _swap(text, faction, who, old, bullet, names)


def take_back(text: str, faction: str, character: str, line: str, put_back: str = "",
              names: dict[str, str] | None = None) -> str:
    faction, who, deed = _locate(text, faction, character, line, names)
    if put_back:
        return _swap(text, faction, who, deed, put_back, names)[0]
    if _below(text, deed.line) > deed.line + 1:
        raise ValueError("You have written under that line, so it was left alone. Take it out in Obsidian.")
    out = _retotal(_drop(text, deed.line), faction, who, names)
    return _checked(text, out, names, [(faction, who, replace(deed, line=-1))], [])


def set_member(text: str, npc: str, factions: list[tuple[str, bool]]) -> str:
    """Which factions an NPC belongs to. The lines of everyone else stay as they are."""
    if _members_at(text) is None:
        end = len(text.split("\n")) - (1 if text.endswith("\n") else 0)
        text = _insert(text, end, *([""] if text.strip() else []), "## Members")
    start = _members_at(text)
    mine = [i for i in range(start + 1, _section_end(text, start))
            if (m := _WHO.match(_line(text, i))) and _linked(m).casefold() == npc.casefold()]
    for i in reversed(mine):
        text = _drop(text, i)
    at = mine[0] if mine else _section_end(text, start)
    new = [f"- [[{npc}]]: {name}{' #dm-only' if secret else ''}" for name, secret in factions]
    return _insert(text, at, *new) if new else text
