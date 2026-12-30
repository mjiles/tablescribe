"""What the host decides about reputation, and what the page shows of it.

The note is always written before the decision is saved. If the program stops between the
two, accepting again finds the line in the note and only saves the decision."""
from __future__ import annotations

import re
from collections.abc import Callable
from pathlib import Path

from tablescribe.brief import recordings
from tablescribe.config import TableConfig
from tablescribe.reputation import (Deed, _hold, _same, _write, add_deed, find_out, parse, same_line, set_member,
                                    standing, take_back, total)
from tablescribe.reputation_suggest import items, load, save
from tablescribe.reputation_vault import _path as _note
from tablescribe.reputation_vault import (change, characters, factions, guess_members, link, nicknames, read,
                                          unlinked)
from tablescribe.send import place, session_number

MOST = 20       # points one change may have: enough to go from one end to the other
MAX_TEXT = 1000


def _points(n) -> int:
    if type(n) is not int or abs(n) > MOST:
        raise ValueError(f"Points must be a whole number from -{MOST} to {MOST}.")
    return n


def _why(text) -> str:
    if not isinstance(text, str) or not text.strip():
        raise ValueError("Say why.")
    if len(text) > MAX_TEXT:
        raise ValueError(f"Keep the reason under {MAX_TEXT} letters.")
    return text.strip()


def _session(n) -> int:
    if type(n) is not int or not 0 <= n <= 9999:
        raise ValueError("Give the number of the session.")
    return n


def _flag(v) -> bool:
    if type(v) is not bool:
        raise ValueError("Bad request.")
    return v


def _name(v) -> str:
    """A name that can be a heading and a link."""
    if not isinstance(v, str) or not v.strip() or len(v) > 80 or re.search(r"[\[\]|#^\r\n]", v):
        raise ValueError("Give a short name, without brackets, bars or #.")
    if v.strip().casefold() == "members":
        raise ValueError('"Members" is already the name of a part of the note.')
    return v.strip()


def _character(cfg: TableConfig, v) -> tuple[str, str]:
    """(name of the note, what the table calls them)"""
    short = {full: s for s, full in characters(cfg).items()}
    if v not in short:
        raise ValueError("There is no character by that name.")
    return v, short[v]


def _changed(data: Path, cfg: TableConfig, edit) -> str:
    """Change the note, and return the bullet that `edit` wrote or found."""
    line = ""

    def run(text: str) -> str:
        nonlocal line
        text, line = edit(text)
        return text
    change(data, _note(cfg), run)
    return line


def _done(state: dict, what: str, label: str, **more) -> None:
    state["last"] = {"what": what, "label": label, **more}


def _open_item(state: dict, key) -> dict:
    found = next((d for s in state["sessions"].values() for d in s["items"] if d["key"] == key), None)
    if found is None:
        raise ValueError("That suggestion is not there any more.")
    if found["state"] != "open":
        raise ValueError("That is already decided.")
    return found


def _add(data: Path, cfg: TableConfig, faction: str, character: str, deed: Deed, tries: list[str] | None = None) -> str:
    """`tries`: the bullets that this or an earlier try may have written. None for a change made by hand."""
    who, short = _character(cfg, character)
    names = nicknames(cfg)

    def edit(text: str) -> tuple[str, str]:
        book, lines = parse(text, names), text.split("\n")
        of = next((c for f, c in book.factions.items() if f.casefold() == faction.casefold()), {})
        for d in of.get(who, []):
            line = lines[d.line].rstrip("\r")
            if same_line(line, _write(deed)) or any(same_line(line, t) for t in tries or []):
                if tries is None:
                    raise ValueError("That is in the note already.")
                return text, line
        return add_deed(text, faction, who, deed, short, names)
    return _changed(data, cfg, edit)


def accept(data: Path, cfg: TableConfig, key, points, text, known) -> None:
    state = load(data)
    item = _open_item(state, key)
    deed = Deed(session_number(item["session"]), _points(points), _why(text), item["at"], _flag(known))
    item["tries"] = [*item.get("tries", []), _write(deed)]
    save(data, state)       # so that the next try finds what this one wrote, if it is stopped
    line = _add(data, cfg, item["faction"], item["character"], deed, item["tries"])
    item["state"] = "accepted"
    del item["tries"]
    _done(state, "accept", line.strip(" \t-"), key=key, faction=item["faction"], character=item["character"], line=line)
    save(data, state)


def reject(data: Path, key) -> None:
    state = load(data)
    item = _open_item(state, key)
    item["state"] = "rejected"
    _done(state, "reject", f"Rejected: {item['text']}", key=key)
    save(data, state)


def add_by_hand(data: Path, cfg: TableConfig, faction, character, session, points, text, known) -> None:
    deed = Deed(_session(session), _points(points), _why(text), "", _flag(known))
    faction = _name(faction)
    line = _add(data, cfg, faction, character, deed)
    state = load(data)
    _done(state, "add", line.strip(" \t-"), faction=faction, character=character, line=line)
    save(data, state)


def found_out(data: Path, cfg: TableConfig, faction, character, line, session, points, text) -> None:
    if not isinstance(line, str):
        raise ValueError("Bad request.")
    session, points, text = _session(session), _points(points), _why(text)
    faction, (who, _) = _name(faction), _character(cfg, character)
    names = nicknames(cfg)
    new = _changed(data, cfg, lambda t: find_out(t, faction, who, line, session, points, text, names))
    state = load(data)
    _done(state, "found", new.strip(" \t-"), faction=faction, character=who, line=new, put_back=line)
    save(data, state)


def undo(data: Path, cfg: TableConfig) -> None:
    """Take back the last thing that was decided here."""
    state = load(data)
    last = state.get("last")
    if not last:
        raise ValueError("There is nothing to undo.")
    if last.get("line"):
        names = nicknames(cfg)
        change(data, _note(cfg), lambda t: take_back(t, last["faction"], last["character"], last["line"],
                                                     last.get("put_back", ""), names))
    for s in state["sessions"].values():
        for d in s["items"]:
            if d["key"] == last.get("key"):
                d["state"] = "open"
    state["last"] = None
    save(data, state)


def set_factions(data: Path, cfg: TableConfig, npc, of, was=None) -> None:
    """`was` is what the page showed before the host changed it."""
    pairs = lambda v: isinstance(v, list) and all(isinstance(p, list) and len(p) == 2 for p in v)  # noqa: E731
    if not pairs(of) or not (was is None or pairs(was)):
        raise ValueError("Bad request.")
    npc, new = _name(npc), [(_name(f), _flag(secret)) for f, secret in of]

    def edit(text: str) -> str:
        members = parse(text).members
        if was is not None and [list(m) for m in members.get(_same(members, npc), [])] != was:
            raise ValueError(f"{npc} was changed in the note meanwhile, so nothing was saved. Look again.")
        return set_member(text, npc, new)
    change(data, _note(cfg), edit)


def link_notes(data: Path, cfg: TableConfig, names) -> None:
    """Only the notes the page listed."""
    if not isinstance(names, list):
        raise ValueError("Bad request.")
    link(data, cfg, [p for p in unlinked(cfg) if p.stem in names])


def _around(deeds: list[Deed], session: int | None) -> tuple[int, list[int]]:
    """The total just before a new deed of this session, and the points that come after it."""
    dated = [i for i, d in enumerate(deeds) if d.session is not None]
    before = [i for i in dated if session is None or deeds[i].session <= session]
    at = before[-1] + 1 if before else dated[0] if dated else len(deeds)
    at = len(deeds) if session is None else at
    return total(deeds[:at]), [d.points for d in deeds[at:] if d.known]


def _heard(data: Path, cfg: TableConfig, d: Deed, title: Callable[[str], str]) -> dict | None:
    m = re.fullmatch(r"(?:Session (\d+), )?(\d+:\d\d:\d\d)", d.at)
    number = int(m[1]) if m and m[1] else d.session
    got = place(data, number, m[2], cfg) if m and number is not None else None
    return {"session": got[0], "start": got[1], "title": title(got[0])} if got else None


def view(data: Path, cfg: TableConfig, title: Callable[[str], str]) -> dict:
    """Everything the Reputation page shows."""
    text = read(cfg)
    book, lines, state = parse(text, nicknames(cfg)), text.split("\n"), load(data)
    bad = {t.faction for t in book.broken}
    names = [f.name for f in factions(cfg)]
    names += [f for f in book.factions if f.casefold() not in {n.casefold() for n in names}]
    table = {f: {who: {"total": total(ds), "standing": standing(total(ds)), "deeds": [
        {"session": d.session, "points": d.points, "text": d.text, "known": d.known,
         "line": lines[d.line].rstrip("\r"), "from": _heard(data, cfg, d, title)} for d in reversed(ds)]}
        for who, ds in of.items()} for f, of in book.factions.items()}
    waiting = []
    for d in items(data):
        if d["state"] != "open":
            continue
        of = next((f for f in book.factions if f.casefold() == d["faction"].casefold()), None)
        prior, later = _around(book.factions.get(of, {}).get(d["character"], []), session_number(d["session"]))
        after = _hold(prior + d["points"]) if d["known"] else prior
        for p in later:
            after = _hold(after + p)
        waiting.append({**d, "title": title(d["session"]), "prior": prior, "later": later,
                        "total_after": None if of in bad else after})
    seen = [sid for sid in recordings(data, cfg)]
    last = [n for sid in seen if (n := session_number(sid)) is not None]
    members = {n.casefold() for n in book.members}
    trouble = lambda ts: [{"line": t.line, "faction": t.faction, "why": t.why} for t in ts]  # noqa: E731
    return {"ready": True, "characters": [{"name": full, "short": s} for s, full in characters(cfg).items()],
            "factions": names, "open": waiting, "table": table, "members": book.members,
            "guesses": {n: of for n, of in guess_members(cfg).items() if n.casefold() not in members},
            "unlinked": [p.stem for p in unlinked(cfg)], "broken": trouble(book.broken),
            "unexplained": trouble(book.unexplained), "undo": (state.get("last") or {}).get("label"),
            "last_session": max(last, default=0), "recordings": len(seen),
            "read": sum(sid in state["sessions"] for sid in seen)}
