"""Role pass: who each line is *as* (narration, NPC, PC, ooc), from text only.

Only transcript text is sent to Claude Code headless; never audio. The pass never
changes `person`, never decides who the DM is (that comes from config), never
changes a confirmed segment's text or an existing confirmed role (a confirmed line
with no role only gets one), and a bad reply leaves the transcript unchanged apart
from an "unclear-role" flag so the step can simply be re-run.
"""
from __future__ import annotations

import difflib
import json
import re
import shutil
import subprocess
import tempfile
import warnings
from dataclasses import replace
from typing import Callable, Protocol

from tablescribe.config import TableConfig
from tablescribe.models import Segment

UNCLEAR = "unclear-role"
CONTEXT_LINES = 10
MAX_CONSECUTIVE_FAILURES = 3


class ClaudeRunner(Protocol):
    def __call__(self, prompt: str) -> str: ...


def claude_available() -> bool:
    return shutil.which("claude") is not None


def _unwrap_envelope(stdout: str) -> str:
    """Pull the reply text out of `claude -p --output-format json` output."""
    try:
        data = json.loads(stdout)
    except json.JSONDecodeError as e:
        raise RuntimeError(f"claude output was not JSON: {e}") from e
    if not isinstance(data, dict):
        raise RuntimeError("claude output was not a JSON object")
    if data.get("is_error"):
        raise RuntimeError(f"claude reported an error: "
                           f"{data.get('result') or data.get('subtype') or 'unknown'}")
    if not isinstance(data.get("result"), str):
        raise RuntimeError("claude JSON had no text result")
    return data["result"]


class ClaudeCodeRunner:
    """Runs `claude -p --output-format json`; the prompt goes on stdin (no argv limit).

    Locked down: transcript text is untrusted, so no tools, no MCP, no slash commands,
    no saved session, and an empty temp directory as cwd (never the project, which
    holds private data). The installed CLI has no --max-turns; with no tools it
    answers in a single turn anyway.
    """

    def __init__(self, model: str | None = None, timeout: float = 600):
        self.model = model
        self.timeout = timeout

    def build_command(self) -> list[str]:
        exe = shutil.which("claude") or "claude"
        cmd = [exe, "-p", "--output-format", "json", "--tools", "",
               "--no-session-persistence", "--strict-mcp-config", "--disable-slash-commands"]
        if self.model:
            cmd += ["--model", self.model]
        return cmd

    def __call__(self, prompt: str) -> str:
        with tempfile.TemporaryDirectory(prefix="tablescribe-roles-") as cwd:
            proc = subprocess.run(self.build_command(), input=prompt, capture_output=True,
                                  text=True, encoding="utf-8", timeout=self.timeout, cwd=cwd)
        if proc.returncode != 0:
            raise RuntimeError(f"claude exited {proc.returncode}: {proc.stderr.strip()[:300]}")
        return _unwrap_envelope(proc.stdout)


def _line(s: Segment) -> str:
    return f"{s.id} | {s.person or 'unknown'} | {s.text}"


def build_prompt(segments: list[Segment], cfg: TableConfig,
                 context: list[Segment] | None = None) -> str:
    players = "\n".join(f"- {p} plays {pc}" for p, pc in cfg.players.items()) or "- (none)"
    glossary = ", ".join(cfg.glossary) or "(none)"
    ctx = ""
    if context:
        ctx = ("CONTEXT (earlier lines, for understanding only; do NOT return these):\n"
               + "\n".join(_line(s) for s in context) + "\n\n")
    return (
        "You label lines of a tabletop role-playing session transcript. Use the text only.\n"
        f"The DM is {cfg.host}. Players and their characters:\n{players}\n"
        f"Known names (correct misspellings of these only): {glossary}\n\n"
        "Each input line is `id | person | text`. For every line give a role:\n"
        '- "narration": the DM describing the world\n'
        '- "npc:<Name>": the DM speaking as a non-player character\n'
        '- "pc:<Name>": a player speaking as their own character, or saying what their '
        'character does\n'
        '- "ooc": out-of-character talk\n'
        '- "unclear": cannot tell\n'
        "How to tell them apart:\n"
        "- A player saying what their character does, tries or says counts as pc, even in "
        'first person and casual words ("I grab him and spin him around", "I open the door", '
        '"I pull the lever all the way down").\n'
        "- ooc is only talk about the game itself (dice and rolls, rules, checks, who goes "
        "next, recaps of last session) and real life (snacks, jokes, scheduling).\n"
        "- The DM often slips into a character's voice without announcing it. A DM line "
        "spoken in first person by someone in the scene, to the characters, is "
        "npc:<Name>, with the name taken from context (an earlier \"and Grimsby is like...\", who "
        "the players are talking to). If the character has no name, describe them briefly, "
        'for example "npc:guard".\n'
        f"Only {cfg.host} (the DM) may have narration or npc roles. A player's line can only be "
        "pc:<their own character>, ooc or unclear. Lines whose person is `unknown` can only be "
        "unclear. Never guess who is speaking and never change the person.\n"
        "Keep the text exactly as given; change it only to correct the spelling of a known name.\n"
        'Reply with ONLY a JSON array: [{"id": int, "role": str, "text": str}], one entry per '
        "input line.\n\n"
        f"{ctx}LINES:\n" + "\n".join(_line(s) for s in segments) + "\n"
    )


def _allowed(seg: Segment, cfg: TableConfig) -> tuple[set[str], str | None]:
    """(fixed allowed roles, allowed prefix) for this segment's speaker."""
    if seg.person is None:
        return {"unclear"}, None
    if seg.person == cfg.host:
        return {"narration", "ooc", "unclear"}, "npc:"
    pc = cfg.players.get(seg.person)
    base = {"ooc", "unclear"}
    if pc:
        base.add(f"pc:{pc}")
    return base, None


def _clean_role(role: str) -> str:
    """Strip spaces around the role and around an npc:/pc: name."""
    role = role.strip()
    for prefix in ("npc:", "pc:"):
        if role.startswith(prefix):
            return prefix + role[len(prefix):].strip()
    return role


def _role_ok(role: str, seg: Segment, cfg: TableConfig) -> bool:
    role = _clean_role(role)
    fixed, prefix = _allowed(seg, cfg)
    if role in fixed:
        return True
    return bool(prefix and role.startswith(prefix) and role[len(prefix):])


_TOKEN = re.compile(r"\w+|[^\w\s]", re.UNICODE)


SPELLING_RATIO = 0.6  # how alike a token must be to the glossary name replacing it


def _close(x: str, y: str) -> bool:
    return difflib.SequenceMatcher(None, x.lower(), y.lower()).ratio() >= SPELLING_RATIO


def _text_ok(orig: str, new: str, cfg: TableConfig) -> bool:
    """Same words, except tokens swapped for a glossary name they resemble in spelling
    (so "Grimsbee" -> "Grimsby" passes, "the" -> "Grimsby" does not)."""
    a, b = _TOKEN.findall(orig), _TOKEN.findall(new)
    if len(a) != len(b):
        return False
    names = {w.lower() for g in cfg.glossary for w in _TOKEN.findall(g)}
    return all(x == y or (y.lower() in names and _close(x, y)) for x, y in zip(a, b))


def _parse(reply: str) -> list[dict] | None:
    text = reply.strip()
    m = re.search(r"```(?:json)?\s*(.*?)```", text, re.DOTALL)
    if m:
        text = m.group(1).strip()
    for cand in (text, text[text.find("["): text.rfind("]") + 1] if "[" in text else ""):
        try:
            data = json.loads(cand)
        except (json.JSONDecodeError, ValueError):
            continue
        if isinstance(data, list) and all(isinstance(d, dict) for d in data):
            return data
    return None


def _flag(seg: Segment) -> None:
    if UNCLEAR not in seg.flags:
        seg.flags.append(UNCLEAR)


def _apply_batch(batch: list[Segment], context: list[Segment], cfg: TableConfig,
                 runner: ClaudeRunner) -> bool:
    """Apply one batch; False if no usable reply (runner failure/malformed/empty)."""
    items = None
    for _ in range(2):  # one retry on a malformed or failed reply
        try:
            items = _parse(runner(build_prompt(batch, cfg, context)))
        except Exception as e:  # runner failure must never crash the run
            warnings.warn(f"role pass: Claude call failed ({e}); lines left unchanged")
            items = None
        if items is not None and (items or not batch):
            break
        items = None
    if items is None:
        warnings.warn("role pass: no usable reply from Claude; roles left unchanged, "
                      "lines flagged 'unclear-role' (re-run to retry)")
        for s in batch:
            _flag(s)
        return False
    by_id = {}
    for d in items:
        if isinstance(d.get("id"), int) and not isinstance(d.get("id"), bool):
            by_id.setdefault(d["id"], d)
    for s in batch:
        d = by_id.get(s.id)
        role, text = (d.get("role"), d.get("text")) if d else (None, None)
        if isinstance(role, str):
            role = _clean_role(role)
        if not isinstance(role, str) or not isinstance(text, str) or not _role_ok(role, s, cfg):
            _flag(s)
            continue
        if not s.confirmed:  # a human confirmed this text: only the role is added
            if not _text_ok(s.text, text, cfg):
                _flag(s)  # reworded: keep original text, role unclear
                continue
            s.text = text
        s.role = None if role == "unclear" else role
        if role == "unclear":
            _flag(s)
    return True


def assign_roles(segments: list[Segment], cfg: TableConfig, runner: ClaudeRunner | None,
                 batch_size: int = 150,
                 on_batch: Callable[[list[Segment]], None] | None = None,
                 context_source: list[Segment] | None = None) -> list[Segment]:
    """Roles for `segments`, in batches. Prompt context is the lines just before each
    batch in `context_source` (the whole transcript) when given, else in `segments`."""
    if runner is None:
        if not claude_available():
            warnings.warn("Claude Code not found: skipping the role pass "
                          "(transcript keeps person labels only)")
            return list(segments)
        runner = ClaudeCodeRunner()
    out = [replace(s, flags=list(s.flags)) for s in segments]
    todo = [(i, s) for i, s in enumerate(out) if not (s.confirmed and s.role is not None)]
    full = context_source if context_source is not None else out
    pos = {s.id: i for i, s in enumerate(full)}
    for _, s in todo:
        if UNCLEAR in s.flags:
            s.flags.remove(UNCLEAR)  # recomputed this run
    failures = 0
    for k in range(0, len(todo), batch_size):
        batch = todo[k:k + batch_size]
        if failures >= MAX_CONSECUTIVE_FAILURES:
            for _, s in batch:
                _flag(s)
            continue
        first = pos.get(batch[0][1].id, 0)
        context = full[max(0, first - CONTEXT_LINES):first]
        ok = _apply_batch([s for _, s in batch], context, cfg, runner)
        failures = 0 if ok else failures + 1
        if failures == MAX_CONSECUTIVE_FAILURES:
            warnings.warn(f"role pass: stopped after {MAX_CONSECUTIVE_FAILURES} consecutive "
                          "failed batches; remaining lines flagged 'unclear-role' (re-run to retry)")
        if on_batch is not None:
            on_batch(out)
    return out
