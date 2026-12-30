"""The `tablescribe` command line: run, name, review, finish, summary, brief, spotlight, search,
send, ui, batch, rewords, backup, glossary, gold, eval."""
from __future__ import annotations

import os
import re
import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import typer

from tablescribe.archive import Session
from tablescribe.audio import play
from tablescribe.config import TableConfig
from tablescribe.settings import choose, load_config
from tablescribe.evaluate import answer_key_ids, load_gold, score
from tablescribe.gold import label_gold
from tablescribe.glossary import import_vault_names, key_names
from tablescribe.models import load_segments, save_json
from tablescribe.naming import name_voices
from tablescribe.pipeline import (Settings, default_models, finish_session,
                                  load_embeddings, readiness, rematch, run_session)
from tablescribe.review import review as run_review
from tablescribe.roles import ClaudeCodeRunner, claude_available
from tablescribe.voices import VoiceLibrary

# Never show locals in tracebacks: they can hold the HF token.
app = typer.Typer(add_completion=False, no_args_is_help=True,
                  pretty_exceptions_show_locals=False,
                  help="Label recordings of a group by who is talking, locally.")
glossary_app = typer.Typer(no_args_is_help=True, pretty_exceptions_show_locals=False, help="Glossary of table names.")
app.add_typer(glossary_app, name="glossary")

DataOpt = typer.Option(Path("data"), "--data", help="Data folder (sessions/ and voices/).")
TableOpt = typer.Option(Path("table.toml"), "--table", help="Table config file.")


class MissingToken(Exception):
    pass


class CliError(Exception):
    pass


def hf_token() -> str:
    """The Hugging Face token comes from the environment only; it is never printed."""
    tok = os.environ.get("HF_TOKEN")
    if not tok:
        raise MissingToken("The speaker models need a Hugging Face token. "
                           "Set the HF_TOKEN environment variable and try again.")
    return tok


class ConsoleIO:
    def ask(self, prompt: str) -> str:
        try:
            return input(prompt)
        except EOFError:
            return "q"

    def say(self, text: str) -> None:
        typer.echo(text)

    def discard_typed(self) -> None:
        """Drop keys pressed while nothing was being asked (Windows console only),
        so impatient Enters don't answer the next question."""
        try:
            import msvcrt
        except ImportError:
            return
        while msvcrt.kbhit():
            msvcrt.getwch()


class _Lazy:
    """Stands in for a model that is only built (and the token only read) on first use."""

    def __init__(self, factory: Callable[[], object]):
        self._factory, self._obj = factory, None

    def __getattr__(self, name):
        if self._obj is None:
            self._obj = self._factory()
        return getattr(self._obj, name)


def default_deps(cfg: TableConfig, names: list[str] | None = None):
    """(transcriber, diarizer, embedder, runner, player, embed, io); nothing heavy loads yet."""
    models: dict[str, tuple] = {}

    def get(i: int):
        if "m" not in models:
            models["m"] = default_models(cfg, hf_token(), names)
        return models["m"][i]

    transcriber = _Lazy(lambda: get(0))
    diarizer = _Lazy(lambda: get(1))
    embedder = _Lazy(lambda: get(2))

    def embed(samples, sr):
        return get(2).embed_samples(samples, sr)

    runner = ClaudeCodeRunner() if claude_available() else None
    return transcriber, diarizer, embedder, runner, play, embed, ConsoleIO()


def build_deps(cfg: TableConfig, names: list[str] | None = None):
    """Hook: tests replace this with fakes. `names`: for the transcriber to listen for."""
    return default_deps(cfg, names)


@dataclass
class Ctx:
    data: Path
    cfg: TableConfig
    lib: VoiceLibrary

    def session(self, sid: str) -> Session:
        if not _SAFE_ID.fullmatch(sid) or ".." in sid:
            raise CliError(f"Invalid session id '{sid}': use letters, digits, '.', '_' or '-' "
                           "only (no slashes or '..').")
        return Session(self.data / "sessions" / sid)


def _ctx(data: Path, table: Path, start: bool = False) -> Ctx:
    """`start`: go on with nobody in the group yet, to set it up on the page."""
    try:
        cfg = load_config(data, table)
    except (ValueError, OSError) as e:
        raise CliError(f"{table} could not be read: {e}") from None
    if not cfg.people and not start:
        raise CliError(f"Nobody is in the group yet. Table file not found or empty: {table}. "
                       "Copy table.example.toml and edit it, or run `tablescribe ui` and "
                       "fill in Settings.")
    return Ctx(Path(data), cfg, VoiceLibrary(Path(data) / "voices", cfg.people))


def _existing(ctx: Ctx, sid: str, stage: str = "matched") -> Session:
    sess = ctx.session(sid)
    if not sess.done(stage):
        raise CliError(f"Session '{sid}' has no {stage} data under {sess.root}. "
                       f"Run `tablescribe run <file> --session {sid}` first.")
    return sess


def _warn_if_stale(sess: Session, sid: str) -> None:
    """labeled.json predates matched.json (a re-run or new names since finish)."""
    if (sess.labeled_json.exists() and sess.matched.exists()
            and sess.labeled_json.stat().st_mtime < sess.matched.stat().st_mtime):
        typer.echo("Warning: labeled.json is older than matched.json, so it misses the "
                   f"latest run or naming. Refresh it with: tablescribe finish {sid}")


def _guard(fn):
    """Turn expected failures into a short message and an exit code, not a traceback."""
    import functools

    @functools.wraps(fn)
    def wrapper(*a, **kw):
        try:
            return fn(*a, **kw)
        except MissingToken as e:
            typer.echo(str(e))
            raise typer.Exit(2)
        except CliError as e:
            typer.echo(str(e))
            raise typer.Exit(1)
    return wrapper


# ---- session ids -----------------------------------------------------------

_SAFE_ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]*")
_SESSION_NO = re.compile(r"(?:session|meeting|interview|recording)[\s_-]*(\d+)", re.I)
_PART = re.compile(r"(?:(?<![a-z0-9])(?:part|pt|p)[\s_-]*(\d+)(?![a-z0-9])|\((\d+)\))", re.I)


def session_id_for(filename: str) -> str:
    """'Session 4.m4a' -> s04; 'Session 13 Part 2' -> s13-p2; else a slug of the stem."""
    stem = Path(filename).stem
    m = _SESSION_NO.search(stem)
    if m:
        sid = f"s{int(m.group(1)):02d}"
        p = _PART.search(stem[m.end():])
        if p:
            sid += f"-p{int(p.group(1) or p.group(2))}"
        return sid
    return re.sub(r"[^a-z0-9]+", "-", stem.lower()).strip("-") or "session"


# ---- commands --------------------------------------------------------------

_STAGE_FILES = ["audio.wav", "audio.tmp.wav", "words.json", "diarization.json",
                "segments.json", "embeddings.npz", "matched.json", "split.json",
                "segments.whole.json", "embeddings.whole.npz", "short.npz", "several.json"]


def _reset(sess: Session) -> None:
    """--force: redo the heavy stages. Review answers (labeled.json, review.json) stay."""
    for name in _STAGE_FILES:
        (sess.root / name).unlink(missing_ok=True)
    for folder in (sess.chunks, sess.diar_chunks, sess.embed_parts, sess.split_parts):
        shutil.rmtree(folder, ignore_errors=True)


def _next_steps(sid: str, ready: bool, res, can_roles: bool) -> None:
    if not ready:
        why = []
        if res.missing_voices:
            why.append("not enough named clips for " + ", ".join(res.missing_voices))
        if res.unknown_share > 0:
            why.append(f"{res.unknown_share:.0%} of the speech is still unknown")
        typer.echo("Next: name the voices (" + "; ".join(why) + ").")
        typer.echo(f"  tablescribe name {sid}")


def _process(m4a: Path, sid: str, ctx: Ctx, force: bool) -> None:
    t, d, e, runner, *_ = build_deps(ctx.cfg, key_names(ctx.data, ctx.cfg, sid))
    sess = ctx.session(sid)
    if force:
        _reset(sess)
    res = run_session(m4a, sess, ctx.cfg, ctx.lib, t, d, e, Settings.of(ctx.cfg))
    typer.echo(f"[{sid}] matched; unknown share {res.unknown_share:.0%}.")
    if not res.ready_for_roles:
        _next_steps(sid, False, res, runner is not None)
    elif runner is None:
        typer.echo(f"[{sid}] Claude Code is not available, so no roles. "
                   f"For person labels only: tablescribe finish {sid}")
    else:
        finish_session(sess, ctx.cfg, ctx.lib, runner)
        typer.echo(f"[{sid}] done: {sess.labeled_md}")
        typer.echo(f"  Check flagged moments: tablescribe review {sid}")


@app.command()
@_guard
def run(m4a: Path, session: str = typer.Option(..., "--session", help="Session id, e.g. s04"),
        force: bool = typer.Option(False, "--force", help="Redo the heavy stages."),
        data: Path = DataOpt, table: Path = TableOpt) -> None:
    """Transcribe and label one recording; continues to `finish` when all voices are known."""
    if not Path(m4a).exists():
        raise CliError(f"Recording not found: {m4a}")
    _process(Path(m4a), session, _ctx(data, table), force)


@app.command()
@_guard
def name(session: str,
         clips: int = typer.Option(0, "--clips", min=0,
                                   help="Offer at least this many clips, even if every voice "
                                        "already has enough (a spot check)."),
         data: Path = DataOpt, table: Path = TableOpt) -> None:
    """Name unknown voices by ear; the library learns them."""
    ctx = _ctx(data, table)
    sess = _existing(ctx, session)
    _, _, _, _, player, _, io = build_deps(ctx.cfg)
    segments = load_segments(sess.matched)
    exclude = answer_key_ids(sess.root, segments)
    if exclude:
        typer.echo(f"Skipping {len(exclude)} line(s) in this session's answer key (gold.json).")
    n = name_voices(segments, load_embeddings(sess), sess.audio, ctx.lib, ctx.cfg, io, player,
                    exclude=exclude, min_clips=clips, max_clips=max(40, clips))
    rematch(sess, segments, ctx.lib, Settings.of(ctx.cfg))
    save_json(sess.matched, segments)
    res = readiness(segments, ctx.cfg, ctx.lib, Settings.of(ctx.cfg))
    typer.echo(f"Named {n} clip(s).")
    if res.ready_for_roles:
        typer.echo(f"Ready. Next: tablescribe finish {session}")
    else:
        _next_steps(session, False, res, True)


@app.command()
@_guard
def finish(session: str, anyway: bool = typer.Option(False, "--anyway", help="Continue even if voices are missing."),
           data: Path = DataOpt, table: Path = TableOpt) -> None:
    """Add roles and write labeled.json / labeled.md."""
    ctx = _ctx(data, table)
    sess = _existing(ctx, session)
    res = readiness(load_segments(sess.matched), ctx.cfg, ctx.lib, Settings.of(ctx.cfg))
    if not res.ready_for_roles:
        what = []
        if res.missing_voices:
            what.append("too few named clips for " + ", ".join(res.missing_voices))
        what.append(f"{res.unknown_share:.0%} of the speech is unknown")
        typer.echo("Warning: voices are not ready: " + "; ".join(what) + ".")
        if not anyway:
            typer.echo(f"Run `tablescribe name {session}` first, or pass --anyway.")
            raise typer.Exit(1)
    _, _, _, runner, *_ = build_deps(ctx.cfg)
    if runner is None:
        typer.echo("Claude Code not found: writing person labels only (no roles).")
    out = finish_session(sess, ctx.cfg, ctx.lib, runner)
    typer.echo(f"Wrote {out}")


@app.command()
@_guard
def review(session: str, pad: float = typer.Option(3.0, "--pad", help="Seconds each side when you ask for more context (c)."),
           data: Path = DataOpt, table: Path = TableOpt) -> None:
    """Listen to flagged moments and correct who spoke and what was said."""
    ctx = _ctx(data, table)
    sess = ctx.session(session)
    src = sess.labeled_json if sess.done("labeled") else sess.matched
    if not src.exists():
        raise CliError(f"Session '{session}' has nothing to review yet.")
    _warn_if_stale(sess, session)
    _, _, _, _, player, embed, io = build_deps(ctx.cfg)
    result = run_review(sess, load_segments(src), ctx.lib, io, player, embed,
                        pad_s=pad, cfg=ctx.cfg)
    typer.echo(f"Review: {result.done} done, {result.remaining} remaining.")


@app.command()
@_guard
def split(session: str, undo: bool = typer.Option(False, "--undo", help="Put the lines back."),
          data: Path = DataOpt, table: Path = TableOpt) -> None:
    """Cut lines where the speaker changes, in a session processed before this existed.
    Run `finish` afterwards to rewrite the transcript."""
    from tablescribe.pipeline import embed_short, match_session
    from tablescribe.split import split_session, undo_split

    ctx = _ctx(data, table)
    sess = _existing(ctx, session)
    if undo:
        if not undo_split(sess):
            raise CliError(f"Session '{session}' has not been split.")
        typer.echo("The lines are back as they were.")
    elif sess.done("split"):
        _, _, e, *_ = build_deps(ctx.cfg)
        typer.echo("This session is already split.")
    else:
        _, _, e, *_ = build_deps(ctx.cfg)
        before = len(load_segments(sess.segments))
        n = split_session(sess, ctx.lib, e, Settings.of(ctx.cfg).min_clips)
        typer.echo(f"Cut {n} of {before} lines.")
    if not undo:
        embed_short(sess, e)
    match_session(sess, ctx.cfg, ctx.lib, Settings.of(ctx.cfg))
    typer.echo(f"Next: tablescribe finish {session}")


@app.command()
@_guard
def summary(session: str, data: Path = DataOpt, table: Path = TableOpt) -> None:
    """Summarize a finished session with Claude (text only) and list lines worth checking."""
    from tablescribe.summary import summarize

    ctx = _ctx(data, table)
    sess = _existing(ctx, session, "labeled")
    _, _, _, runner, *_ = build_deps(ctx.cfg)
    if runner is None:
        raise CliError("Claude Code is not available, so there is no summary.")
    try:
        out = summarize(sess, load_segments(sess.labeled_json), ctx.cfg, runner)
    except RuntimeError as e:
        raise CliError(str(e)) from None
    typer.echo(out["recap"])
    typer.echo(f"{len(out['events'])} events, {len(out['check'])} lines worth checking.")


@app.command()
@_guard
def rewords(session: str, data: Path = DataOpt, table: Path = TableOpt) -> None:
    """Write down again the stretches that lost their punctuation or capitals. Lines you
    checked, and every line outside those stretches, stay as they are."""
    from tablescribe.backup import make_backup
    from tablescribe.pipeline import embed_short, match_session
    from tablescribe.rewords import redo_words

    ctx = _ctx(data, table)
    sess = _existing(ctx, session)
    if saved := make_backup(ctx.data, table):
        typer.echo(f"Backup: {saved}")
    t, _, e, *_ = build_deps(ctx.cfg, key_names(ctx.data, ctx.cfg, session))
    got = redo_words(sess, ctx.lib, t, e, Settings.of(ctx.cfg).min_clips, Settings.of(ctx.cfg).chunk_s)
    typer.echo(f"[{session}] {got.stretches} bad stretches, {got.refused} left as they were: "
               f"{got.old_lines} lines became {got.new_lines}. "
               f"Checked lines kept inside them: {got.kept_checked}.")
    if got.new_lines:
        embed_short(sess, e)
        match_session(sess, ctx.cfg, ctx.lib, Settings.of(ctx.cfg))
        typer.echo(f"Next: tablescribe finish {session}")


@app.command()
@_guard
def backup(to: Path = typer.Option(None, "--to", help="Folder, for example on a USB drive."),
           data: Path = DataOpt, table: Path = TableOpt) -> None:
    """Zip up the names, answers and transcripts (not the recordings)."""
    from tablescribe.backup import default_folder, make_backup

    ctx = _ctx(data, table)
    try:
        out = make_backup(ctx.data, table, to)
    except OSError as e:
        raise CliError(f"The backup could not be made: {e}") from None
    typer.echo(f"Backup: {out} ({out.stat().st_size / 1e6:.0f} MB)" if out else
               f"Nothing changed since the last backup in {to or default_folder(ctx.data)}")


@app.command()
@_guard
def spotlight(data: Path = DataOpt, table: Path = TableOpt) -> None:
    """Who had the spotlight in each session, and who has been quiet lately."""
    from tablescribe.spotlight import report

    ctx = _ctx(data, table)
    got = report(ctx.data, ctx.cfg, ctx.lib)
    for s in got["sessions"]:
        who = ", ".join(f"{p['character']} {p['share']}% (longest gap {p['gap']} min)"
                        for p in s["players"])
        lead = f"{ctx.cfg.words.host} {s['dm']}% of the talking. " if ctx.cfg.game else ""
        typer.echo(f"{s['name']}: {lead}{who}")
    for q in got["quiet"]:
        typer.echo(f"Quiet lately: {q['character']}, {q['part']}% of an even share over "
                   f"{q['sessions']} {ctx.cfg.words.many.lower()}.")


@app.command()
@_guard
def search(words: str, who: str = typer.Option("", help="Only lines said by this person."),
           data: Path = DataOpt, table: Path = TableOpt) -> None:
    """Find words in every finished session. Nothing leaves this computer."""
    from tablescribe.output import to_markdown
    from tablescribe.search import Library

    ctx = _ctx(data, table)
    got = Library(ctx.data, ctx.cfg.part_order).search(words, who)
    for m in got.moments:
        typer.echo(f"\n{m.session}")
        typer.echo(to_markdown([s for s, _ in m.lines]).strip())
    typer.echo(f"\nMoments: {got.total}. Recordings: {got.sessions}." if got.total else "Nothing found.")
    if got.alike:
        typer.echo("Maybe misheard: " + ", ".join(a["word"] for a in got.alike)
                   + ". Search either spelling like this: name/spelling")


@app.command()
@_guard
def brief(data: Path = DataOpt, table: Path = TableOpt) -> None:
    """What to have in mind before the next session (sends text only to Claude)."""
    from tablescribe.brief import as_text, write_brief

    ctx = _ctx(data, table)
    _, _, _, runner, *_ = build_deps(ctx.cfg)
    if runner is None:
        raise CliError("Claude Code is not available, so there is no brief.")
    try:
        typer.echo(as_text(write_brief(ctx.data, ctx.cfg, runner)))
    except RuntimeError as e:
        raise CliError(str(e)) from None


def _written(ctx: "Ctx", work):
    """Run something that needs Claude, with its failure as a plain message."""
    _, _, _, runner, *_ = build_deps(ctx.cfg)
    if runner is None:
        raise CliError("Claude Code is not available.")
    try:
        return work(runner)
    except (RuntimeError, ValueError) as e:
        raise CliError(str(e)) from None


@app.command()
@_guard
def ask(question: str, data: Path = DataOpt, table: Path = TableOpt) -> None:
    """Answer a question from every finished session (sends the passages that fit to Claude)."""
    from tablescribe.ask import ask as answer
    from tablescribe.search import Library

    ctx = _ctx(data, table)
    got = _written(ctx, lambda r: answer(question, ctx.data, ctx.cfg, Library(ctx.data, ctx.cfg.part_order), r))
    typer.echo(got["answer"])
    for p in got["points"]:
        typer.echo(f"- {p['text']} ({', '.join(dict.fromkeys(f['title'] for f in p['from']))})")


@app.command()
@_guard
def recap(data: Path = DataOpt, table: Path = TableOpt) -> None:
    """Draft a recap of the last session for the players (sends text only to Claude)."""
    from tablescribe.recap import write_recap

    ctx = _ctx(data, table)
    got = _written(ctx, lambda r: write_recap(ctx.data, ctx.cfg, r))
    typer.echo(got["text"])
    for c in got["check"]:
        typer.echo(f"Check before you read it out: {c['text']}")


@app.command()
@_guard
def continuity(data: Path = DataOpt, table: Path = TableOpt) -> None:
    """Compare your notes with what was said. Text marked as secret is never sent."""
    from tablescribe.continuity import check, conflicts
    from tablescribe.search import Library
    from tablescribe.roles import ClaudeCodeRunner
    from tablescribe.continuity import MODEL

    ctx = _ctx(data, table)

    def work(r):
        return check(ctx.data, ctx.cfg, ClaudeCodeRunner(model=MODEL) if isinstance(r, ClaudeCodeRunner) else r,
                     Library(ctx.data, ctx.cfg.part_order))
    got = _written(ctx, work)
    found = conflicts(got)
    for f in found:
        typer.echo(f"{f['name']}: your note says \"{f['quote']}\". At the table: {f['said']}")
    typer.echo(f"{got['compared']} notes compared, {len(found)} possible conflicts.")


@app.command()
@_guard
def reputation(session: str = typer.Argument(None), data: Path = DataOpt, table: Path = TableOpt) -> None:
    """Suggest how factions now see each character. Reads every recording unless you name one."""
    from tablescribe.reputation_suggest import suggest, suggest_all

    ctx = _ctx(data, table)
    if not ctx.cfg.game:
        raise CliError("Reputation is only for games.")
    if not ctx.cfg.reputation:
        raise CliError("Choose where the reputation note goes in Settings first.")
    if session:
        _existing(ctx, session, "labeled")
    new = _written(ctx, lambda r: suggest(ctx.data, ctx.cfg, r, session) if session
                   else suggest_all(ctx.data, ctx.cfg, r))
    typer.echo(f"{new} new suggestion{'' if new == 1 else 's'}. Open the Reputation page to decide.")


@app.command()
@_guard
def wrapup(session: str, data: Path = DataOpt, table: Path = TableOpt) -> None:
    """After a review: fill in missing roles, then bring the summary, player pages, brief and recap up to date."""
    from tablescribe.wrapup import bring_up_to_date

    ctx = _ctx(data, table)
    _existing(ctx, session, "labeled")
    steps = _written(ctx, lambda r: bring_up_to_date(ctx.data, ctx.cfg, session, r, ctx.lib))
    for s in steps:
        typer.echo(f"{s['name']}: {s['state']}{' - ' + s['why'] if s.get('why') else ''}")
    if all(s["state"] == "failed" for s in steps):
        raise CliError(steps[0]["why"])


@app.command()
@_guard
def person(who: str, everything: bool = typer.Option(False, "--all", help="Read every recording, not only the latest."),
           data: Path = DataOpt, table: Path = TableOpt) -> None:
    """Write up one person from their lines (sends text only to Claude)."""
    from tablescribe.people import write_person

    ctx = _ctx(data, table)
    if who not in ctx.cfg.people:
        raise CliError(f"{who} is not in the group: {', '.join(ctx.cfg.people)}")
    _, _, _, runner, *_ = build_deps(ctx.cfg)
    if runner is None:
        raise CliError("Claude Code is not available, so there is no write-up.")
    try:
        out = write_person(ctx.data, ctx.cfg, runner, who, everything)
    except RuntimeError as e:
        raise CliError(str(e)) from None
    for part in ("story", "play"):
        for d in out[part]:
            typer.echo(f"- {d['text']}")


@app.command("send")
@_guard
def send_(session: str, data: Path = DataOpt, table: Path = TableOpt) -> None:
    """Save a finished session's transcript (text only) in your Obsidian vault."""
    from tablescribe.send import SendError, send

    ctx = _ctx(data, table)
    _existing(ctx, session, "labeled")
    try:
        got = send(ctx.data, session, ctx.cfg)
    except SendError as e:
        raise CliError(str(e)) from None
    typer.echo(f"{'Saved' if got.changed else 'The note is already up to date'}: {got.path}")
    if len(got.parts) > 1:
        typer.echo(f"Joined {len(got.parts)} recordings: {', '.join(got.parts)}")
    if got.backup:
        typer.echo(f"The note it replaced is kept at {got.backup}")


@app.command()
@_guard
def ui(port: int = typer.Option(8733, "--port", help="Port on this computer."),
       browser: bool = typer.Option(True, "--browser/--no-browser", help="Open the page."),
       data: Path = DataOpt, table: Path = TableOpt) -> None:
    """Open the browser page: read, listen, correct, add recordings."""
    from tablescribe.ui import serve

    ctx = _ctx(data, table, start=True)
    try:
        serve(ctx.data, Path(table), ctx.cfg, ctx.lib, port, browser, typer.echo)
    except OSError:
        raise CliError(f"Port {port} is in use. The page may already be open at "
                       f"http://127.0.0.1:{port}/ (or pick another with --port).") from None


@app.command()
@_guard
def batch(folder: Path, pattern: str = typer.Option("*.m4a", "--pattern"),
          force: bool = typer.Option(False, "--force"),
          data: Path = DataOpt, table: Path = TableOpt) -> None:
    """Run every matching recording in date order; carry on past failures."""
    ctx = _ctx(data, table)
    folder = Path(folder)
    if not folder.is_dir():
        raise CliError(f"Not a folder: {folder}")
    files = sorted((p for p in folder.glob(pattern) if p.is_file()),
                   key=lambda p: (p.stat().st_mtime, p.name))
    if not files:
        raise CliError(f"No files matching {pattern} in {folder}")
    done: list[str] = []
    failed: list[tuple[str, str]] = []
    seen: dict[str, str] = {}
    for f in files:
        sid = session_id_for(f.name)
        typer.echo(f"== {sid}: {f.name}")
        if sid in seen:
            failed.append((sid, f"{f.name} maps to the same session id as {seen[sid]}"))
            continue
        seen[sid] = f.name
        try:
            _process(f, sid, ctx, force)
            done.append(sid)
        except MissingToken:
            raise
        except Exception as e:  # one bad file must not stop the rest
            failed.append((sid, f"{type(e).__name__}: {e}"))
            typer.echo(f"[{sid}] failed: {e}")
    typer.echo(f"\nSummary: {len(done)} done, {len(failed)} failed.")
    for sid, why in failed:
        typer.echo(f"  FAILED {sid}: {why}")
    if failed:
        raise typer.Exit(1)


@glossary_app.command("import")
@_guard
def glossary_import(vault: Path, data: Path = DataOpt, table: Path = TableOpt) -> None:
    """Add note names from an Obsidian vault to the names to listen for."""
    if not Path(vault).is_dir():
        raise CliError(f"Not a folder: {vault}")
    ctx = _ctx(data, table)
    cfg = ctx.cfg
    names = import_vault_names(Path(vault))
    merged = sorted(set(cfg.glossary) | set(names))
    choose(ctx.data, table, "glossary", merged)
    typer.echo(f"Glossary now has {len(merged)} names ({len(merged) - len(cfg.glossary)} new).")


def _seconds(text: str) -> float:
    """'12:30' (minutes:seconds) or '12.5' (minutes) -> seconds."""
    try:
        if ":" in text:
            m, s = text.split(":", 1)
            mins, secs = int(m), float(s)
            if not 0 <= secs < 60:
                raise ValueError
        else:
            mins, secs = float(text), 0.0
    except ValueError:
        raise CliError(f"Not a time: {text!r}. Use minutes:seconds (12:30) or minutes (12.5).") from None
    if mins < 0:
        raise CliError(f"Not a time: {text!r}. Times can't be negative.")
    return mins * 60 + secs


@app.command()
@_guard
def gold(session: str,
         start: str = typer.Option(..., "--from", help="Start, minutes:seconds or minutes."),
         end: str = typer.Option(..., "--to", help="End, minutes:seconds or minutes."),
         out: Path = typer.Option(None, "--out", help="Gold file (default: the session's gold.json)."),
         data: Path = DataOpt, table: Path = TableOpt) -> None:
    """Label every line in a stretch by ear, blind, as an answer key for `eval`."""
    a, b = _seconds(start), _seconds(end)
    if b <= a:
        raise CliError("The end time must be after the start time.")
    ctx = _ctx(data, table)
    sess = ctx.session(session)
    src = sess.labeled_json if sess.labeled_json.exists() else sess.matched
    if not src.exists():
        raise CliError(f"Session '{session}' has no transcript yet.")
    out = Path(out) if out else sess.root / "gold.json"
    _, _, _, _, player, _, io = build_deps(ctx.cfg)
    n = label_gold(sess, load_segments(src), ctx.cfg, io, player, a, b, out)
    typer.echo(f"Gold: {n} line{'s' if n != 1 else ''} labeled this time, saved to {out}")
    typer.echo(f"  Score it: tablescribe eval {session} --gold {out}")


@app.command("eval")
@_guard
def eval_(session: str, gold: Path = typer.Option(..., "--gold", help="Gold lines JSON."),
          data: Path = DataOpt, table: Path = TableOpt) -> None:
    """Score a session against hand-labeled gold lines (prints numbers only)."""
    ctx = _ctx(data, table)
    sess = ctx.session(session)
    src = sess.labeled_json if sess.labeled_json.exists() else sess.matched
    if not src.exists():
        raise CliError(f"Session '{session}' has no labeled or matched data under {sess.root}.")
    _warn_if_stale(sess, session)
    if not Path(gold).is_file():
        raise CliError(f"Gold file not found: {gold}")
    try:
        gold_lines = load_gold(gold)
    except (ValueError, TypeError, KeyError) as e:
        raise CliError(f"Gold file is not valid: {type(e).__name__}") from None
    m = score(load_segments(src), gold_lines, ctx.cfg.glossary)
    typer.echo(f"Person accuracy: {m.person_accuracy:.0%}")
    typer.echo(f"Role accuracy:   {m.role_accuracy:.0%}")
    typer.echo(f"Wrong rate:      {m.wrong_rate:.0%}")
    typer.echo(f"Unclear rate:    {m.unclear_rate:.0%}")
    typer.echo(f"Name fixes:      {m.name_fixes}")


if __name__ == "__main__":
    app()
