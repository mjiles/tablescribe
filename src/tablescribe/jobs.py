"""Heavy work for the browser page: one `run` or `finish` at a time, as its own process.

The process is the ordinary command line, so it resumes the same way. Its id is
saved, so a restarted page finds it again; it is trusted only if the process
start time matches too (Windows reuses ids)."""
from __future__ import annotations

import json
import math
import os
import re
import subprocess
import sys
from pathlib import Path

import psutil
import soundfile as sf

from tablescribe.archive import Session
from tablescribe.assemble import EMBED_BATCH
from tablescribe.pipeline import Settings

_CODE = "from tablescribe.cli import app; app()"
_CHUNK_OVERLAP_S = 5.0


def _chunks(duration: float, chunk_s: float) -> int:
    if duration <= chunk_s:
        return 1
    return 1 + math.ceil((duration - chunk_s) / (chunk_s - _CHUNK_OVERLAP_S))


def _files(folder: Path, pattern: str) -> int:
    return sum(1 for _ in folder.glob(pattern)) if folder.is_dir() else 0


def progress(sess: Session) -> tuple[str, float]:
    """(what is happening, share done 0..1), read from the files each stage saves."""
    if not sess.done("audio"):
        return "Preparing the audio", 0.0
    info = sf.info(sess.audio)
    duration, cfg = info.frames / info.samplerate, Settings()
    if not sess.done("words"):
        part = _files(sess.chunks, "*.json") / _chunks(duration, cfg.chunk_s)
        return "Writing down the words", 0.35 * min(1.0, part)
    if not sess.done("diarization"):
        part = _files(sess.diar_chunks, "*.json") / _chunks(duration, cfg.diar_chunk_s)
        return "Telling the voices apart", 0.35 + 0.58 * min(1.0, part)
    if not sess.done("embeddings"):
        # about one line per 4 seconds of recording; only used for the bar
        parts = max(1.0, duration / 4 / EMBED_BATCH)
        return "Learning how each line sounds", \
            0.93 + 0.05 * min(1.0, _files(sess.embed_parts, "[0-9]*.npz") / parts)
    if _files(sess.split_parts, "*.npz") and not sess.done("split"):
        return "Finding where the speaker changes", 0.98
    if not sess.done("matched"):
        return "Matching voices to names", 0.98
    if not sess.several.exists():
        return "Looking for lines two people share", 0.98
    return "Working out roles", 0.99


class Jobs:
    def __init__(self, data: Path, table: Path):
        self.data, self.table = Path(data), Path(table)
        self._file, self._log = self.data / "ui-job.json", self.data / "ui-job.log"
        self._proc: subprocess.Popen | None = None
        self.failed: dict[str, str] = {}  # session id -> last message of a failed job

    def _command(self, args: list[str]) -> list[str]:
        """Hook: tests replace this with a harmless program."""
        return [sys.executable, "-c", _CODE, *args,
                "--data", str(self.data), "--table", str(self.table)]

    def start(self, sid: str, args: list[str], name: str | None = None) -> None:
        """`name` goes last, after "--", so a name is never taken for an option."""
        if self.current():
            raise RuntimeError("Another recording is being processed. Try again when it is done.")
        self.failed.pop(sid, None)
        self.data.mkdir(parents=True, exist_ok=True)
        flags = 0
        if os.name == "nt":  # survives closing the page's console
            flags = subprocess.CREATE_NEW_PROCESS_GROUP | subprocess.CREATE_NO_WINDOW
        with open(self._log, "wb") as log:
            self._proc = subprocess.Popen(
                self._command(args) + (["--", name] if name else []), stdin=subprocess.DEVNULL, stdout=log,
                stderr=subprocess.STDOUT, creationflags=flags,
                env={**os.environ, "PYTHONIOENCODING": "utf-8"})
        try:
            created = psutil.Process(self._proc.pid).create_time()
        except psutil.Error:  # already over
            created = 0.0
        tmp = self._file.with_suffix(".tmp")
        tmp.write_text(json.dumps({"pid": self._proc.pid, "created": created, "sid": sid,
                                   "kind": args[0]}), encoding="utf-8")
        tmp.replace(self._file)

    def _running(self, job: dict) -> psutil.Process | None:
        try:
            p = psutil.Process(job["pid"])
            alive = (abs(p.create_time() - job["created"]) < 1 and p.is_running()
                     and p.status() != psutil.STATUS_ZOMBIE)
            return p if alive else None
        except psutil.Error:
            return None

    def _last_line(self) -> str:
        try:
            lines = self._log.read_text(encoding="utf-8", errors="replace").splitlines()
        except OSError:
            return ""
        lines = [ln.strip() for ln in lines if ln.strip()]
        # a crash ends with "SomeError: message", which may wrap over several lines
        for i in range(len(lines) - 1, max(-1, len(lines) - 8), -1):
            if re.match(r"[\w.]*(Error|Exception|Interrupt)\b", lines[i]):
                return " ".join(lines[i:])[:300]
        return lines[-1][:300] if lines else ""

    def current(self) -> dict | None:
        """The running job ({"sid", "kind", ...}) or None; notices one that ended."""
        try:
            job = json.loads(self._file.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return None
        if self._proc is not None and self._proc.pid == job["pid"]:
            code = self._proc.poll()
            if code is None:
                return job
            if code:
                self.failed[job["sid"]] = self._last_line() or "It stopped without a message."
            self._proc = None
        elif self._running(job):
            return job
        self._file.unlink(missing_ok=True)
        return None

    def stop(self) -> bool:
        job = self.current()
        root = self._running(job) if job else None
        if root is None:
            return False
        procs = [*root.children(recursive=True), root]
        for p in procs:
            try:
                p.kill()
            except psutil.Error:
                pass
        psutil.wait_procs(procs, timeout=5)
        if self._proc is not None:
            self._proc.wait(timeout=5)
            self._proc = None
        self._file.unlink(missing_ok=True)
        return True
