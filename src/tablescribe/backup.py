"""Zip up the work that cannot be redone by the computer: names, answers, transcripts.

Recordings are left out, because they are large and the originals are elsewhere. The
zips hold voiceprints and everything said at the table, so they belong on this computer
or a drive you keep, not in a synced folder."""
from __future__ import annotations

import hashlib
import re
import time
import zipfile
from pathlib import Path

KEEP = 10
_NAME = re.compile(r"tablescribe-\d{8}-\d{6}-([0-9a-f]{12})\.zip")
_SKIP_DIRS = {"uploads", "split_parts", "embedding_parts"}  # rebuilt by the computer
_SKIP_FILES = {"audio.wav", "audio.tmp.wav", "ui-job.json", "ui-job.log"}


def default_folder(data: Path) -> Path:
    """Next to the project, so deleting or replacing the project leaves it alone."""
    return Path(data).resolve().parent.parent / "tablescribe-backups"


def _files(data: Path, table: Path) -> list[tuple[Path, str]]:
    out = [(p, "data/" + p.relative_to(data).as_posix()) for p in sorted(Path(data).rglob("*"))
           if p.is_file() and p.name not in _SKIP_FILES and ".tmp" not in p.name
           and not _SKIP_DIRS & set(p.relative_to(data).parts)]
    return out + ([(Path(table), "table.toml")] if Path(table).exists() else [])


def _stamp(files: list[tuple[Path, str]]) -> str:
    h = hashlib.sha256()
    for p, name in files:
        st = p.stat()
        h.update(f"{name}|{st.st_size}|{st.st_mtime_ns}\n".encode())
    return h.hexdigest()[:12]


def make_backup(data: Path, table: Path, folder: Path | None = None,
                keep: int = KEEP) -> Path | None:
    """Write a new zip and return it, or None when nothing changed since the last one.
    Only the newest `keep` zips stay. A zip is checked before it counts."""
    data = Path(data)
    folder = Path(folder) if folder else default_folder(data)
    files = _files(data, table)
    if not files:
        return None
    stamp = _stamp(files)
    old = sorted(p for p in folder.glob("tablescribe-*.zip") if _NAME.fullmatch(p.name)) \
        if folder.is_dir() else []
    if old and _NAME.fullmatch(old[-1].name).group(1) == stamp:
        return None
    folder.mkdir(parents=True, exist_ok=True)
    out = folder / f"tablescribe-{time.strftime('%Y%m%d-%H%M%S')}-{stamp}.zip"
    tmp = out.with_suffix(".tmp")
    try:
        with zipfile.ZipFile(tmp, "w", zipfile.ZIP_DEFLATED, compresslevel=1) as z:
            for p, name in files:
                z.write(p, name)
        with zipfile.ZipFile(tmp) as z:
            bad = z.testzip()
        if bad:
            raise OSError(f"the backup is damaged at {bad}")
        tmp.replace(out)
    finally:
        tmp.unlink(missing_ok=True)
    for p in old[:max(0, len(old) + 1 - keep)]:
        p.unlink()
    return out
