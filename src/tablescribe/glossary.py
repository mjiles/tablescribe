"""Import note names from an Obsidian vault as glossary candidates."""
from __future__ import annotations

from pathlib import Path

SKIP_DIRS = {".obsidian"}


def _skipped_name(stem: str) -> bool:
    return stem[:1].isdigit() or stem.startswith("Session ")


def import_vault_names(vault: Path, folders: list[str] | None = None) -> list[str]:
    """Return sorted, unique note names (filenames without .md) from the vault.

    Skips the .obsidian folder, any folder whose name starts with "z_" (at any
    depth), and notes whose name starts with a digit or "Session ". If folders is given, only those top-level folders are
    searched; otherwise the whole vault is.
    """
    roots = [vault / f for f in folders] if folders is not None else [vault]
    names: set[str] = set()
    for root in roots:
        if not root.is_dir():
            continue
        for path in root.rglob("*.md"):
            if not path.is_file():
                continue
            rel_parts = path.relative_to(vault).parts
            folder_parts = rel_parts[:-1]
            if any(part in SKIP_DIRS or part.startswith("z_") for part in folder_parts):
                continue
            stem = path.stem
            if _skipped_name(stem):
                continue
            names.add(stem)
    return sorted(names)
