"""What is chosen on the settings page, kept in data/settings.json on top of table.toml.

Taking a choice back means removing it from this file, so table.toml is never rewritten
for it. Names to listen for are the exception: they live in table.toml when there is one."""
from __future__ import annotations

import json
from dataclasses import fields
from pathlib import Path

from tablescribe.config import TableConfig, load_table_config, save_glossary
from tablescribe.kinds import KINDS

NAMING = {"careful": (0.40, 0.08), "normal": (0.30, 0.05), "eager": (0.22, 0.03)}
# how sure a name from the conversation must be: one voice heard, maybe several, several named
WORDS = {"careful": (75, 90, 60), "normal": (60, 80, 40), "eager": (50, 70, 35)}
SHARING = {"less": (0.85, 0.50), "normal": (0.70, 0.30), "more": (0.50, 0.15)}
MAX_VOLUME = 12.0  # dB either way
KEYS = ("kind", "host", "players", "naming", "sharing", "even", "volume", "npc_index", "notes", "glossary",
        "reputation")


class BadSetting(ValueError):
    """Shown to the user as is."""


def _path(data: Path) -> Path:
    return Path(data) / "settings.json"


def load_choices(data: Path) -> dict:
    try:
        got = json.loads(_path(data).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return {k: v for k, v in got.items() if k in KEYS} if isinstance(got, dict) else {}


def _save(data: Path, choices: dict) -> None:
    Path(data).mkdir(parents=True, exist_ok=True)
    tmp = _path(data).with_suffix(".json.tmp")
    tmp.write_text(json.dumps(choices, indent=1, ensure_ascii=False), encoding="utf-8")
    tmp.replace(_path(data))


def load_config(data: Path, table: Path) -> TableConfig:
    """table.toml if there is one, with the choices made on the page on top."""
    cfg = load_table_config(table) if Path(table).exists() else TableConfig()
    known = {f.name for f in fields(TableConfig)}
    for k, v in load_choices(data).items():
        if k in known:
            try:
                setattr(cfg, k, clean(k, v))
            except BadSetting:
                pass  # a damaged choice must not stop the program
    return cfg


def _name(v) -> str:
    if not isinstance(v, str):
        raise BadSetting("Names must be text.")
    v = " ".join(v.split())
    if len(v) > 60 or any(c in v for c in ",|:"):
        raise BadSetting("Keep names short, without commas, colons or bars.")
    return v


def clean(key: str, v):
    """The value as it is kept, or BadSetting."""
    if key == "kind" and v in KINDS:
        return v
    if key == "naming" and v in NAMING or key == "sharing" and v in SHARING:
        return v
    if key == "even" and isinstance(v, bool):
        return v
    if key == "host":
        return _name(v)
    if key == "players" and isinstance(v, dict):
        out = {_name(p): _name(c) for p, c in v.items() if _name(p)}
        if len({p.casefold() for p in out}) != len(v) or \
                {p.casefold() for p in out} & {"guest", "several people", "unknown voice"}:
            raise BadSetting("Give everyone a different name.")
        return out
    if key == "volume" and isinstance(v, dict) and all(
            isinstance(x, (int, float)) and not isinstance(x, bool) and abs(x) <= MAX_VOLUME
            for x in v.values()):
        return {_name(p): float(x) for p, x in v.items() if x}
    if key == "glossary" and isinstance(v, list):
        if any(not isinstance(n, str) or len(n) > 80 for n in v):
            raise BadSetting("Keep each name short.")
        return list(dict.fromkeys(n for n in (" ".join(n.split()) for n in v) if n))
    if key == "notes" and isinstance(v, list) and all(isinstance(n, str) for n in v):
        v = list(dict.fromkeys(n for n in (n.strip().strip('"') for n in v) if n))
        for n in v:
            if not Path(n).is_dir():
                raise BadSetting(f"There is no folder at {n}")
        return v
    if key == "npc_index" and isinstance(v, str):
        v = v.strip().strip('"')
        if v and not Path(v).is_file():
            raise BadSetting("There is no note at that place.")
        return v or None
    if key == "reputation" and isinstance(v, str):
        v = v.strip().strip('"')
        if v and Path(v).suffix.lower() != ".md":
            raise BadSetting("Give the whole place of the note, ending in .md.")
        if v and not Path(v).parent.is_dir():
            raise BadSetting(f"There is no folder at {Path(v).parent}")
        return v or None
    raise BadSetting("That is not a setting I know.")


def choose(data: Path, table: Path, key: str, value) -> None:
    value = clean(key, value)
    if key == "reputation" and value and any(
            Path(value).resolve().is_relative_to(Path(n).resolve()) for n in load_config(data, table).notes):
        raise BadSetting("Keep this note outside the folders the continuity check reads.")
    note = load_config(data, table).reputation if key == "notes" else None
    if note and any(Path(note).resolve().is_relative_to(Path(n).resolve()) for n in value):
        raise BadSetting("The reputation note is inside that folder. Choose folders without it.")
    if key == "glossary" and Path(table).exists():
        return save_glossary(table, value)
    _save(data, {**load_choices(data), key: value})


def take_back(data: Path, *keys: str) -> None:
    _save(data, {k: v for k, v in load_choices(data).items() if k not in keys})
