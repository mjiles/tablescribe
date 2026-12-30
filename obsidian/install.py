"""Add the reputation cards to the DM Focus plugin for Obsidian.

    python obsidian/install.py "<vault>/.obsidian/plugins/dm-focus" --backups <folder>

The plugin is a built file, so each piece goes in at a known place, between two marks.
If a place is missing or there twice, nothing is changed. Running it again replaces the
pieces. The plugin's own settings are never touched."""
from __future__ import annotations

import argparse
import json
import re
import shutil
from datetime import datetime
from pathlib import Path
from typing import NamedTuple

START, END = "/* reputation:start */", "/* reputation:end */"
VERSION = "0.4.0"
HERE = Path(__file__).parent


class Hook(NamedTuple):
    anchor: str
    code: str
    after: bool = False     # the piece goes after the anchor, not before it


def hooks(code: str) -> list[Hook]:
    return [
        Hook('  voicesFolder: "z_Assets/Voices"', ',\n  reputationPath: "0. DM Screen/Reputation.md"', True),
        Hook('    new import_obsidian.Setting(el).setName("Transcripts folder")',
             '    new import_obsidian.Setting(el).setName("Reputation note").setDesc("Where tablescribe keeps '
             'each character\'s standing with each faction. Cards read it.").addText((t) => '
             't.setValue(s.reputationPath).onChange(async (v) => {\n      s.reputationPath = v.trim();\n'
             '      await save();\n    }));\n'),
        Hook("async function renderCard(view, root, file, comp) {", code),
        Hook("  ties(view, card, file, fm, note);\n  moreSections(view, card, file, note, comp);",
             "  await repSection(view, card, file, fm);\n"),
        Hook("    if (f === this.current() || f === this.sessionFile()) return true;",
             "\n    if (f.path === (0, import_obsidian6.normalizePath)(this.settings.reputationPath)) return true;", True),
        Hook('    } else if (item.kind === "line") {',
             '    } else if (item.kind === "rep") {\n      if (!await repUndo(this, item)) return;\n'),
    ]


def without(text: str) -> str:
    return re.sub(re.escape(START) + ".*?" + re.escape(END), "", text, flags=re.S)


def patched(js: str) -> str:
    js = without(js)
    code = (HERE / "reputation.js").read_text(encoding="utf-8") + (HERE / "reputation-view.js").read_text(encoding="utf-8")
    for h in hooks(code):
        if js.count(h.anchor) != 1:
            raise SystemExit("This version of DM Focus is not one I know. Nothing was changed.\n"
                             f"Looked for: {h.anchor.strip().splitlines()[0]}")
        piece = f"{START}{h.code}{END}"
        js = js.replace(h.anchor, h.anchor + piece if h.after else piece + h.anchor)
    return js


def install(plugin: Path, backups: Path) -> Path:
    """Returns the folder with the copy of the old files."""
    names = ("main.js", "styles.css", "manifest.json")
    old = {n: (plugin / n).read_bytes() for n in names}
    manifest = json.loads(old["manifest.json"])
    if manifest.get("id") != "dm-focus":
        raise SystemExit("That folder is not the DM Focus plugin. Nothing was changed.")
    css = without(old["styles.css"].decode("utf-8")) + START + (HERE / "reputation.css").read_text(encoding="utf-8") + END
    new = {"main.js": patched(old["main.js"].decode("utf-8")), "styles.css": css,
           "manifest.json": json.dumps({**manifest, "version": VERSION}, indent=2, ensure_ascii=False)}
    keep = Path(backups) / f"dm-focus {datetime.now():%Y-%m-%d %H%M%S %f}"
    keep.mkdir(parents=True)
    for n in names:
        shutil.copy2(plugin / n, keep / n)
    for n in names:
        tmp = plugin / (n + ".tmp")
        tmp.write_bytes(new[n].encode("utf-8"))
        tmp.replace(plugin / n)
    return keep


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("plugin", type=Path)
    ap.add_argument("--backups", type=Path, required=True)
    a = ap.parse_args()
    print(f"Added. The old files are in {install(a.plugin, a.backups)}")
    print("In Obsidian, turn DM Focus off and on again, or restart it.")
