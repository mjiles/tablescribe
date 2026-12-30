import importlib.util
import json
from pathlib import Path

import pytest

SRC = Path(__file__).parent.parent / "obsidian"
spec = importlib.util.spec_from_file_location("dm_focus_install", SRC / "install.py")
I = importlib.util.module_from_spec(spec)
spec.loader.exec_module(I)


@pytest.fixture
def plugin(tmp_path):
    p = tmp_path / "dm-focus"
    p.mkdir()
    body = "\n".join(f"// before {i}\n{h.anchor}\n// after {i}" for i, h in enumerate(I.hooks("CODE")))
    (p / "main.js").write_bytes(body.encode())
    (p / "styles.css").write_bytes(b".a { color: red; }\n")
    (p / "manifest.json").write_text(json.dumps({"id": "dm-focus", "version": "0.3.1"}, indent=2), encoding="utf-8")
    (p / "data.json").write_bytes(b'{"mine": 1}')
    return p


def files(p):
    return {f.name: f.read_bytes() for f in p.iterdir()}


def test_installing_adds_every_piece_and_keeps_a_copy(plugin, tmp_path):
    before = files(plugin)
    kept = I.install(plugin, tmp_path / "keep")
    after = files(plugin)
    js = after["main.js"].decode()
    assert js.count(I.START) == js.count(I.END) == len(I.hooks("x")) and "function repParse(" in js and "async function repSection(" in js
    assert b"dmf-secret" in after["styles.css"] and after["styles.css"].startswith(before["styles.css"])
    assert json.loads(after["manifest.json"])["version"] == "0.4.0" and after["data.json"] == before["data.json"]
    assert files(kept) == {k: v for k, v in before.items() if k != "data.json"}


def test_installing_again_changes_nothing(plugin, tmp_path):
    I.install(plugin, tmp_path / "keep")
    once = files(plugin)
    I.install(plugin, tmp_path / "keep")
    assert files(plugin) == once


def test_taking_the_pieces_out_gives_the_old_file(plugin, tmp_path):
    before = files(plugin)["main.js"].decode()
    I.install(plugin, tmp_path / "keep")
    assert I.without(files(plugin)["main.js"].decode()) == before


@pytest.mark.parametrize("spoil", [lambda t, a: t.replace(a, "gone"), lambda t, a: t + "\n" + a])
def test_a_place_that_is_not_there_exactly_once_stops_it(plugin, tmp_path, spoil):
    f = plugin / "main.js"
    f.write_text(spoil(f.read_text(encoding="utf-8"), I.hooks("x")[1].anchor), encoding="utf-8")
    before = files(plugin)
    with pytest.raises(SystemExit, match="Nothing was changed"):
        I.install(plugin, tmp_path / "keep")
    assert files(plugin) == before


def test_another_plugin_is_refused(plugin, tmp_path):
    (plugin / "manifest.json").write_text('{"id": "other", "version": "1.0.0"}', encoding="utf-8")
    with pytest.raises(SystemExit):
        I.install(plugin, tmp_path / "keep")
