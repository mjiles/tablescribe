import json

from typer.testing import CliRunner

from tablescribe import cli
from tests.test_reputation_suggest import Claude, deed, table, talk  # noqa: F401
from tests.test_reputation_vault import vault  # noqa: F401


def run(table, monkeypatch, tmp_path, *args, claude=None, **more):  # noqa: F811
    claude = claude or Claude(deed())
    monkeypatch.setattr(cli, "build_deps", lambda *a: (None, None, None, claude, None, None, None))
    file = tmp_path / "table.toml"
    set_ = {"reputation": table.cfg.reputation, **more}
    file.write_text('dm = "Dana"\n[players]\nRobin = "Bram"\n[obsidian]\n'
                    + f"notes = {json.dumps(table.cfg.notes)}\n"
                    + "".join(f"{k} = {json.dumps(v)}\n" for k, v in set_.items() if v), encoding="utf-8")
    return CliRunner().invoke(cli.app, ["reputation", *args, "--data", str(table.data), "--table", str(file)])


def test_one_or_all_recordings_are_read_and_the_vault_is_not_touched(table, monkeypatch, tmp_path):  # noqa: F811
    talk(table.data, "s05", "Bram breaks a lamp.")
    got = run(table, monkeypatch, tmp_path, "s04")
    assert got.exit_code == 0 and "1 new suggestion." in got.output, got.output
    got = run(table, monkeypatch, tmp_path)
    assert "1 new suggestion. Open the Reputation page to decide." in got.output
    assert not table.note.exists()


def test_what_is_missing_is_said_plainly(table, monkeypatch, tmp_path):  # noqa: F811
    got = run(table, monkeypatch, tmp_path, reputation="")
    assert got.exit_code == 1 and "Settings" in got.output
    got = run(table, monkeypatch, tmp_path, "s99")
    assert got.exit_code == 1
