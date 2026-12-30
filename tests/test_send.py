import numpy as np
import pytest
import soundfile as sf
from typer.testing import CliRunner

from tablescribe.archive import Session
from tablescribe.cli import app as cli_app
from tablescribe.config import TableConfig, load_table_config, save_glossary
from tablescribe.models import Segment, save_json
from tablescribe.send import SendError, clock_in, parts_of, place, send


def rec(data, sid, person="Dana", seconds=60, labeled=True, **kw):
    s = Session(data / "sessions" / sid)
    s.root.mkdir(parents=True)
    sf.write(s.audio, np.zeros(1000 * seconds, dtype="float32"), 1000)
    if labeled:
        save_json(s.labeled_json, [Segment(0, 5.0, 7.0, f"from {sid}", "A", person=person,
                                           source_text="x", **kw)])
    return s


@pytest.fixture
def table(tmp_path):
    (tmp_path / "vault").mkdir()
    return tmp_path / "data", TableConfig(kind="game", host="Dana", transcripts=str(tmp_path / "vault"))


def test_one_recording_becomes_a_note_dm_focus_can_read(table):
    data, cfg = table
    rec(data, "s04", role="npc:Grimsby")
    got = send(data, "s04", cfg)
    assert got.path.name == "Session 4 Transcript.md" and got.changed and got.backup is None
    text = got.path.read_text(encoding="utf-8")
    assert text.startswith("---\ntype: transcript\nsession: 4\n")
    assert "[00:00:05] **Dana — as Grimsby:** from s04\n" in text
    assert "## Part" not in text and "audio" not in text


def test_parts_join_in_order_and_times_run_on(table):
    data, cfg = table
    for sid, secs in (("s12-p2", 60), ("s12-p10", 60), ("s12-p1", 90), ("s01", 60), ("s120", 60)):
        rec(data, sid, seconds=secs)
    got = send(data, "s12-p2", cfg)
    assert got.parts == ["s12-p1", "s12-p2", "s12-p10"]
    text = got.path.read_text(encoding="utf-8")
    assert "## Part 2 (starts at 00:01:30)" in text
    assert "[00:01:35] **Dana:** from s12-p2" in text
    assert "[00:02:35] **Dana:** from s12-p10" in text


def test_order_can_be_set_for_recordings_without_numbers(table):
    data, _ = table
    for sid in ("s11", "s11-extra-a", "s11-extra-b"):
        rec(data, sid)
    assert parts_of(data, "s11", []) == ["s11", "s11-extra-a", "s11-extra-b"]
    order = ["s11-extra-b", "s11-extra-a", "s11"]
    assert parts_of(data, "s11", order) == order


def test_an_unfinished_part_stops_it_and_nothing_is_written(table):
    data, cfg = table
    rec(data, "s12-p1")
    rec(data, "s12-p2", labeled=False)
    with pytest.raises(SendError, match="s12-p2"):
        send(data, "s12-p1", cfg)
    assert list((data.parent / "vault").iterdir()) == []


def test_replacing_a_note_backs_it_up_first_and_same_text_is_left_alone(table):
    data, cfg = table
    rec(data, "s04")
    path = send(data, "s04", cfg).path
    assert not send(data, "s04", cfg).changed
    path.write_text("my own edits", encoding="utf-8")
    got = send(data, "s04", cfg)
    assert got.changed and got.backup.read_text(encoding="utf-8") == "my own edits"
    assert "from s04" in path.read_text(encoding="utf-8")
    assert [p.name for p in path.parent.iterdir()] == [path.name]


def test_plain_refusals(table, tmp_path):
    data, cfg = table
    rec(data, "the-heist")
    rec(data, "s04")
    with pytest.raises(SendError, match="session number"):
        send(data, "the-heist", cfg)
    with pytest.raises(SendError, match="No vault"):
        send(data, "s04", TableConfig(kind="game", host="Dana"))
    with pytest.raises(SendError, match="not there"):
        send(data, "s04", TableConfig(kind="game", host="Dana", transcripts=str(tmp_path / "gone")))


def test_settings_are_read_and_survive_a_glossary_change(tmp_path):
    t = tmp_path / "table.toml"
    t.write_text('dm = "Dana"\n\n[obsidian]\ntranscripts = \'C:\\Vault\\T\'\n'
                 'part_order = ["s11-b", "s11"]\n', encoding="utf-8")
    save_glossary(t, ["Zorp"])
    cfg = load_table_config(t)
    assert (cfg.transcripts, cfg.part_order) == ("C:\\Vault\\T", ["s11-b", "s11"])


def test_the_command(tmp_path):
    (tmp_path / "vault").mkdir()
    t = tmp_path / "table.toml"
    t.write_text(f"dm = \"Dana\"\n\n[obsidian]\ntranscripts = '{tmp_path / 'vault'}'\n", encoding="utf-8")
    rec(tmp_path / "data", "s04")
    args = ["--data", str(tmp_path / "data"), "--table", str(t)]
    r = CliRunner().invoke(cli_app, ["send", "s04", *args])
    assert r.exit_code == 0 and "Session 4 Transcript.md" in r.output
    assert "already up to date" in CliRunner().invoke(cli_app, ["send", "s04", *args]).output
    r = CliRunner().invoke(cli_app, ["send", "s99", *args])
    assert r.exit_code == 1


def test_times_run_on_over_parts_and_back(table):
    data, cfg = table
    for sid in ("s05-p1", "s05-p2"):
        rec(data, sid)
    assert clock_in(data, "s05-p2", 30.0, cfg) == "0:01:30" and clock_in(data, "s05-p1", 5.0, cfg) == "0:00:05"
    assert place(data, 5, "0:01:30", cfg) == ("s05-p2", 30.0) and place(data, 5, "0:00:05", cfg) == ("s05-p1", 5.0)
    assert place(data, 9, "0:01:30", cfg) is None and place(data, 5, "", cfg) is None


def test_a_missing_recording_gives_no_time_instead_of_a_wrong_one(table):
    data, cfg = table
    for sid in ("s05-p1", "s05-p2"):
        rec(data, sid)
    (data / "sessions" / "s05-p1" / "audio.wav").unlink()
    assert clock_in(data, "s05-p2", 30.0, cfg) == "" and clock_in(data, "s05-p1", 5.0, cfg) == "0:00:05"
    assert place(data, 5, "0:01:30", cfg) is None
