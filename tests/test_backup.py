import zipfile

from tablescribe.backup import default_folder, make_backup


def setup(tmp_path):
    data = tmp_path / "home" / "project" / "data"
    s = data / "sessions" / "s04"
    (s / "split_parts").mkdir(parents=True)
    (s / "audio.wav").write_bytes(b"sound")
    (s / "split_parts" / "0.npz").write_bytes(b"x")
    (s / "labeled.json").write_text("[1]")
    (data / "voices").mkdir()
    (data / "voices" / "Dana.npy").write_bytes(b"voice")
    table = data.parent / "table.toml"
    table.write_text('dm = "Dana"')
    return data, table


def test_backup_holds_the_work_but_not_the_sound(tmp_path):
    data, table = setup(tmp_path)
    out = make_backup(data, table)
    assert out.parent == default_folder(data) == tmp_path / "home" / "tablescribe-backups"
    with zipfile.ZipFile(out) as z:
        assert sorted(z.namelist()) == ["data/sessions/s04/labeled.json",
                                        "data/voices/Dana.npy", "table.toml"]
        assert z.read("data/voices/Dana.npy") == b"voice"


def test_no_second_backup_when_nothing_changed(tmp_path):
    data, table = setup(tmp_path)
    folder = tmp_path / "usb"
    assert make_backup(data, table, folder)
    assert make_backup(data, table, folder) is None
    (data / "sessions" / "s04" / "labeled.json").write_text("[1, 2]")
    assert make_backup(data, table, folder)


def test_only_the_newest_backups_stay_and_other_files_are_left_alone(tmp_path):
    data, table = setup(tmp_path)
    folder = tmp_path / "usb"
    folder.mkdir()
    (folder / "tablescribe-notes.zip").write_bytes(b"mine")
    for i in range(3):
        (folder / f"tablescribe-2020010{i + 1}-000000-{'0' * 11}{i}.zip").write_bytes(b"old")
    out = make_backup(data, table, folder, keep=2)
    assert sorted(p.name for p in folder.iterdir()) == sorted(
        ["tablescribe-20200103-000000-000000000002.zip", "tablescribe-notes.zip", out.name])
