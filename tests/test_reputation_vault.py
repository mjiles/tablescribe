from pathlib import Path
from types import SimpleNamespace

import pytest

from tablescribe.config import TableConfig
from tablescribe.reputation import EMPTY, parse
from tablescribe.reputation_vault import (VaultError, change, characters, factions, guess_members, link,
                                          read, unlinked)
from tablescribe.settings import BadSetting, choose, load_config


def note(path: Path, text: str) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(text.encode("utf-8"))
    return path


@pytest.fixture
def vault(tmp_path):
    world, screen = tmp_path / "vault" / "World", tmp_path / "vault" / "Screen"
    guard = note(world / "Factions" / "Harbor Guard.md",
                 "---\ntype: faction\nsummary: The city's watch, which keeps the docks.\nsecret: The captain is bribed.\n---\n"
                 "# Harbor Guard\n## Common Knowledge\nThey wear blue.\n## Overview #dm-only\nAll are bribed.\n")
    note(world / "Factions" / "Baker's Guild.md", "---\r\ntype: faction\r\n---\r\n# Baker's Guild\r\nBread.\r\n")
    note(world / "People" / "Captain Oda.md", "---\ntype: npc\ntags: [npc, harbor-guard]\n---\n# Captain Oda\nTall.\n")
    note(world / "People" / "Finch.md", "---\ntype: npc\nhidden: true\ntags:\n  - npc\n  - bakers-guild\n---\n# Finch\nShort.\n")
    note(world / "People" / "Wren.md", "---\ntype: npc\ntags: [npc]\n---\n# Wren\nQuiet.\n")
    note(screen / "Players" / "Bram Holloway.md", "---\ntype: pc\naliases: [Bram, Brammy]\n---\n# Bram Holloway\n")
    cfg = TableConfig(kind="game", host="Dana", players={"Robin": "Bram", "Sam": "Thistle"},
                      notes=[str(world / "Factions"), str(world / "People")], reputation=str(screen / "Reputation.md"))
    return SimpleNamespace(data=tmp_path / "data", cfg=cfg, guard=guard, note=screen / "Reputation.md", world=world)


def test_an_edit_made_meanwhile_is_kept(tmp_path):
    p, seen = tmp_path / "Reputation.md", []
    p.write_text("a\n", encoding="utf-8", newline="\n")

    def edit(text):
        if not seen:
            p.write_text("a\nmine\n", encoding="utf-8", newline="\n")
        seen.append(text)
        return text + "new\n"
    backup = change(tmp_path / "data", p, edit)
    assert p.read_text(encoding="utf-8") == "a\nmine\nnew\n"
    assert backup.read_text(encoding="utf-8") == "a\nmine\n"


def test_a_note_that_keeps_changing_is_left_alone(tmp_path):
    p = note(tmp_path / "R.md", "0")

    def edit(text):
        p.write_text(text + "x", encoding="utf-8")
        return "mine"
    with pytest.raises(VaultError, match="keeps changing"):
        change(tmp_path / "data", p, edit)
    assert "mine" not in p.read_text(encoding="utf-8")


def test_nothing_is_written_when_nothing_changes(tmp_path):
    p = note(tmp_path / "R.md", "a\r\n")
    assert change(tmp_path / "data", p, lambda t: t) is None
    assert not (tmp_path / "data").exists() and p.read_bytes() == b"a\r\n"


def test_a_failed_write_leaves_the_old_note(tmp_path, monkeypatch):
    p = note(tmp_path / "R.md", "a\n")

    def no(self, target):
        raise PermissionError("open elsewhere")
    monkeypatch.setattr(Path, "replace", no)
    with pytest.raises(VaultError, match="could not be saved"):
        change(tmp_path / "data", p, lambda t: t + "b\n")
    assert p.read_bytes() == b"a\n" and [x.name for x in tmp_path.glob("R*")] == ["R.md"]


def test_the_first_note_is_made(vault):
    assert read(vault.cfg) == EMPTY and not vault.note.exists()
    assert change(vault.data, vault.note, lambda t: t.replace("## Members", "## Bakers\n\n## Members")) is None
    assert "## Bakers" in read(vault.cfg)


def test_public_text_only(vault):
    got = {f.name: f.about for f in factions(vault.cfg)}
    assert set(got) == {"Harbor Guard", "Baker's Guild"}
    assert "keeps the docks" in got["Harbor Guard"] and "blue" in got["Harbor Guard"]
    assert "bribed" not in got["Harbor Guard"]


def test_short_names_find_the_full_note(vault):
    assert characters(vault.cfg) == {"Bram": "Bram Holloway", "Thistle": "Thistle"}


def test_a_name_that_fits_two_notes_is_left_as_it_is(vault):
    note(vault.note.parent / "Players" / "Bram Oakes.md", "---\ntype: pc\n---\n# Bram Oakes\n")
    note(vault.note.parent / "Players" / "Bram Holloway.md", "---\ntype: pc\n---\n# Bram Holloway\n")
    assert characters(vault.cfg)["Bram"] == "Bram"


def test_members_are_guessed_from_tags_and_hidden_ones_are_secret(vault):
    assert guess_members(vault.cfg) == {"Captain Oda": [("Harbor Guard", False)],
                                        "Finch": [("Baker's Guild", True)]}


def test_linking_leaves_the_rest_byte_for_byte(vault):
    guard, baker = vault.guard, vault.guard.with_name("Baker's Guild.md")
    before = guard.read_bytes(), baker.read_bytes()
    assert set(unlinked(vault.cfg)) == {guard, baker}
    assert set(link(vault.data, vault.cfg, unlinked(vault.cfg))) == {guard, baker}
    assert guard.read_bytes() == before[0] + b"\n## Reputation #dm-only\n![[Reputation#Harbor Guard]]\n"
    assert baker.read_bytes() == before[1] + b"\r\n## Reputation #dm-only\r\n![[Reputation#Baker's Guild]]\r\n"
    assert set(parse(read(vault.cfg)).factions) == {"Harbor Guard", "Baker's Guild"}
    assert unlinked(vault.cfg) == [] and link(vault.data, vault.cfg, [guard]) == []


def test_only_faction_notes_can_be_linked(vault):
    other = vault.world / "People" / "Wren.md"
    before = other.read_bytes()
    assert link(vault.data, vault.cfg, [other]) == [] and other.read_bytes() == before


def test_the_setting(vault, tmp_path):
    table = tmp_path / "none.toml"
    choose(vault.data, table, "notes", vault.cfg.notes)
    with pytest.raises(BadSetting, match="outside the folders"):
        choose(vault.data, table, "reputation", str(vault.world / "People" / "Reputation.md"))
    for bad in (str(tmp_path / "gone" / "R.md"), str(vault.note.with_suffix(".txt")), 3):
        with pytest.raises(BadSetting):
            choose(vault.data, table, "reputation", bad)
    choose(vault.data, table, "reputation", f'"{vault.note}"')
    assert load_config(vault.data, table).reputation == str(vault.note)
    choose(vault.data, table, "reputation", "")
    assert load_config(vault.data, table).reputation is None
    table.write_text(f"dm = 'Dana'\n[obsidian]\nreputation = '{vault.note}'\n", encoding="utf-8")
    assert load_config(tmp_path / "d2", table).reputation == str(vault.note)


def test_a_hidden_faction_says_nothing_about_itself(vault):
    note(vault.world / "Factions" / "Pale Cult.md", "---\ntype: faction\nhidden: true\nsummary: s\n---\n# Pale Cult\nBones.\n")
    note(vault.world / "Factions" / "Night Court.md", "---\ntype: faction\ntags: [dm-secret]\nsummary: s\n---\n# Night Court\nOwls.\n")
    about = {f.name: f.about for f in factions(vault.cfg)}
    assert about["Pale Cult"] == about["Night Court"] == "" and about["Harbor Guard"]


def test_only_the_named_notes_are_linked(vault):
    from tablescribe.reputation_page import link_notes
    link_notes(vault.data, vault.cfg, ["Harbor Guard"])
    assert [p.stem for p in unlinked(vault.cfg)] == ["Baker's Guild"]


def test_the_note_never_ends_up_in_the_continuity_folders(vault, tmp_path):
    from tablescribe.continuity import read_notes
    table = tmp_path / "table.toml"
    table.write_text('kind = "game"\n', encoding="utf-8")
    choose(vault.data, table, "reputation", vault.cfg.reputation)
    with pytest.raises(BadSetting, match="reputation note"):
        choose(vault.data, table, "notes", [str(tmp_path / "vault")])
    note(vault.note, "## Harbor Guard\n- [[Bram]]: 0\n\t- Not known yet: [Session 2] -4: wore a stolen uniform to get in\n")
    assert "Reputation" not in [n for n, _ in read_notes([str(tmp_path / "vault")], vault.cfg.reputation)]
