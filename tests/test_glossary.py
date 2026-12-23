from pathlib import Path

from tablescribe.glossary import import_vault_names


def _touch(vault: Path, rel: str) -> None:
    p = vault / rel
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text("x", encoding="utf-8")


def test_import_vault_names_skips_system_and_session_notes(tmp_path):
    vault = tmp_path / "vault"
    _touch(vault, "NPCs/Grimsby.md")
    _touch(vault, "Places/Low Market.md")
    _touch(vault, ".obsidian/x.md")
    _touch(vault, "Sessions/Session 4.md")
    _touch(vault, "z_Templates/NPC Page.md")
    assert import_vault_names(vault) == ["Grimsby", "Low Market"]


def test_import_vault_names_skips_all_z_folders_at_any_depth(tmp_path):
    vault = tmp_path / "vault"
    _touch(vault, "NPCs/Grimsby.md")
    _touch(vault, "z_Wiki/Fireball.md")
    _touch(vault, "NPCs/z_assets/Map Stub.md")
    _touch(vault, "z_Maps/Atlas.md")
    assert import_vault_names(vault) == ["Grimsby"]


def test_import_vault_names_folder_filter_and_only_md(tmp_path):
    vault = tmp_path / "vault"
    _touch(vault, "NPCs/Grimsby.md")
    _touch(vault, "NPCs/Grimsby.md.bak")
    _touch(vault, "NPCs/Mira.png")
    _touch(vault, "Places/Low Market.md")
    _touch(vault, "2024 Recap.md")
    _touch(vault, "NPCs/Grimsby copy.md")
    assert import_vault_names(vault, folders=["NPCs"]) == ["Grimsby", "Grimsby copy"]
