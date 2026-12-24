from pathlib import Path
from tablescribe.config import load_table_config


def test_the_example_table_is_a_meeting():
    cfg = load_table_config(Path("table.example.toml"))
    assert cfg.kind == "meeting" and cfg.host == "Dana" and cfg.players["Robin"] == ""


def test_a_table_with_a_dm_is_a_game(tmp_path):
    p = tmp_path / "t.toml"
    p.write_text('dm = "Dana"\n[players]\nRobin = "Thistle"\n', encoding="utf-8")
    cfg = load_table_config(p)
    assert cfg.game and cfg.host == "Dana" and cfg.players == {"Robin": "Thistle"}


def test_save_glossary_replaces_only_the_glossary(tmp_path):
    import tomllib
    from tablescribe.config import save_glossary
    p = tmp_path / "table.toml"
    p.write_text('# my table\ndm = "Dana"\nglossary = ["Zed",\n  "A]b", # note\n]\n\n'
                 '[players]\nEli = "Orc"\n', encoding="utf-8")
    save_glossary(p, ["Grimsby", 'Say "hi"'])
    text = p.read_text(encoding="utf-8")
    assert text.startswith("# my table\ndm = \"Dana\"\n")
    assert "[players]\nEli = \"Orc\"" in text
    data = tomllib.loads(text)
    assert data["glossary"] == ["Grimsby", 'Say "hi"']
    assert data["dm"] == "Dana" and data["players"] == {"Eli": "Orc"}


def test_save_glossary_adds_key_before_first_table(tmp_path):
    import tomllib
    from tablescribe.config import save_glossary
    p = tmp_path / "table.toml"
    p.write_text('dm = "Dana"\n[players]\nEli = "Orc"\n', encoding="utf-8")
    save_glossary(p, ["Grimsby"])
    data = tomllib.loads(p.read_text(encoding="utf-8"))
    assert data == {"dm": "Dana", "glossary": ["Grimsby"], "players": {"Eli": "Orc"}}
