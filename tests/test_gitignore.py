from pathlib import Path


def test_gitignore_blocks_private_data():
    rules = Path(".gitignore").read_text()
    for r in ["private/", "data/", "*.m4a", "*.wav", "table.toml"]:
        assert r in rules
