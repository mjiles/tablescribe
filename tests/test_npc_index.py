from tablescribe.npc_index import compare, read_index

NOTE = """# Index
## [[The Guild]]
*People*
\t[[Grimsby Holt]] {GUILD} Smith - brother of [[Nobody Here]]
- [[The Heron|Count Orlo]] hides
\t[Petra] plain
Some text about [[Mentioned Only]].
"""


def test_only_entries_are_read(tmp_path):
    p = tmp_path / "index.md"
    p.write_text(NOTE, encoding="utf-8")
    assert read_index(p) == ["Grimsby Holt", "The Heron", "Count Orlo", "Petra"]
    assert p.read_text(encoding="utf-8") == NOTE


def test_names_are_matched_shortened_asked_about_or_new():
    index = ["Grimsby Holt", "Count Orlo", "Zed Ash", "Zed Oak", "Petra"]
    got = compare(["petra", "Petra", "Grimsby", "Grimsby Hall", "Zed", "Petrah", "Quill", "guard", "Harbor clerk"], index, set())
    assert got == {"Petra": {"is": "same"}, "Grimsby": {"is": "short", "of": ["Grimsby Holt"]},
                   "Grimsby Hall": {"is": "ask", "of": ["Grimsby Holt"]},
                   "Zed": {"is": "ask", "of": ["Zed Ash", "Zed Oak"]},
                   "Petrah": {"is": "ask", "of": ["Petra"]}, "Quill": {"is": "new"}}
    assert compare(["Grimsby"], index, {"grimsby"}) == {"Grimsby": {"is": "new"}}
