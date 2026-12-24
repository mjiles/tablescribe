import json

from tablescribe.models import Segment, save_json
from tablescribe.search import Library, _sound


def save(data, sid, spec):
    save_json(data / "sessions" / sid / "labeled.json",
              [Segment(i, float(a), a + 2.0, text, "A", person=p, role=r, flags=list(f))
               for i, (a, p, r, text, *f) in enumerate(spec)])


def texts(found):
    return [[s.text for s, _ in m.lines] for m in found.moments]


def lib(tmp_path):
    save(tmp_path, "s04", [
        (0, "Dana", "narration", "The old library is full of Grimoires."),
        (5, "Robin", "pc:Thistle", "Did Grimsby\u2019s letter say who took one?"),
        (100, "Sam", "ooc", "Pass the chips"),
        (300, "Dana", "npc:Grimsby", "I never lost a single grimoire, friend.")])
    save(tmp_path, "s10", [
        (0, "Dana", "npc:grimsby", "You again."),
        (8, None, None, "Ask Grimzby about the third step", "crosstalk-confirmed:Robin,Sam")])
    return Library(tmp_path)


def test_newest_session_first_and_word_starts_count(tmp_path):
    l = lib(tmp_path)
    got = l.search("grim")
    assert [m.session for m in got.moments] == ["s10", "s04", "s04"]
    assert [m.session for m in l.search("grim", oldest_first=True).moments] == ["s04", "s04", "s10"]
    assert (got.total, got.sessions) == (3, 2)
    assert l.search("grimoire").total == 2    # and "Grimoires"
    assert l.search("rimoire").moments == []  # not from the middle of a word


def test_all_words_must_be_said_close_together(tmp_path):
    l = lib(tmp_path)
    assert texts(l.search("grimoire grimsby")) == [
        ["The old library is full of Grimoires.", "Did Grimsby\u2019s letter say who took one?"]]
    assert l.search("grimoire chips").moments == []


def test_quotes_want_the_words_in_a_row(tmp_path):
    l = lib(tmp_path)
    assert texts(l.search('"third st"')) == [["Ask Grimzby about the third step"]]
    assert l.search('"step third"').moments == []
    assert l.search('"  " / ,').moments == []


def test_marks_show_where_the_words_are(tmp_path):
    line, marks = lib(tmp_path).search("grimsby letter").moments[0].lines[0]
    assert [line.text[a:b] for a, b in marks] == ["Grimsby\u2019s", "letter"]


def test_misheard_names_are_offered_and_taken_with_a_slash(tmp_path):
    l = lib(tmp_path)
    got = l.search("Grimsby")
    assert {"word": "grimzby", "for": "grimsby", "count": 1} in got.alike
    assert [m.session for m in got.moments] == ["s04"]
    both = l.search("Grimsby/grimzby")
    assert [m.session for m in both.moments] == ["s10", "s04"]
    assert "grimzby" not in [a["word"] for a in both.alike]
    assert _sound("carl") == _sound("karl") != _sound("earl")


def test_what_one_person_or_character_said(tmp_path):
    l = lib(tmp_path)
    assert l.search("grimsby").voices == [{"name": "Grimsby", "count": 2}]
    assert texts(l.search("", who="npc:Grimsby")) == [
        ["You again."], ["I never lost a single grimoire, friend."]]
    assert texts(l.search("grimoire", who="Dana")) == [
        ["The old library is full of Grimoires."], ["I never lost a single grimoire, friend."]]
    assert texts(l.search("step", who="Sam")) == [["Ask Grimzby about the third step"]]
    assert l.search("").moments == []


def test_characters_joined_by_the_user_are_one(tmp_path):
    l = lib(tmp_path)
    save(tmp_path, "s11", [(0, "Dana", "npc:The Clerk", "Next!")])
    (tmp_path / "characters.json").write_text(json.dumps({"same": {"The Clerk": "Grimsby"}}))
    assert texts(l.search("", who="npc:Grimsby"))[0] == ["Next!"]
    assert l.search("clerk", who="npc:The Clerk").moments == []


def test_changed_transcripts_are_read_again_and_the_limit_keeps_the_count(tmp_path):
    l = lib(tmp_path)
    assert l.search("dragon").total == 0
    save(tmp_path, "s12", [(k * 60, "Sam", None, "A dragon!") for k in range(5)])
    got = l.search("dragon", limit=2)
    assert len(got.moments) == 2 and got.total == 5


def test_parts_of_a_session_stay_in_the_order_played(tmp_path):
    for sid in ("s05-p2", "s05-p1", "extra"):
        save(tmp_path, sid, [(0, "Sam", None, "a door")])
    assert [m.session for m in Library(tmp_path).search("door").moments] == ["s05-p1", "s05-p2", "extra"]


def test_a_word_that_is_said_does_not_find_longer_words(tmp_path):
    save(tmp_path, "s04", [(0, "Sam", None, "Ask Flint."), (60, "Sam", None, "A flintlock."),
                           (120, "Sam", None, "Two libraries")])
    l = Library(tmp_path)
    assert texts(l.search("flint")) == [["Ask Flint."]]
    assert l.search("fli").total == 2 and l.search("library").total == 0
    save(tmp_path, "s05", [(0, "Sam", None, "a library")])
    assert l.search("library").total == 2
