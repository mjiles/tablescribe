import json
from pathlib import Path

import pytest

from tablescribe.reputation import (EMPTY, BrokenNote, Deed, add_deed, add_faction, find_out, parse,
                                    same_line, set_member, standing, take_back, total)

CASES = json.loads((Path(__file__).parent / "fixtures" / "reputation_cases.json").read_text(encoding="utf-8"))
NOTE = ("# Reputation #dm-only\n\n## Harbor Guard\nMy own words.\n- [[Bram]]: -3 Wary\n"
        "\t- [Session 12] -1 (0 to -1): argued with a guard. (0:41:10)\n"
        "\t- [Session 14] -2 (-1 to -3): refused the toll. (1:12:30)\n"
        "\t- Not known yet: [Session 16] -4: wore a stolen uniform. (2:05:44) #dm-only\n\n"
        "## Members\n- [[Captain Oda]]: Harbor Guard\n- [[Finch]]: Smugglers #dm-only\n")
SECRET = next(ln for ln in NOTE.splitlines() if "Not known" in ln)


@pytest.mark.parametrize("case", CASES, ids=lambda c: c["name"])
def test_shared_cases(case):
    book = parse(case["text"])
    got = {f: {c: {"total": total(d), "standing": standing(total(d)), "secret": sum(not x.known for x in d)}
               for c, d in cs.items()} for f, cs in book.factions.items()}
    assert got == case["factions"]
    assert {n: [list(m) for m in ms] for n, ms in book.members.items()} == case["members"]
    assert [[t.faction, t.line] for t in book.broken] == case["broken"]


def test_the_parts_of_a_deed():
    a, _, c = parse(NOTE).factions["Harbor Guard"]["Bram"]
    assert (a.session, a.points, a.text, a.at, a.known) == (12, -1, "argued with a guard.", "0:41:10", True)
    assert (c.session, c.points, c.text, c.at, c.known) == (16, -4, "wore a stolen uniform.", "2:05:44", False)


def test_an_older_deed_goes_in_session_order_and_totals_follow():
    out, line = add_deed(NOTE, "Harbor Guard", "Bram", Deed(13, 2, "paid a fine"))
    assert line == "\t- [Session 13] +2 (-1 to +1): paid a fine"
    assert out.index("[Session 12]") < out.index("[Session 13]") < out.index("[Session 14]")
    assert "[Session 14] -2 (+1 to -1): refused the toll. (1:12:30)" in out
    assert "- [[Bram]]: -1 Neutral" in out and "My own words." in out


def test_the_oldest_deed_goes_first_and_a_secret_one_has_no_totals():
    out, _ = add_deed(NOTE, "Harbor Guard", "Bram", Deed(2, 1, "helped"))
    assert out.index("[Session 2]") < out.index("[Session 12]")
    out, line = add_deed(NOTE, "Harbor Guard", "Bram", Deed(17, -1, "lied", "0:00:05", False))
    assert line == "\t- Not known yet: [Session 17] -1: lied (0:00:05) #dm-only" and "-3 Wary" in out


def test_a_new_faction_and_character():
    out, line = add_deed(EMPTY, "Bakers", "Bram Holloway", Deed(3, 4, "saved the shop"), "Bram")
    assert "## Bakers\n- [[Bram Holloway|Bram]]: +4 Liked\n" + line in out
    assert out.index("## Bakers") < out.index("## Members") and add_faction(out, "bakers") == out
    again, _ = add_deed(out, "Bakers", "Bram Holloway", Deed(4, 1, "came back"), "Bram")
    assert again.count("[[Bram Holloway") == 1 and "+5 Liked" in again


def test_finding_out_replaces_the_secret_line():
    out, line = find_out(NOTE, "Harbor Guard", "Bram", SECRET, 18, -4, "found out about the uniform")
    assert line == "\t- [Session 18] -4 (-3 to -7): found out about the uniform (Session 16, 2:05:44)"
    assert "Not known yet" not in out and "- [[Bram]]: -7 Hostile" in out
    assert take_back(out, "Harbor Guard", "Bram", line, put_back=SECRET) == NOTE


def test_only_a_deed_that_is_not_known_can_be_found_out():
    known = next(ln for ln in NOTE.splitlines() if "refused" in ln)
    with pytest.raises(ValueError):
        find_out(NOTE, "Harbor Guard", "Bram", known, 18, -4, "found out")


@pytest.mark.parametrize("text", [NOTE, NOTE.replace("\n", "\r\n"), "\ufeff" + NOTE])
def test_adding_then_taking_back_changes_nothing(text):
    out, line = add_deed(text, "Harbor Guard", "Bram", Deed(18, 1, "helped"))
    assert out != text and take_back(out, "Harbor Guard", "Bram", line) == text
    assert "\r\n" not in text or "\n" not in out.replace("\r\n", "")


def test_a_line_that_is_gone_is_not_taken_back():
    with pytest.raises(ValueError, match="changed in the note"):
        take_back(NOTE, "Harbor Guard", "Bram", "\t- [Session 3] +1: nope")


def test_a_typo_blocks_only_its_faction():
    bad = NOTE.replace("-2 (-1 to -3)", "-x") + "\n## Bakers\n"
    assert [t.line for t in parse(bad).broken] == [7]
    with pytest.raises(BrokenNote, match="line 7"):
        add_deed(bad, "Harbor Guard", "Bram", Deed(18, 1, "helped"))
    assert "+1 Neutral" in add_deed(bad, "Bakers", "Bram", Deed(18, 1, "helped"))[0]


def test_no_reason_no_change():
    with pytest.raises(ValueError, match="Say why"):
        add_deed(NOTE, "Harbor Guard", "Bram", Deed(18, 1, "  "))
    with pytest.raises(ValueError, match="Say why"):
        find_out(NOTE, "Harbor Guard", "Bram", SECRET, 18, -4, "")


def test_a_reason_stays_on_one_line_and_cannot_hide_itself():
    out, line = add_deed(NOTE, "Harbor Guard", "Bram", Deed(18, 1, "helped\n## Members\n- x #dm-only"))
    assert line.endswith("helped ## Members - x") and len(out.splitlines()) == len(NOTE.splitlines()) + 1


def test_a_bullet_typed_without_a_reason_counts_and_is_listed():
    text = NOTE.replace("\t- [Session 12]", "\t- [Session 1] +3\n\t- [Session 12]")
    book = parse(text)
    assert total(book.factions["Harbor Guard"]["Bram"]) == 0
    assert [t.line for t in book.unexplained] == [6] and not book.broken


def test_words_after_the_standing_are_kept():
    text = NOTE.replace("-3 Wary", "-3 Wary, for now")
    assert "- [[Bram]]: -2 Neutral, for now" in add_deed(text, "Harbor Guard", "Bram", Deed(18, 1, "x"))[0]


def test_members_are_replaced_for_one_npc_only():
    out = set_member(NOTE, "Finch", [("Harbor Guard", False), ("Bakers", True)])
    assert parse(out).members == {"Captain Oda": [("Harbor Guard", False)],
                                  "Finch": [("Harbor Guard", False), ("Bakers", True)]}
    assert set_member(set_member(NOTE, "Wren", [("Bakers", False)]), "Wren", []) == NOTE
    assert "[[Wren]]: Bakers" in set_member("# Mine\n", "Wren", [("Bakers", False)])


def test_lines_are_the_same_whatever_their_totals():
    assert same_line("\t- [Session 1] +1 (0 to +1): a", "\t- [Session 1] +1 (+4 to +5): a")
    assert not same_line("\t- [Session 1] +1 (0 to +1): a", "\t- [Session 1] +2 (0 to +2): a")


SPACED = ("## Harbor Guard\n- [[Bram]]: -1 Neutral\n  - [Session 1] -1: argued\n"
          "  - Not known yet: [Session 2] -4: a stolen uniform #dm-only\n")
NAMES = {"bram": "Bram Holloway", "bram holloway": "Bram Holloway"}


def of(text, who="Bram", names=None):
    return parse(text, names).factions["Harbor Guard"][who]


def test_new_deeds_use_the_indent_that_is_there():
    text, line = add_deed(SPACED, "Harbor Guard", "Bram", Deed(4, -4, "burned the pier"))
    assert line.startswith("  - [Session 4]") and total(of(text)) == -5
    assert take_back(text, "Harbor Guard", "Bram", line) == add_totals(SPACED)
    secret = SPACED.splitlines()[3]
    text, line = find_out(SPACED, "Harbor Guard", "Bram", secret, 5, -4, "saw it")
    assert total(of(text)) == -5
    assert take_back(text, "Harbor Guard", "Bram", line, secret) == add_totals(SPACED)


def add_totals(text):
    return text.replace("] -1: argued", "] -1 (0 to -1): argued")


@pytest.mark.parametrize("link", ["Bram", "Players/Bram Holloway|Bram"])
def test_a_short_name_or_a_folder_is_the_same_character(link):
    text = f"## Harbor Guard\n- [[{link}]]: -3 Wary\n\t- [Session 1] -3: x\n"
    text, line = add_deed(text, "Harbor Guard", "Bram Holloway", Deed(2, -2, "y"), "Bram", NAMES)
    assert f"- [[{link}]]: -5 Wary\n" in text and text.count("[[") == 1
    assert total(of(text, "Bram Holloway", NAMES)) == -5
    assert "-3 Wary" in take_back(text, "Harbor Guard", "Bram Holloway", line, names=NAMES)


def test_other_lines_with_a_link_are_left_alone():
    mine = "- [[Captain Oda]] runs the docks\n- [[Pell]]: 2nd in command\n"
    text, _ = add_deed(f"## Harbor Guard\n{mine}", "Harbor Guard", "Bram", Deed(1, 1, "x"))
    assert mine in text
    text, _ = add_deed(text, "Harbor Guard", "Pell", Deed(1, 1, "x"))
    assert "- [[Pell]]: +1 Neutral 2nd in command\n" in text


NESTED = ("## Harbor Guard\n- [[Bram]]: 0 Neutral\n\t- Not known yet: [Session 1] -4: a uniform #dm-only\n"
          "\t\t- 3 guards saw it\n\t\t- ask Oda\n\t- [Session 2] +1 (0 to +1): a fine\n")


def test_words_under_a_deed_go_with_it():
    secret = NESTED.splitlines()[2]
    text, line = find_out(NESTED, "Harbor Guard", "Bram", secret, 3, -4, "told")
    assert text.endswith(f"{line}\n\t\t- 3 guards saw it\n\t\t- ask Oda\n") and total(of(text)) == -3
    back = take_back(text, "Harbor Guard", "Bram", line, secret)
    assert parse(back).broken == [] and total(of(back)) == 1 and "\t\t- 3 guards saw it\n\t\t- ask Oda\n" in back


def test_a_deed_with_words_under_it_is_not_taken_out():
    with pytest.raises(ValueError, match="written under"):
        take_back(NESTED, "Harbor Guard", "Bram", NESTED.splitlines()[2])


def test_nothing_else_may_turn_into_a_deed():
    loose = NESTED.replace("#dm-only\n\t\t- 3", "#dm-only\n\n\t\t- 3")
    with pytest.raises(ValueError, match="Obsidian"):
        take_back(loose, "Harbor Guard", "Bram", NESTED.splitlines()[2])


def test_totals_are_only_what_follows_the_points():
    assert same_line("\t- [Session 1] -2 (0 to -2): lost (2 to 1)", "- [Session 1] -2: lost (2 to 1)")
    assert not same_line("- [Session 1] -2: lost (2 to 1)", "- [Session 1] -2: lost")


def test_a_tag_before_the_number_does_not_stop_an_edit():
    text = "## Harbor Guard\n- [[Bram]]: 0\n\t- #dm-only [Session 2] -4: x\n"
    assert total(of(add_deed(text, "Harbor Guard", "Bram", Deed(3, 1, "y"))[0])) == -3


def test_a_mark_at_the_start_of_the_file_does_not_hide_the_members():
    assert set_member("\ufeff## Members\n", "Finch", [("Smugglers", False)]).count("## Members") == 1


def test_a_windows_note_without_a_last_newline_keeps_clean_line_ends():
    note = SPACED.rstrip("\n").replace("\n", "\r\n")
    text, line = find_out(note, "Harbor Guard", "Bram", SPACED.splitlines()[3], 5, -4, "saw it")
    back = take_back(text, "Harbor Guard", "Bram", line, SPACED.splitlines()[3])
    for t in (text, back, take_back(text, "Harbor Guard", "Bram", line)):
        assert "\r\r" not in t and not t.endswith("\r")
