from tablescribe.config import TableConfig
from tablescribe.models import Segment, save_json
from tablescribe.spotlight import report

CFG = TableConfig(kind="game", host="Dana", players={"Robin": "Thistle", "Sam": "Brindle", "Ash": "Vex"})


def lines(spec):
    """(start, seconds, person, role, flags...)"""
    return [Segment(i, a, a + n, f"w{i}", "A", person=p, role=r, flags=list(f))
            for i, (a, n, p, r, *f) in enumerate(spec)]


def save(tmp_path, sid, spec):
    save_json(tmp_path / "sessions" / sid / "labeled.json", lines(spec))


def play(minutes, quiet=(), role="pc:x"):
    """Dana, Robin, Sam in turn, every 20 seconds; Sam silent in `quiet` minutes."""
    out = []
    for t in range(0, minutes * 60, 20):
        who = ["Dana", "Robin", "Sam"][t // 20 % 3]
        if who == "Sam" and t // 60 in quiet:
            who = "Robin"
        out.append((float(t), 18.0, who, "narration" if who == "Dana" else role))
    return out


def by(s):
    return {p["who"]: p for p in s["players"]}


def test_shares_gaps_and_who_was_missing(tmp_path):
    save(tmp_path, "s04", play(40, quiet=range(10, 25)))
    s = report(tmp_path, CFG)["sessions"][0]
    assert s["name"] == "Session 4" and s["missing"] == ["Ash"] and s["dm"] == 33
    assert by(s)["Sam"]["gap"] in (15, 16) and by(s)["Robin"]["gap"] <= 1
    assert by(s)["Sam"]["start"] == 9 * 60 + 58 and by(s)["Sam"]["share"] < by(s)["Robin"]["share"]


def test_breaks_and_table_talk_do_not_make_anyone_quiet(tmp_path):
    a = play(20)
    snack = [(1200.0 + 20 * i, 18.0, "Robin", "ooc") for i in range(60)]
    b = [(t + 6000, *rest) for t, *rest in play(20)]
    save(tmp_path, "s04", a + snack + b)
    assert by(report(tmp_path, CFG)["sessions"][0])["Sam"]["gap"] <= 2


def test_a_line_that_may_be_theirs_ends_a_gap_but_adds_no_share(tmp_path):
    spec = play(40, quiet=range(10, 25))
    i = next(i for i, x in enumerate(spec) if x[0] == 17 * 60 + 20)
    spec[i] = (spec[i][0], 18.0, "Robin", "pc:x", "unclear:Robin|Sam")
    save(tmp_path, "s04", spec)
    assert by(report(tmp_path, CFG)["sessions"][0])["Sam"]["gap"] in (7, 8)


def test_the_longest_stretch_of_the_dm_survives_a_short_reply(tmp_path):
    save(tmp_path, "s04", [(0.0, 50.0, "Dana", "narration"), (50.0, 1.0, "Robin", "pc:Thistle"),
                           (51.0, 49.0, "Dana", "npc:Grimsby"), (100.0, 5.0, "Robin", "pc:Thistle"),
                           (105.0, 10.0, "Dana", "narration")])
    m = report(tmp_path, CFG)["sessions"][0]["monologue"]
    assert (m["seconds"], m["start"], m["session"]) == (100, 0.0, "s04")


def test_quiet_lately_needs_a_pattern(tmp_path):
    save(tmp_path, "s04", play(40, quiet=range(3, 40)))
    assert report(tmp_path, CFG)["quiet"] == []  # one session, and hardly there
    for sid in ("s05-p1", "s06"):
        save(tmp_path, sid, play(60, quiet=range(18, 60)))
    save(tmp_path, "s05-p2", play(2))
    got = report(tmp_path, CFG)
    assert [q["who"] for q in got["quiet"]] == ["Sam"] and got["quiet"][0]["gap"] >= 40
    assert [s["name"] for s in got["sessions"]] == ["Session 6", "Session 5", "Session 4"]
