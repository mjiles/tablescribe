from tablescribe.flags import Flag, collect_flags, order_flags
from tablescribe.models import Segment


def seg(i, start, role=None, flags=(), confirmed=False):
    return Segment(i, start, start + 1, "x", "C", person="Dana", role=role,
                   flags=list(flags), confirmed=confirmed)


def test_collect_flags_one_per_flag_and_skips_confirmed():
    segs = [seg(0, 0, flags=["crosstalk", "unclear:A|B"]), seg(1, 5, flags=["crosstalk"], confirmed=True),
            seg(2, 9)]
    got = collect_flags(segs)
    assert [(f.segment_id, f.kind) for f in got] == [(0, "crosstalk"), (0, "unclear:A|B")]
    assert all(isinstance(f, Flag) for f in got)


def test_story_lines_before_ooc_then_by_time():
    segs = [seg(0, 0, role="ooc", flags=["crosstalk"]), seg(1, 10, role="npc:Grimsby", flags=["crosstalk"]),
            seg(2, 20, role="narration", flags=["unknown-voice"]),
            seg(3, 5, role="pc:Thistle", flags=["crosstalk"]), seg(4, 2, role="ooc", flags=["crosstalk"])]
    got = order_flags(collect_flags(segs), segs)
    assert [f.segment_id for f in got] == [3, 1, 2, 0, 4]
