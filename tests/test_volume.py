import numpy as np
import soundfile as sf

from tablescribe.archive import Session
from tablescribe.models import Segment, save_json
from tablescribe.volume import CEILING, gains, measure, shape

SR = 16000


def tone(level, seconds):
    return level * np.sin(np.arange(int(SR * seconds)) * 0.3)


def loud(x):
    return 20 * np.log10(np.sqrt(np.mean(x ** 2)))


def test_a_quiet_person_is_brought_up_to_the_others(tmp_path):
    sess = Session(tmp_path / "sessions" / "s04")
    segs = [Segment(i, i * 4.0, i * 4.0 + 3, "words", "A", person=("Robin", "Sam")[i % 2]) for i in range(8)]
    sess.root.mkdir(parents=True)
    sf.write(sess.audio, np.concatenate([tone((0.2, 0.08)[i % 2], 4) for i in range(8)]), SR)
    save_json(sess.labeled_json, segs)
    db = measure(tmp_path, ["Robin", "Sam", "Ash"])
    assert db["Robin"] - db["Sam"] > 7 and "Ash" not in db
    g = gains(db, True, {}, ["Robin", "Sam", "Ash"])
    x = np.concatenate([tone(0.2, 3), tone(0.08, 1), tone(0.08, 3)])
    y = shape(x, SR, 0.0, segs[:2], g)
    assert len(y) == len(x) and abs(loud(y[SR:2 * SR]) - loud(y[5 * SR:6 * SR])) < 1
    assert gains(db, False, {"Sam": 4}, ["Robin", "Sam"]) == {"Robin": 0.0, "Sam": 4.0}


def test_nothing_is_pushed_past_full_scale():
    y = shape(tone(0.9, 2), SR, 0.0, [Segment(0, 0, 2, "", None, person="Sam")], {"Sam": 12.0})
    assert np.abs(y).max() <= CEILING + 1e-9 and np.abs(y).max() > 0.9


def test_an_unknown_voice_or_no_change_is_left_alone():
    x = tone(0.3, 1)
    assert np.array_equal(shape(x, SR, 0.0, [Segment(0, 0, 1, "", None)], {"Sam": 6.0}), x)
    assert np.array_equal(shape(x, SR, 0.0, [], {}), x) and len(shape(x[:0], SR, 0, [], {"Sam": 1.0})) == 0
