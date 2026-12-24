from tablescribe.config import TableConfig
from tablescribe.glossary import key_names
from tablescribe.models import Segment, save_json


def save(data, sid, text, heard=None):
    save_json(data / "sessions" / sid / "labeled.json",
              [Segment(0, 0, 5, text, "A", source_text=heard or text)])


def test_names_people_say_come_first_and_everyday_words_stay_out(tmp_path):
    cfg = TableConfig(kind="game", host="Dana", players={"Sam": "Brindle"},
                      glossary=["Aldous", "Grimsby", "Path", "Orla Fenwick", "Varnholt"])
    save(tmp_path, "s01", "Varnholt " * 3 + "Grimsby", "Varnholt " * 3 + "Grimsbee")
    save(tmp_path, "s02", "Orla Orla Orla Grimsby Grimsby Path path path the path")
    assert key_names(tmp_path, cfg) == ["Brindle", "Orla", "Grimsby", "Varnholt"]
    assert key_names(tmp_path, cfg, but="s02") == ["Brindle", "Varnholt", "Grimsby"]
    assert key_names(tmp_path, cfg, limit=20) == ["Brindle", "Orla"]


def test_the_first_recording_uses_the_glossary_as_written(tmp_path):
    cfg = TableConfig(kind="game", host="Dana", players={"Sam": "Brindle"}, glossary=["Varnholt", "Aldous"])
    assert key_names(tmp_path, cfg) == ["Brindle", "Varnholt", "Aldous"]
