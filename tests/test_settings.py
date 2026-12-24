import pytest

from tablescribe.config import TableConfig, load_table_config
from tablescribe.pipeline import Settings
from tablescribe.settings import BadSetting, choose, load_choices, load_config, take_back


@pytest.fixture
def place(tmp_path):
    table = tmp_path / "table.toml"
    table.write_text('dm = "Dana"\nglossary = ["Zorp"]\n[players]\nRobin = "Thistle"\n', encoding="utf-8")
    return tmp_path / "data", table


def test_an_old_table_is_a_game_and_a_new_one_is_not(tmp_path, place):
    assert load_config(*place).game
    t = tmp_path / "t.toml"
    t.write_text('kind = "meeting"\nhost = "Dana"\npeople = ["Robin", "Sam"]\n', encoding="utf-8")
    cfg = load_table_config(t)
    assert cfg.people == ["Dana", "Robin", "Sam"] and not cfg.game
    t.write_text('people = ["Robin"]\n', encoding="utf-8")
    assert load_table_config(t).kind == "conversation"
    t.write_text('kind = "party"\n', encoding="utf-8")
    with pytest.raises(ValueError):
        load_table_config(t)


def test_choices_go_on_top_and_can_be_taken_back(place):
    data, table = place
    before = table.read_text(encoding="utf-8")
    choose(data, table, "naming", "careful")
    choose(data, table, "volume", {"Robin": 3, "Dana": 0})
    cfg = load_config(data, table)
    assert cfg.volume == {"Robin": 3.0} and Settings.of(cfg).threshold > Settings().threshold
    take_back(data, "naming")
    assert load_config(data, table).naming == "normal" and load_choices(data) == {"volume": {"Robin": 3.0}}
    assert table.read_text(encoding="utf-8") == before


def test_normal_is_what_was_tested():
    assert Settings.of(TableConfig()) == Settings()


def test_names_to_listen_for_stay_in_the_table(place, tmp_path):
    data, table = place
    choose(data, table, "glossary", ["Zorp", " Grimsby ", "Zorp"])
    assert load_table_config(table).glossary == ["Zorp", "Grimsby"] and load_choices(data) == {}
    choose(tmp_path / "d2", tmp_path / "none.toml", "glossary", ["Zorp"])
    assert load_config(tmp_path / "d2", tmp_path / "none.toml").glossary == ["Zorp"]


@pytest.mark.parametrize("key,value", [
    ("kind", "party"), ("naming", 3), ("players", {"A": "", "a": ""}), ("players", {"A,B": ""}),
    ("players", {"Guest": ""}), ("volume", {"A": 99}), ("volume", {"A": True}), ("even", "yes"),
    ("npc_index", "nowhere.md"), ("part_order", [])])
def test_nonsense_is_refused(place, key, value):
    with pytest.raises(BadSetting):
        choose(*place, key, value)
    assert load_choices(place[0]) == {}


def test_a_damaged_choice_does_not_stop_the_program(place):
    place[0].mkdir()
    (place[0] / "settings.json").write_text('{"kind": 7, "naming": "eager"}', encoding="utf-8")
    cfg = load_config(*place)
    assert cfg.kind == "game" and cfg.naming == "eager"
