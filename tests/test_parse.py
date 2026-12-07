"""Parser rekordu bez Sparka: fixtury z projektu 1 i mini.pgn."""

from __future__ import annotations

from src.parse import GAME_SCHEMA, RECORD_DELIMITER, game_id, parse_record, restore_event, to_int

FIELDS = GAME_SCHEMA.fieldNames()


def as_dict(row: tuple) -> dict:
    return dict(zip(FIELDS, row))


def test_krotka_ma_tyle_pol_co_schemat(fixture_text):
    (row,) = parse_record(fixture_text("clk_game.pgn"), max_plies=16)
    assert len(row) == len(FIELDS)


def test_partia_z_projektu_1(fixture_text):
    (row,) = parse_record(fixture_text("clk_game.pgn"), max_plies=16)
    game = as_dict(row)
    assert game["game_id"] == "clk00001"
    assert game["result"] == "0-1"
    assert (game["white_elo"], game["black_elo"]) == (1500, 1700)
    assert (game["base_seconds"], game["increment"]) == (180, 2)
    assert game["tempo"] == "blitz"  # 180 + 40 * 2 = 260 s
    assert game["n_plies"] == 10
    assert game["moves"][:4] == ["e4", "e5", "Nf3", "Nc6"]
    assert game["has_eval"] is False


def test_ocena_eval_i_limit_polruchow(fixture_text):
    (row,) = parse_record(fixture_text("eval_black_worse.pgn"), max_plies=3)
    game = as_dict(row)
    assert game["has_eval"] is True
    assert game["moves"] == ["e4", "e5", "Nf3"]
    assert game["n_plies"] > 3  # liczba półruchów jest z całej partii, nie z ucięcia


def test_brak_elo_zostaje_jako_none(fixture_text):
    (row,) = parse_record(fixture_text("no_elo.pgn"), max_plies=16)
    game = as_dict(row)
    assert game["white_elo"] is None
    assert game["black_elo"] == 1650


def test_rekord_bez_naglowka_event_jak_po_separatorze(fixture_text):
    """Drugi i kolejne rekordy w pliku nie mają początku ``[Event "`` (zjadł go separator)."""
    text = fixture_text("no_eval.pgn")
    cut = text[len('[Event "'):]
    assert parse_record(cut, max_plies=16) == parse_record(text, max_plies=16)
    assert restore_event(cut) == text


def test_podzial_pliku_separatorem_daje_wszystkie_partie(fixture_text):
    """Ręczne odwzorowanie tego, co robi Hadoop: split po separatorze, parsowanie każdego kawałka."""
    records = fixture_text("mini.pgn").split(RECORD_DELIMITER)
    games = [as_dict(row) for rec in records for row in parse_record(rec, max_plies=16)]
    assert len(games) == 11
    assert games[0]["game_id"] == games[1]["game_id"] == "g0000001"  # duplikat zostaje do czyszczenia


def test_wartosci_do_odrzucenia_zostaja_jako_none(fixture_text):
    records = fixture_text("mini.pgn").split(RECORD_DELIMITER)
    games = {g["game_id"]: g for rec in records for g in map(as_dict, parse_record(rec, 16))}
    assert games["g0000003"]["result"] == "*"
    assert games["g0000004"]["white_elo"] is None            # "?"
    assert games["g0000005"]["base_seconds"] is None         # TimeControl "-"
    assert games["g0000005"]["tempo"] is None
    assert games["g0000006"]["white_title"] == "BOT"
    assert games["g0000008"]["n_plies"] == 0                 # sam wynik, bez ruchów
    assert games["g0000010"]["eco"] == "?"


def test_pusty_rekord():
    assert parse_record("", max_plies=16) == []


def test_pomocnicze():
    assert game_id("https://lichess.org/bcRJNu4b") == "bcRJNu4b"
    assert game_id(None) is None
    assert to_int("?") is None
    assert to_int("-5") == -5
    assert to_int(None) is None
