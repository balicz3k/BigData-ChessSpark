"""Testy integracyjne ze Sparkiem: odczyt pliku PGN, rekord = partia, jawny schemat."""

from __future__ import annotations

from pathlib import Path

from src.load_pgn import read_games, read_records
from src.parse import GAME_SCHEMA

MINI = "file://" + str(Path(__file__).parent / "fixtures" / "mini.pgn")


def test_kazdy_rekord_to_jedna_partia(spark):
    records = read_records(spark, MINI).collect()
    assert len(records) == 11
    assert records[0].startswith('[Event "')
    assert all(r.lstrip().startswith(("[Event", "Rated")) for r in records)


def test_dataframe_ma_jawny_schemat(spark):
    df = read_games(spark, MINI, max_plies=16)
    assert df.schema == GAME_SCHEMA
    assert df.count() == 11


def test_male_splity_nie_gubia_ani_nie_dubluja_partii(spark):
    """Split co 700 bajtów tnie partie w połowie. Hadoop ma je mimo to oddać w całości, raz."""
    small = {"mapreduce.input.fileinputformat.split.maxsize": "700"}
    assert read_records(spark, MINI, small).getNumPartitions() > 5
    df = read_games(spark, MINI, max_plies=16, extra_conf=small)
    ids = sorted(r.game_id for r in df.select("game_id").collect())
    assert len(ids) == 11
    assert ids.count("g0000001") == 2  # prawdziwy duplikat w pliku, pozostałe po jednym razie
    assert len(set(ids)) == 10
