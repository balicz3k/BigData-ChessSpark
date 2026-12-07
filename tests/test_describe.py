"""Agregaty statystyk opisowych na kilku ręcznie policzonych wierszach."""

from __future__ import annotations

from src.describe import histogram, result_shares


def test_odsetki_wynikow(spark):
    df = spark.createDataFrame(
        [("blitz", "1-0"), ("blitz", "0-1"), ("blitz", "1-0"), ("blitz", "1/2-1/2"), ("bullet", "0-1")],
        ["tempo", "result"],
    )
    rows = {r["tempo"]: r for r in result_shares(df, "tempo")}
    assert rows["blitz"]["n"] == 4
    assert rows["blitz"]["biale_proc"] == 50.0
    assert rows["blitz"]["remis_proc"] == 25.0
    assert rows["bullet"]["czarne_proc"] == 100.0
    assert rows["blitz"]["procent_partii"] == 80.0


def test_histogram_z_ucieciem(spark):
    df = spark.createDataFrame([(-950,), (-10,), (0,), (49,), (50,), (2000,)], ["elo_diff"])
    rows = {r["od"]: r["n"] for r in histogram(df, "elo_diff", 50, clip=800)}
    assert rows == {-800: 1, -50: 1, 0: 2, 50: 1, 800: 1}
