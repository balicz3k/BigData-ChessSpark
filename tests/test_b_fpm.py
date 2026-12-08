"""Problem B: elementy transakcji i kategorie reguł."""

from __future__ import annotations

from src.b_fpm import ply_index, rule_category, target_square, transactions


def test_elementy_maja_numer_ruchu_i_strone(spark):
    df = spark.createDataFrame([(["e4", "e5", "Nf3", "Nc6", "Bb5"],)], ["moves"])
    items = transactions(df, n_plies=4).first()["items"]
    assert items == ["1w:e4", "1b:e5", "2w:Nf3", "2b:Nc6"]


def test_krotka_partia_daje_krotsza_transakcje(spark):
    df = spark.createDataFrame([(["d4", "d5"],)], ["moves"])
    assert transactions(df, n_plies=8).first()["items"] == ["1w:d4", "1b:d5"]


def test_indeks_i_pole():
    assert ply_index("1w:e4") == 0
    assert ply_index("2b:Nc6") == 3
    assert target_square("3w:exd5+") == "d5"
    assert target_square("9b:exd1=Q#") == "d1"


def test_kategorie_regul():
    assert rule_category(["1w:e4", "1b:d5", "2w:exd5"], ["2b:Qxd5"]) == "odbicie"
    assert rule_category(["2w:Bg2"], ["1w:g3"]) == "wsteczna"
    assert rule_category(["1w:g3"], ["2w:Bg2"]) == "do_przodu"
    assert rule_category(["1w:e4", "1b:e5"], ["2w:Nf3"]) == "do_przodu"
