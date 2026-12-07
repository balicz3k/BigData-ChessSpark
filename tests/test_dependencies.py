"""Wzór Elo i test chi-kwadrat na danych, w których zależność jest oczywista."""

from __future__ import annotations

import pytest

from src.dependencies import chi_square, expected_score


def test_wzor_elo():
    assert expected_score(0) == 0.5
    assert expected_score(400) == pytest.approx(10 / 11)
    assert expected_score(-200) + expected_score(200) == pytest.approx(1.0)


def test_chi2_wykrywa_zaleznosc_od_tempa(spark):
    # W "bullet" zawsze wygrywają białe, w "rapid" zawsze czarne; reszta cech bez związku.
    rows = [("bullet", "C", "zwykla", "0", "1-0")] * 50 + [("rapid", "C", "zwykla", "0", "0-1")] * 50
    df = spark.createDataFrame(rows, ["tempo", "eco_group", "event_kind", "elo_diff_bin", "result"])
    result = {r["cecha"]: r for r in chi_square(df)}
    assert result["tempo"]["p_value"] < 1e-6
    assert result["tempo"]["v_cramera"] == pytest.approx(1.0)
    assert result["tempo"]["poziomy"] == 2
