"""Czyszczenie w Sparku na mini.pgn: każda reguła ma w fixturze dokładnie jedną partię."""

from __future__ import annotations

from pathlib import Path

import pytest

from src.clean import REASONS, clean, counts_table
from src.config import load_config
from src.load_pgn import read_games

MINI = "file://" + str(Path(__file__).parent / "fixtures" / "mini.pgn")


@pytest.fixture(scope="module")
def cleaned(spark):
    raw = read_games(spark, MINI, max_plies=16).cache()
    games, counts = clean(raw, load_config()["cleaning"])
    return {r.game_id: r for r in games.collect()}, counts


def test_liczniki_odrzucen(cleaned):
    _, counts = cleaned
    assert counts["wszystkie"] == 11
    assert counts["czyste"] == 3
    expected_one = ["duplikat", "wynik", "elo_brak", "elo_zakres", "tempo_brak", "bot", "za_malo_ruchow", "eco_brak"]
    for name in expected_one:
        assert counts[name] == 1, name
    assert counts["brak_id"] == 0
    assert counts["tempo_zerowe"] == 0


def test_liczniki_sumuja_sie_do_wszystkich(cleaned):
    _, counts = cleaned
    assert sum(counts[name] for name in REASONS) + counts["czyste"] == counts["wszystkie"]


def test_zostaja_wlasciwe_partie(cleaned):
    games, _ = cleaned
    assert sorted(games) == ["g0000001", "g0000009", "g0000011"]


def test_kolumny_pochodne(cleaned):
    games, _ = cleaned
    g = games["g0000001"]
    assert g.elo_diff == 50
    assert g.elo_mean == 1475.0
    assert g.eco_group == "C"
    assert g.opening_family == "King's Pawn Game"
    assert g.event_kind == "zwykla"
    assert g.white_score == 1.0
    assert games["g0000009"].white_score == 0.5
    assert games["g0000009"].opening_family == "Sicilian Defense"  # nazwa bez dwukropka
    assert games["g0000011"].event_kind == "arena"
    assert games["g0000011"].white_score == 0.0


def test_tabela_licznikow(cleaned):
    _, counts = cleaned
    rows = counts_table(counts)
    assert rows[0]["powod"] == "wszystkie" and rows[-1]["powod"] == "czyste"
    assert rows[-1]["procent"] == round(100 * 3 / 11, 3)
