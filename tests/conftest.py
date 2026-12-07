"""Wspólne pomoce testowe: ścieżki fixtur i jedna lokalna SparkSession na wszystkie testy."""

from __future__ import annotations

from pathlib import Path

import pytest

FIXTURES = Path(__file__).parent / "fixtures"


@pytest.fixture
def fixture_text():
    """Zwraca funkcję: nazwa pliku fixtury -> jego tekst."""
    return lambda name: (FIXTURES / name).read_text(encoding="utf-8")


@pytest.fixture(scope="session")
def spark():
    """Spark lokalnie na 2 rdzeniach. Start trwa kilka sekund, więc jedna sesja na cały przebieg."""
    from src.config import load_config
    from src.spark_session import get_spark

    session = get_spark(load_config("probka"), "testy", master="local[2]")
    session.conf.set("spark.sql.shuffle.partitions", "4")
    yield session
    session.stop()
