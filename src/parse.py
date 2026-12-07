"""Rekord Sparka (tekst jednej partii) -> wiersz DataFrame zgodny z GAME_SCHEMA.

Samo czytanie PGN robią funkcje z projektu 1 (``src/pgn.py``, kopia bez zmian):
``iter_games`` dzieli tekst na nagłówki i ruchy, ``parse_movetext`` wyciąga półruchy,
``parse_time_control`` i ``tempo_class`` liczą tempo tak samo jak w projekcie 1.

Ten moduł niczego nie odrzuca. Wartości, których nie da się odczytać, zostają jako
None, a decyzję, co z nimi zrobić, podejmuje czyszczenie w Sparku (``src/clean.py``),
żeby każdy powód odrzucenia był policzony.
"""

from __future__ import annotations

import re

from pyspark.sql.types import (
    ArrayType, BooleanType, IntegerType, StringType, StructField, StructType,
)

from src.pgn import estimated_seconds, iter_games, parse_movetext, parse_time_control, tempo_class

# Separator rekordów w Hadoopie: pusta linia przed nagłówkiem kolejnej partii.
RECORD_DELIMITER = '\n\n[Event "'
EVENT_PREFIX = '[Event "'

GAME_SCHEMA = StructType([
    StructField("game_id", StringType()),        # ID z adresu Site, np. bcRJNu4b
    StructField("event", StringType()),          # np. "Rated Blitz game" albo turniej
    StructField("utc_date", StringType()),
    StructField("white", StringType()),
    StructField("black", StringType()),
    StructField("result", StringType()),         # 1-0, 0-1, 1/2-1/2 albo inne (do odrzucenia)
    StructField("white_elo", IntegerType()),     # None, gdy nagłówek nie jest liczbą (np. "?")
    StructField("black_elo", IntegerType()),
    StructField("white_title", StringType()),    # GM, FM, ..., BOT albo None
    StructField("black_title", StringType()),
    StructField("eco", StringType()),
    StructField("opening", StringType()),
    StructField("time_control", StringType()),   # surowy nagłówek, np. "180+2"
    StructField("base_seconds", IntegerType()),  # None, gdy TimeControl to "-" albo brak
    StructField("increment", IntegerType()),
    StructField("tempo", StringType()),          # klasa tempa z projektu 1
    StructField("termination", StringType()),    # tylko do opisu danych, NIE jako cecha
    StructField("n_plies", IntegerType()),       # liczba półruchów, tylko do opisu danych
    StructField("has_eval", BooleanType()),      # czy partia ma oceny [%eval]
    StructField("moves", ArrayType(StringType())),  # pierwsze półruchy w SAN (do problemu B)
])

_INTEGER = re.compile(r"[+-]?\d+")


def to_int(value: str | None) -> int | None:
    return int(value) if value is not None and _INTEGER.fullmatch(value) else None


def game_id(site: str | None) -> str | None:
    """``https://lichess.org/bcRJNu4b`` -> ``bcRJNu4b``."""
    if not site:
        return None
    return site.rstrip("/").rsplit("/", 1)[-1] or None


def restore_event(record: str) -> str:
    """Separator zjada początek ``[Event "`` każdej partii poza pierwszą w pliku. Dokładamy go."""
    return record if record.startswith(EVENT_PREFIX) else EVENT_PREFIX + record


def parse_record(record: str, max_plies: int) -> list[tuple]:
    """Tekst rekordu -> lista krotek w kolejności GAME_SCHEMA.

    Rekord to zwykle jedna partia. Lista (a nie pojedyncza krotka) pozwala użyć
    ``flatMap``: pusty rekord daje pustą listę, a gdyby w rekordzie trafiły się dwie
    partie (inny układ pustych linii), żadna nie zginie.
    """
    if not record.strip():
        return []
    rows = []
    for game in iter_games(restore_event(record).splitlines()):
        h = game.headers
        plies = parse_movetext(game.movetext)
        tc = parse_time_control(h.get("TimeControl"))
        base, inc = tc if tc else (None, None)
        rows.append((
            game_id(h.get("Site")),
            h.get("Event"),
            h.get("UTCDate"),
            h.get("White"),
            h.get("Black"),
            h.get("Result"),
            to_int(h.get("WhiteElo")),
            to_int(h.get("BlackElo")),
            h.get("WhiteTitle"),
            h.get("BlackTitle"),
            h.get("ECO"),
            h.get("Opening"),
            h.get("TimeControl"),
            base,
            inc,
            tempo_class(estimated_seconds(base, inc)) if tc else None,
            h.get("Termination"),
            len(plies),
            any(p.eval_cp is not None or p.eval_mate is not None for p in plies),
            [p.san for p in plies[:max_plies]],
        ))
    return rows
