"""Czyszczenie partii w Spark DataFrame i kolumny pochodne.

Kolejność reguł jest stała. Partia, która łamie kilka reguł, liczy się raz, przy
pierwszej z nich, więc liczniki odrzuceń sumują się do liczby wszystkich partii.

Reguły z projektu 1 (te same progi): wynik, brak Elo, brak TimeControl.
Nowe w projekcie 2: brak ID, duplikaty, Elo poza zakresem, zerowe tempo, boty,
partie bez ruchów i brak ECO. Uzasadnienie: docs/DANE.md.
"""

from __future__ import annotations

from pyspark.sql import Column, DataFrame
from pyspark.sql import functions as F

VALID_RESULTS = ("1-0", "0-1", "1/2-1/2")

# Kolejność = kolejność sprawdzania. Opis trafia do tabeli w wynikach.
REASONS = {
    "brak_id": "brak ID partii w nagłówku Site",
    "duplikat": "powtórzone ID partii (zostaje jedno wystąpienie)",
    "wynik": "Result inny niż 1-0, 0-1, 1/2-1/2 (np. *)",
    "elo_brak": "brak WhiteElo/BlackElo albo wartość nie jest liczbą",
    "elo_zakres": "Elo poza zakresem z config.yaml",
    "tempo_brak": "brak TimeControl albo '-' (partie korespondencyjne)",
    "tempo_zerowe": "czas bazowy + inkrement równe 0 albo ujemne",
    "bot": "co najmniej jeden gracz z tytułem BOT",
    "za_malo_ruchow": "mniej półruchów niż próg z config.yaml (partia nie została rozegrana)",
    "eco_brak": "brak kodu ECO albo '?'",
}


def reject_reason(cleaning: dict) -> Column:
    """Kolumna z powodem odrzucenia albo NULL, gdy partia przechodzi.

    Każdy warunek sprawdza NULL jawnie, bo w Sparku porównanie z NULL daje NULL,
    a ``when`` traktuje NULL jak fałsz i partia by przeszła.
    """
    c = F.col
    lo, hi = cleaning["elo_min"], cleaning["elo_max"]
    is_bot = (F.coalesce(c("white_title"), F.lit("")) == "BOT") | (F.coalesce(c("black_title"), F.lit("")) == "BOT")
    reason = (
        F.when(c("result").isNull() | ~c("result").isin(*VALID_RESULTS), "wynik")
        .when(c("white_elo").isNull() | c("black_elo").isNull(), "elo_brak")
        .when(~c("white_elo").between(lo, hi) | ~c("black_elo").between(lo, hi), "elo_zakres")
        .when(c("base_seconds").isNull() | c("increment").isNull(), "tempo_brak")
        .when(c("base_seconds") + c("increment") <= 0, "tempo_zerowe")
    )
    if cleaning["exclude_bots"]:
        reason = reason.when(is_bot, "bot")
    return (
        reason.when(c("n_plies") < cleaning["min_plies"], "za_malo_ruchow")
        .when(c("eco").isNull() | (c("eco") == "?"), "eco_brak")
    )


def add_derived(df: DataFrame) -> DataFrame:
    """Kolumny pochodne liczone w Sparku. Wszystkie są znane przed pierwszym ruchem,
    poza ``white_score``, które jest wynikiem (celem), a nie cechą."""
    c = F.col
    return (
        df.withColumn("elo_diff", c("white_elo") - c("black_elo"))
        .withColumn("elo_mean", (c("white_elo") + c("black_elo")) / 2.0)
        .withColumn("eco_group", F.substring("eco", 1, 1))
        .withColumn("opening_family", F.trim(F.split("opening", ":").getItem(0)))
        .withColumn(
            "event_kind",
            F.when(c("event").contains("tournament"), "arena")
            .when(c("event").contains("swiss"), "swiss")
            .otherwise("zwykla"),
        )
        .withColumn(
            "white_score",
            F.when(c("result") == "1-0", 1.0).when(c("result") == "0-1", 0.0).otherwise(0.5),
        )
    )


def clean(df: DataFrame, cleaning: dict) -> tuple[DataFrame, dict[str, int]]:
    """Zwraca (czyste partie z kolumnami pochodnymi, liczniki odrzuceń z ``REASONS`` + ``wszystkie``).

    Liczniki wymagają kilku akcji na tych samych danych, dlatego wejście trzeba
    wcześniej utrwalić (``persist``) – inaczej Spark parsowałby PGN kilka razy.
    """
    total = df.count()
    with_id = df.filter(F.col("game_id").isNotNull())
    n_with_id = with_id.count()
    unique = with_id.dropDuplicates(["game_id"])
    n_unique = unique.count()

    flagged = unique.withColumn("reject", reject_reason(cleaning))
    by_reason = {r["reject"]: r["count"] for r in flagged.groupBy("reject").count().collect()}

    counts = {"wszystkie": total, "brak_id": total - n_with_id, "duplikat": n_with_id - n_unique}
    counts.update({name: by_reason.get(name, 0) for name in REASONS if name not in counts})
    counts["czyste"] = by_reason.get(None, 0)

    good = add_derived(flagged.filter(F.col("reject").isNull()).drop("reject"))
    return good, counts


def counts_table(counts: dict[str, int]) -> list[dict]:
    """Liczniki -> wiersze tabeli (powód, opis, liczba, odsetek wszystkich partii)."""
    total = counts["wszystkie"]
    rows = [{"powod": "wszystkie", "opis": "partie odczytane z PGN", "liczba": total, "procent": 100.0}]
    for name, desc in REASONS.items():
        rows.append({"powod": name, "opis": desc, "liczba": counts[name], "procent": round(100 * counts[name] / total, 3)})
    rows.append({"powod": "czyste", "opis": "partie po czyszczeniu", "liczba": counts["czyste"],
                 "procent": round(100 * counts["czyste"] / total, 3)})
    return rows
