"""Problem A, krok 1: etykiety i podział danych, zapisany na dysk.

1. Etykieta 3-klasowa ``label``: 0 = wygrana białych, 1 = remis, 2 = wygrana czarnych,
   oraz binarna ``label_bin``: 1 = wygrana białych, 0 = remis albo wygrana czarnych.
2. Zbiór testowy (``test_fraction``) odkładamy NA SAMYM POCZĄTKU, losowo z ziarnem.
   Wszystko, co się dopasowuje (rzadkie debiuty, indeksy, skaler, modele, strojenie),
   widzi tylko część uczącą.
3. Z części uczącej bierzemy losowo ``train_size`` partii (jawna frakcja), bo pełne
   1,9 mln partii przy strojeniu z walidacją krzyżową liczyłoby się godzinami.
4. Kontrola przecieku przez graczy: osobny podział po graczach (hash nicku). Test = partie,
   w których OBAJ gracze są w kubełku 0, uczący = obaj poza nim. Żaden gracz nie występuje
   w obu zbiorach (partie mieszane odpadają).

Uruchomienie: ``.venv/bin/python -m src.a_dataset [--probka]``
Wynik: data/problem_a/{tryb}/{train,test,gracze_train,gracze_test} (Parquet)
oraz wyniki/{tryb}/a/podzial.json (liczności, frakcje, ziarno).
"""

from __future__ import annotations

from pyspark.sql import DataFrame
from pyspark.sql import functions as F

from src.config import load_config, resolve, tryb_parser
from src.results_io import save_json
from src.spark_session import get_spark

# Kolumny znane przed pierwszym ruchem + etykiety + gracze (gracze tylko do kontroli podziału).
COLUMNS = ["game_id", "white", "black", "tempo", "white_elo", "black_elo", "elo_diff", "elo_mean",
           "base_seconds", "increment", "eco", "eco_group", "opening_family", "event_kind",
           "white_title", "black_title", "result"]
LABELS = {"1-0": 0, "1/2-1/2": 1, "0-1": 2}
LABEL_NAMES = ["biale", "remis", "czarne"]


def add_labels(df: DataFrame) -> DataFrame:
    label = F.when(F.col("result") == "1-0", 0.0).when(F.col("result") == "1/2-1/2", 1.0).otherwise(2.0)
    return df.withColumn("label", label).withColumn("label_bin", (F.col("result") == "1-0").cast("double"))


def player_bucket(col: str, buckets: int):
    """Kubełek gracza z hasha nicku: ten sam gracz zawsze w tym samym kubełku."""
    return F.pmod(F.xxhash64(F.col(col)), F.lit(buckets))


def sample_to(df: DataFrame, n_total: int, size: int, seed: int) -> tuple[DataFrame, float]:
    """Losowa frakcja ``size / n_total`` (albo całość, gdy danych jest mniej)."""
    fraction = min(1.0, size / n_total)
    return (df if fraction >= 1.0 else df.sample(fraction=fraction, seed=seed)), fraction


def main() -> None:
    args = tryb_parser(__doc__.splitlines()[0]).parse_args()
    cfg = load_config("probka" if args.probka else "full")
    a, seed = cfg["problem_a"], cfg["seed"]
    out = resolve(cfg, cfg["storage"]["problem_a"])
    spark = get_spark(cfg, f"a-dataset-{cfg['tryb']}")

    games = add_labels(spark.read.parquet("file://" + str(resolve(cfg, cfg["storage"]["parquet"]))).select(*COLUMNS))
    # Sortowanie przed randomSplit: podział zależy tylko od ziarna, a nie od kolejności plików.
    games = games.orderBy("game_id").cache()
    n_all = games.count()

    train_all, test = games.randomSplit([1 - a["test_fraction"], a["test_fraction"]], seed=seed)
    n_train_all = train_all.count()
    train, fraction = sample_to(train_all, n_train_all, a["train_size"], seed)
    test.write.mode("overwrite").parquet(f"file://{out}/test")
    train.write.mode("overwrite").parquet(f"file://{out}/train")
    train = spark.read.parquet(f"file://{out}/train")
    test = spark.read.parquet(f"file://{out}/test")

    # Ilu graczy z testu gra też w zbiorze uczącym (całej części uczącej, przed próbkowaniem).
    def players(df):
        return df.select(F.col("white").alias("p")).union(df.select(F.col("black").alias("p"))).distinct()
    test_players = players(test)
    shared = test_players.join(players(train_all), "p").count()
    test_games_with_known_player = (
        test.join(players(train_all).withColumnRenamed("p", "white"), "white", "left_semi")
        .union(test.join(players(train_all).withColumnRenamed("p", "black"), "black", "left_semi"))
        .select("game_id").distinct().count()
    )

    # Kontrola: podział po graczach.
    k = a["player_split_buckets"]
    wb, bb = player_bucket("white", k), player_bucket("black", k)
    ps_test_all = games.filter((wb == 0) & (bb == 0))
    ps_train_all = games.filter((wb != 0) & (bb != 0))
    n_ps_train_all, n_ps_test = ps_train_all.count(), ps_test_all.count()
    ps_train, ps_fraction = sample_to(ps_train_all, n_ps_train_all, a["train_size"], seed)
    ps_train.write.mode("overwrite").parquet(f"file://{out}/gracze_train")
    ps_test_all.write.mode("overwrite").parquet(f"file://{out}/gracze_test")
    ps_train = spark.read.parquet(f"file://{out}/gracze_train")
    ps_shared = players(ps_train).join(players(ps_test_all), "p").count()

    counts = {r["label"]: r["count"] for r in train.groupBy("label").count().collect()}
    info = {
        "seed": seed,
        "partie_wszystkie": n_all,
        "test_frakcja": a["test_fraction"],
        "test_partie": test.count(),
        "czesc_uczaca_partie": n_train_all,
        "train_frakcja_czesci_uczacej": round(fraction, 6),
        "train_partie": train.count(),
        "train_klasy": {LABEL_NAMES[int(k_)]: v for k_, v in sorted(counts.items())},
        "test_gracze_rozni": test_players.count(),
        "test_gracze_obecni_w_czesci_uczacej": shared,
        "test_partie_ze_znanym_graczem": test_games_with_known_player,
        "podzial_po_graczach": {
            "kubelki": k,
            "czesc_uczaca_partie": n_ps_train_all,
            "train_frakcja": round(ps_fraction, 6),
            "train_partie": ps_train.count(),
            "test_partie": n_ps_test,
            "partie_mieszane_odrzucone": n_all - n_ps_train_all - n_ps_test,
            "gracze_wspolni_train_test": ps_shared,
        },
    }
    save_json(resolve(cfg, cfg["storage"]["results"]) / "a" / "podzial.json", info)
    print(info)
    spark.stop()


if __name__ == "__main__":
    main()
