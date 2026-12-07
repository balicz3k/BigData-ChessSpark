"""Statystyki opisowe i rozkłady czystych partii (z Parquet).

Uruchomienie: ``.venv/bin/python -m src.describe [--probka]``
Wynik: wyniki/{tryb}/eda/*.csv i podsumowanie.json. Wszystkie liczenia robi Spark;
do plików trafiają tylko małe agregaty.
"""

from __future__ import annotations

from pyspark.sql import DataFrame
from pyspark.sql import functions as F

from src.config import load_config, resolve, tryb_parser
from src.results_io import save_csv, save_json
from src.spark_session import get_spark

TEMPO_ORDER = ["ultrabullet", "bullet", "blitz", "rapid", "classical"]
RESULTS = ["1-0", "1/2-1/2", "0-1"]
NUMERIC = ["white_elo", "black_elo", "elo_diff", "elo_mean", "base_seconds", "increment", "n_plies"]


def pct(part: int, whole: int) -> float:
    return round(100 * part / whole, 3) if whole else 0.0


def result_shares(df: DataFrame, by: str) -> list[dict]:
    """Liczba partii i odsetek wygranych białych / remisów / wygranych czarnych w każdej grupie ``by``."""
    rows = (
        df.groupBy(by)
        .agg(
            F.count("*").alias("n"),
            F.sum((F.col("result") == "1-0").cast("int")).alias("biale"),
            F.sum((F.col("result") == "1/2-1/2").cast("int")).alias("remis"),
            F.sum((F.col("result") == "0-1").cast("int")).alias("czarne"),
        )
        .collect()
    )
    total = sum(r["n"] for r in rows)
    out = []
    for r in rows:
        out.append({
            by: r[by], "n": r["n"], "procent_partii": pct(r["n"], total),
            "biale_proc": pct(r["biale"], r["n"]), "remis_proc": pct(r["remis"], r["n"]),
            "czarne_proc": pct(r["czarne"], r["n"]),
        })
    return out


def numeric_summary(df: DataFrame) -> list[dict]:
    """count, średnia, odchylenie, min, kwartyle (przybliżone, błąd względny 0,001), max."""
    aggs = []
    for col in NUMERIC:
        aggs += [F.mean(col).alias(f"{col}__mean"), F.stddev(col).alias(f"{col}__std"),
                 F.min(col).alias(f"{col}__min"), F.max(col).alias(f"{col}__max")]
    stats = df.agg(F.count("*").alias("n"), *aggs).first()
    quantiles = df.approxQuantile(NUMERIC, [0.25, 0.5, 0.75], 0.001)
    rows = []
    for col, (q1, q2, q3) in zip(NUMERIC, quantiles):
        rows.append({
            "kolumna": col, "n": stats["n"],
            "srednia": round(stats[f"{col}__mean"], 3), "odch_std": round(stats[f"{col}__std"], 3),
            "min": stats[f"{col}__min"], "q25": q1, "mediana": q2, "q75": q3, "max": stats[f"{col}__max"],
        })
    return rows


def histogram(df: DataFrame, col: str, width: int, clip: int | None = None) -> list[dict]:
    """Liczności w przedziałach ``[k*width, (k+1)*width)``. ``clip`` ucina skrajne wartości do ±clip."""
    value = F.col(col)
    if clip is not None:
        value = F.greatest(F.lit(-clip), F.least(F.lit(clip), value))
    rows = (
        df.select((F.floor(value / width) * width).cast("int").alias("od"))
        .groupBy("od").count().orderBy("od").collect()
    )
    return [{"od": r["od"], "do": r["od"] + width, "n": r["count"]} for r in rows]


def sort_by(rows: list[dict], key: str, order: list[str]) -> list[dict]:
    return sorted(rows, key=lambda r: order.index(r[key]) if r[key] in order else len(order))


def main() -> None:
    args = tryb_parser(__doc__.splitlines()[0]).parse_args()
    cfg = load_config("probka" if args.probka else "full")
    out = resolve(cfg, cfg["storage"]["results"]) / "eda"
    spark = get_spark(cfg, f"describe-{cfg['tryb']}")

    games = spark.read.parquet("file://" + str(resolve(cfg, cfg["storage"]["parquet"])))
    # Kilkanaście agregacji na tych samych kolumnach: trzymamy w pamięci tylko potrzebne
    # kolumny (bez listy ruchów), więc cache zajmuje niewiele, a Parquet czytamy raz.
    cols = ["tempo", "result", "white", "black", "white_title", "black_title", "eco_group",
            "opening_family", "event_kind", "has_eval", "termination", "utc_date", *NUMERIC]
    df = games.select(*cols).cache()
    n = df.count()

    save_csv(out / "tempo.csv", sort_by(result_shares(df, "tempo"), "tempo", TEMPO_ORDER))
    save_csv(out / "eco_grupy.csv", sorted(result_shares(df, "eco_group"), key=lambda r: r["eco_group"]))
    save_csv(out / "rodzaj_partii.csv", result_shares(df, "event_kind"))
    families = sorted(result_shares(df, "opening_family"), key=lambda r: -r["n"])
    save_csv(out / "debiuty_top20.csv", families[:20])
    save_csv(out / "zakonczenie.csv", sorted(result_shares(df, "termination"), key=lambda r: -r["n"]))
    save_csv(out / "opisowe.csv", numeric_summary(df))

    e = cfg["eda"]
    save_csv(out / "hist_elo_biale.csv", histogram(df, "white_elo", e["elo_bin"]))
    save_csv(out / "hist_elo_czarne.csv", histogram(df, "black_elo", e["elo_bin"]))
    save_csv(out / "hist_elo_diff.csv", histogram(df, "elo_diff", e["elo_diff_bin"], e["elo_diff_clip"]))
    save_csv(out / "hist_polruchy.csv", histogram(df, "n_plies", 10, 300))

    overall = result_shares(df.withColumn("wszystkie", F.lit("wszystkie")), "wszystkie")[0]
    players = df.select(F.col("white").alias("p")).union(df.select(F.col("black").alias("p"))).distinct().count()
    titled = df.filter(F.col("white_title").isNotNull() | F.col("black_title").isNotNull()).count()
    dates = df.agg(F.min("utc_date").alias("od"), F.max("utc_date").alias("do")).first()
    save_json(out / "podsumowanie.json", {
        "partie": n,
        "gracze_rozni": players,
        "daty_utc": [dates["od"], dates["do"]],
        "wyniki_proc": {"biale": overall["biale_proc"], "remis": overall["remis_proc"], "czarne": overall["czarne_proc"]},
        "z_ocena_eval_proc": pct(df.filter("has_eval").count(), n),
        "z_tytulowanym_graczem_proc": pct(titled, n),
        "kody_eco_rozne": games.select("eco").distinct().count(),
        "rodziny_debiutow_rozne": df.select("opening_family").distinct().count(),
        "partycje_parquet_tempo": sorted({r["tempo"] for r in games.select("tempo").distinct().collect()},
                                         key=TEMPO_ORDER.index),
    })
    print(f"Partie: {n}. Wyniki w {out}")
    df.unpersist()
    spark.stop()


if __name__ == "__main__":
    main()
