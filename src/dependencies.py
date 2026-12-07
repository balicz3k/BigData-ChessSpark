"""Korelacje i testy zależności (z Parquet), wszystko w Sparku.

1. ``pyspark.ml.stat.Correlation``: macierze Pearsona i Spearmana dla atrybutów liczbowych.
2. ``pyspark.ml.stat.ChiSquareTest``: wynik partii × tempo, grupa ECO, rodzaj partii,
   przedział różnicy Elo; do każdego testu V Craméra (siła zależności, 0–1).
3. Wynik białych w funkcji różnicy Elo razem ze wzorem Elo E = 1/(1+10^(−Δ/400)),
   osobno dla każdego tempa, oraz odsetek remisów w funkcji średniego Elo.

Uruchomienie: ``.venv/bin/python -m src.dependencies [--probka]``
Wynik: wyniki/{tryb}/eda/korelacje_*.csv, chi2.csv, wynik_vs_roznica_elo.csv, remisy_vs_elo.csv.

Uwaga: to opis całego zbioru. Statystyki potrzebne modelom (np. rzadkie debiuty) problem A
liczy później tylko na zbiorze uczącym.
"""

from __future__ import annotations

import math

from pyspark.ml.feature import StringIndexer, VectorAssembler
from pyspark.ml.stat import ChiSquareTest, Correlation
from pyspark.sql import DataFrame
from pyspark.sql import functions as F

from src.config import load_config, resolve, tryb_parser
from src.results_io import save_csv
from src.spark_session import get_spark

# n_plies jest znane dopiero po partii: tu tylko opisowo, nie jako cecha modelu.
CORR_COLUMNS = ["white_elo", "black_elo", "elo_diff", "elo_mean", "base_seconds", "increment",
                "n_plies", "white_score"]
CHI2_FEATURES = ["tempo", "eco_group", "event_kind", "elo_diff_bin"]


def expected_score(diff: float) -> float:
    """Oczekiwany wynik białych ze wzoru Elo przy różnicy rankingów ``diff``."""
    return 1 / (1 + 10 ** (-diff / 400))


def correlations(df: DataFrame) -> dict[str, list[dict]]:
    vec = VectorAssembler(inputCols=CORR_COLUMNS, outputCol="v").transform(df.select(*CORR_COLUMNS))
    out = {}
    for method in ("pearson", "spearman"):
        matrix = Correlation.corr(vec, "v", method).head()[0].toArray()
        out[method] = [
            {"kolumna": name, **{other: round(float(matrix[i][j]), 4) for j, other in enumerate(CORR_COLUMNS)}}
            for i, name in enumerate(CORR_COLUMNS)
        ]
    return out


def chi_square(df: DataFrame) -> list[dict]:
    """Test niezależności każdej cechy kategorycznej od wyniku partii + V Craméra."""
    indexed = df.select(*CHI2_FEATURES, "result")
    for col in CHI2_FEATURES + ["result"]:
        model = StringIndexer(inputCol=col, outputCol=f"{col}_idx").fit(indexed)
        indexed = model.transform(indexed)
    n_results = len(model.labels)  # ostatni indekser to wynik partii (zwykle 3 klasy)
    vec = VectorAssembler(inputCols=[f"{c}_idx" for c in CHI2_FEATURES], outputCol="cechy").transform(indexed)
    test = ChiSquareTest.test(vec, "cechy", "result_idx").head()
    n = df.count()
    rows = []
    for i, name in enumerate(CHI2_FEATURES):
        stat, dof = float(test.statistics[i]), int(test.degreesOfFreedom[i])
        levels = dof // (n_results - 1) + 1  # dof = (poziomy − 1) · (liczba wyników − 1)
        k = min(levels, n_results) - 1
        rows.append({
            "cecha": name, "poziomy": levels, "chi2": round(stat, 2), "stopnie_swobody": dof,
            "p_value": float(test.pValues[i]),
            "v_cramera": round(math.sqrt(stat / (n * k)), 4) if k > 0 else 0.0,
        })
    return rows


def score_vs_elo_diff(df: DataFrame, width: int, clip: int) -> list[dict]:
    """Średni wynik białych i odsetki wyników w przedziałach różnicy Elo, osobno per tempo i razem."""
    binned = df.withColumn(
        "od", (F.floor(F.greatest(F.lit(-clip), F.least(F.lit(clip), F.col("elo_diff"))) / width) * width).cast("int")
    )
    both = binned.unionByName(binned.withColumn("tempo", F.lit("wszystkie")))
    rows = (
        both.groupBy("tempo", "od")
        .agg(F.count("*").alias("n"), F.avg("white_score").alias("wynik_bialych"),
             F.avg((F.col("result") == "1-0").cast("int")).alias("biale"),
             F.avg((F.col("result") == "1/2-1/2").cast("int")).alias("remis"),
             F.avg(F.col("elo_diff")).alias("srednia_roznica"))
        .orderBy("tempo", "od").collect()
    )
    return [{
        "tempo": r["tempo"], "od": r["od"], "do": r["od"] + width, "n": r["n"],
        "srednia_roznica": round(r["srednia_roznica"], 1),
        "wynik_bialych": round(r["wynik_bialych"], 4),
        "wzor_elo": round(expected_score(r["srednia_roznica"]), 4),
        "biale_proc": round(100 * r["biale"], 3), "remis_proc": round(100 * r["remis"], 3),
    } for r in rows]


def draws_vs_elo(df: DataFrame, width: int) -> list[dict]:
    rows = (
        df.withColumn("od", (F.floor(F.col("elo_mean") / width) * width).cast("int"))
        .groupBy("tempo", "od")
        .agg(F.count("*").alias("n"), F.avg((F.col("result") == "1/2-1/2").cast("int")).alias("remis"))
        .orderBy("tempo", "od").collect()
    )
    return [{"tempo": r["tempo"], "od": r["od"], "do": r["od"] + width, "n": r["n"],
             "remis_proc": round(100 * r["remis"], 3)} for r in rows]


def main() -> None:
    args = tryb_parser(__doc__.splitlines()[0]).parse_args()
    cfg = load_config("probka" if args.probka else "full")
    out = resolve(cfg, cfg["storage"]["results"]) / "eda"
    e = cfg["eda"]
    spark = get_spark(cfg, f"dependencies-{cfg['tryb']}")

    games = spark.read.parquet("file://" + str(resolve(cfg, cfg["storage"]["parquet"])))
    clip, width = e["elo_diff_clip"], e["chi2_elo_diff_bin"]
    # Przedział różnicy Elo jako kategoria do testu chi-kwadrat (skrajne przedziały ucięte do ±clip).
    df = games.select(*CORR_COLUMNS, "tempo", "eco_group", "event_kind", "result").withColumn(
        "elo_diff_bin",
        (F.floor(F.greatest(F.lit(-clip), F.least(F.lit(clip), F.col("elo_diff"))) / width) * width)
        .cast("int").cast("string"),
    )
    # Kilka przebiegów po tych samych kolumnach (korelacje, indeksowanie, testy, grupowania).
    df.cache()

    corr = correlations(df)
    save_csv(out / "korelacje_pearson.csv", corr["pearson"])
    save_csv(out / "korelacje_spearman.csv", corr["spearman"])
    save_csv(out / "chi2.csv", chi_square(df))
    save_csv(out / "wynik_vs_roznica_elo.csv", score_vs_elo_diff(df, e["elo_diff_bin"], clip))
    save_csv(out / "remisy_vs_elo.csv", draws_vs_elo(df, e["draw_elo_bin"]))
    print(f"Wyniki w {out}")
    df.unpersist()
    spark.stop()


if __name__ == "__main__":
    main()
