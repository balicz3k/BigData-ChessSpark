"""Problem A: punkty odniesienia na zbiorze testowym.

1. Klasa większościowa: zawsze ta klasa, która w train jest najczęstsza; prawdopodobieństwa
   = udziały klas w train (żeby dało się policzyć log loss i ROC AUC).
2. Wzór Elo: E = 1/(1+10^(−Δ/400)), Δ = Elo białych − Elo czarnych.
   - wariant binarny: P(wygrana białych) = E,
   - wariant 3-klasowy: remis z prawdopodobieństwem d (udział remisów w train), reszta
     dzielona w proporcji E : (1 − E). Przewidywana klasa = najbardziej prawdopodobna.
   Wzór nie ma żadnych parametrów uczonych na danych poza d.

Pytanie do modeli: czy uczenie maszynowe robi coś więcej niż sama różnica rankingów?

Uruchomienie: ``.venv/bin/python -m src.a_baselines [--probka]``
Wynik: wyniki/{tryb}/a/baseline.json
"""

from __future__ import annotations

from pyspark.ml.functions import array_to_vector
from pyspark.sql import functions as F

from src.config import load_config, resolve, tryb_parser
from src.metrics import binary, by_tempo, confusion, multiclass
from src.results_io import save_json
from src.spark_session import get_spark


def majority(test, priors: list[float], priors_bin: list[float]):
    best = max(range(3), key=lambda i: priors[i])
    best_bin = max(range(2), key=lambda i: priors_bin[i])
    multi = test.withColumn("prediction", F.lit(float(best))).withColumn(
        "probability", array_to_vector(F.array(*[F.lit(p) for p in priors])))
    binr = test.withColumn("prediction", F.lit(float(best_bin))).withColumn(
        "probability", array_to_vector(F.array(*[F.lit(p) for p in priors_bin])))
    return multi, binr


def elo_formula(test, draw_rate: float):
    e = 1.0 / (1.0 + F.pow(F.lit(10.0), -F.col("elo_diff") / 400.0))
    d = F.lit(draw_rate)
    probs = [(1 - d) * e, d, (1 - d) * (1 - e)]
    multi = (
        test.withColumn("probability", array_to_vector(F.array(*probs)))
        .withColumn("prediction", F.when((probs[1] > probs[0]) & (probs[1] > probs[2]), 1.0)
                    .when(probs[0] >= probs[2], 0.0).otherwise(2.0))
    )
    binr = (
        test.withColumn("probability", array_to_vector(F.array(1 - e, e)))
        .withColumn("prediction", (e > 0.5).cast("double"))
    )
    return multi, binr


def main() -> None:
    args = tryb_parser(__doc__.splitlines()[0]).parse_args()
    cfg = load_config("probka" if args.probka else "full")
    data = resolve(cfg, cfg["storage"]["problem_a"])
    spark = get_spark(cfg, f"a-baselines-{cfg['tryb']}")
    train = spark.read.parquet(f"file://{data}/train")
    # Test liczymy kilka razy (dwa baseline'y, dwa warianty, pięć temp): trzymamy go w pamięci.
    test = spark.read.parquet(f"file://{data}/test").cache()

    n = train.count()
    counts = {int(r["label"]): r["count"] for r in train.groupBy("label").count().collect()}
    priors = [counts.get(i, 0) / n for i in range(3)]
    priors_bin = [1 - priors[0], priors[0]]  # label_bin = 1 to wygrana białych

    results = {"udzialy_klas_train": priors}
    for name, (multi, binr) in {
        "wiekszosciowa": majority(test, priors, priors_bin),
        "wzor_elo": elo_formula(test, draw_rate=priors[1]),
    }.items():
        results[name] = {
            "3_klasy": by_tempo(multi, multiclass, "label"),
            "binarnie": by_tempo(binr, binary, "label_bin"),
            "macierz_pomylek": confusion(multi),
        }
        print(name, results[name]["3_klasy"]["wszystkie"]["accuracy"], results[name]["binarnie"]["wszystkie"]["roc_auc"])
    save_json(resolve(cfg, cfg["storage"]["results"]) / "a" / "baseline.json", results)
    spark.stop()


if __name__ == "__main__":
    main()
