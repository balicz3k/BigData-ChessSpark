"""Problem A: uczenie modeli. Trzy kroki (argument ``--krok``):

``bez_strojenia``  – parametry domyślne z config.yaml; zbiór uczący dzielimy jeszcze raz na
                    część do uczenia i walidację, porównanie modeli na walidacji (test nietknięty).
``strojenie``      – CrossValidator + ParamGridBuilder dla każdego algorytmu na całym zbiorze
                    uczącym; tabela wszystkich konfiguracji; najlepsze modele zapisane na dysk.
``gracze``         – kontrola przecieku: te same algorytmy z najlepszymi parametrami uczone
                    i oceniane na podziale po graczach (żaden gracz nie jest w obu zbiorach).

Modele:
- 3 klasy (biale / remis / czarne): LogisticRegression (multinomial), RandomForestClassifier,
  LogisticRegression z wagami klas (żeby remisy nie ginęły), LogisticRegression na samej
  różnicy Elo (czy pozostałe cechy coś dodają?).
- binarnie (wygrana białych albo nie): te same LR i RF oraz GBTClassifier. GBT w Sparku jest
  tylko binarny; OneVsRest z trzema GBT potroiłby czas strojenia, a wariant binarny i tak
  potrzebujemy do ROC AUC – dlatego GBT tylko tu.

Kryterium wyboru w CrossValidator: log loss dla 3 klas (ocenia prawdopodobieństwa, a nie tylko
trafienia; accuracy prawie nie reaguje na remisy), ROC AUC dla wariantu binarnego.

Uruchomienie: ``.venv/bin/python -m src.a_train --krok strojenie [--probka]``
"""

from __future__ import annotations

import time

from pyspark.ml import Pipeline
from pyspark.ml.classification import LogisticRegression
from pyspark.ml.evaluation import BinaryClassificationEvaluator, MulticlassClassificationEvaluator
from pyspark.ml.feature import VectorAssembler
from pyspark.ml.tuning import CrossValidator, ParamGridBuilder
from pyspark.sql import functions as F

from src.a_pipeline import build_pipeline, compute_frequent
from src.config import load_config, resolve, tryb_parser
from src.metrics import binary, multiclass
from src.results_io import load_json, save_csv, save_json
from src.spark_session import get_spark

# (nazwa zapisanego modelu, algorytm, etykieta)
TUNED = [("lr", "lr", "label"), ("rf", "rf", "label"), ("gbt_bin", "gbt", "label_bin")]


def elo_only_pipeline(label: str) -> Pipeline:
    """Najprostszy model: regresja logistyczna na samej różnicy Elo."""
    family = "multinomial" if label == "label" else "binomial"
    return Pipeline(stages=[
        VectorAssembler(inputCols=["elo_diff"], outputCol="features"),
        LogisticRegression(featuresCol="features", labelCol=label, family=family),
    ])


def with_class_weights(df):
    """Waga partii = n / (3 · liczność jej klasy): każda klasa waży w sumie tyle samo."""
    n = df.count()
    counts = {r["label"]: r["count"] for r in df.groupBy("label").count().collect()}
    expr = F.lit(0.0)
    for label, count in counts.items():
        expr = F.when(F.col("label") == label, n / (len(counts) * count)).otherwise(expr)
    return df.withColumn("weight", expr), {str(int(k)): round(n / (len(counts) * v), 4) for k, v in counts.items()}


def evaluate(model, df, label: str) -> dict:
    pred = model.transform(df)
    return multiclass(pred, label) if label == "label" else binary(pred, label)


def step_untuned(cfg, train, frequent, results) -> None:
    a, seed = cfg["problem_a"], cfg["seed"]
    fit_part, valid = train.randomSplit([1 - a["validation_fraction"], a["validation_fraction"]], seed=seed)
    fit_part.cache()
    valid.cache()
    rows = []
    jobs = [(algo, "label") for algo in ("lr", "rf")] + [(algo, "label_bin") for algo in ("lr", "rf", "gbt")]
    for algo, label in jobs:
        pipe, _ = build_pipeline(algo, label, frequent, a["defaults"][algo], seed)
        start = time.time()
        model = pipe.fit(fit_part)
        rows.append({"model": algo, "wariant": "3_klasy" if label == "label" else "binarnie",
                     "parametry": a["defaults"][algo], "czas_uczenia_s": round(time.time() - start, 1),
                     **evaluate(model, valid, label)})
        print(rows[-1]["model"], rows[-1]["wariant"], rows[-1].get("accuracy"), rows[-1].get("roc_auc"))
    for label in ("label", "label_bin"):
        start = time.time()
        model = elo_only_pipeline(label).fit(fit_part)
        rows.append({"model": "lr_tylko_elo", "wariant": "3_klasy" if label == "label" else "binarnie",
                     "parametry": {}, "czas_uczenia_s": round(time.time() - start, 1), **evaluate(model, valid, label)})
    save_json(results / "bez_strojenia.json", {"walidacja_partie": valid.count(), "uczenie_partie": fit_part.count(),
                                               "modele": rows})


def step_tuning(cfg, train, frequent, results, models) -> None:
    a, seed = cfg["problem_a"], cfg["seed"]
    summary, all_rows = {}, []
    for name, algo, label in TUNED:
        pipe, clf = build_pipeline(algo, label, frequent, a["defaults"][algo], seed)
        grid = ParamGridBuilder()
        for param, values in a["grids"][algo].items():
            grid = grid.addGrid(clf.getParam(param), values)
        grid = grid.build()
        if label == "label":
            ev = MulticlassClassificationEvaluator(labelCol=label, metricName="logLoss")
        else:
            ev = BinaryClassificationEvaluator(labelCol=label, rawPredictionCol="probability", metricName="areaUnderROC")
        cv = CrossValidator(estimator=pipe, estimatorParamMaps=grid, evaluator=ev, numFolds=a["cv_folds"],
                            parallelism=a["cv_parallelism"], seed=seed)
        start = time.time()
        cv_model = cv.fit(train)
        elapsed = round(time.time() - start, 1)
        metric = ev.getMetricName()
        for params, mean, std in zip(grid, cv_model.avgMetrics, cv_model.stdMetrics):
            all_rows.append({"model": name, "metryka_cv": metric,
                             "parametry": ", ".join(f"{p.name}={v}" for p, v in params.items()),
                             "srednia": round(float(mean), 6), "odch_std": round(float(std), 6)})
        best_i = (min if metric == "logLoss" else max)(range(len(grid)), key=lambda i: cv_model.avgMetrics[i])
        best = {p.name: v for p, v in grid[best_i].items()}
        cv_model.bestModel.write().overwrite().save(str(models / name))
        summary[name] = {"metryka_cv": metric, "najlepsze": best, "srednia": round(float(cv_model.avgMetrics[best_i]), 6),
                         "konfiguracje": len(grid), "foldy": a["cv_folds"], "czas_s": elapsed}
        print(name, summary[name])

    # Pozostałe modele z najlepszymi parametrami (bez osobnej siatki – to warianty tej samej metody).
    best_lr = {**a["defaults"]["lr"], **summary["lr"]["najlepsze"]}
    best_rf = {**a["defaults"]["rf"], **summary["rf"]["najlepsze"]}
    extra = {}
    for name, (algo, label, params) in {"lr_bin": ("lr", "label_bin", best_lr), "rf_bin": ("rf", "label_bin", best_rf)}.items():
        start = time.time()
        build_pipeline(algo, label, frequent, params, seed)[0].fit(train).write().overwrite().save(str(models / name))
        extra[name] = {"parametry": params, "czas_s": round(time.time() - start, 1)}
    weighted, weights = with_class_weights(train)
    start = time.time()
    build_pipeline("lr", "label", frequent, best_lr, seed, weight_col="weight")[0].fit(weighted) \
        .write().overwrite().save(str(models / "lr_wagi"))
    extra["lr_wagi"] = {"parametry": best_lr, "wagi_klas": weights, "czas_s": round(time.time() - start, 1)}
    for name, label in (("lr_tylko_elo", "label"), ("lr_tylko_elo_bin", "label_bin")):
        start = time.time()
        elo_only_pipeline(label).fit(train).write().overwrite().save(str(models / name))
        extra[name] = {"parametry": {}, "czas_s": round(time.time() - start, 1)}

    save_csv(results / "strojenie_wszystkie.csv", all_rows)
    save_json(results / "strojenie.json", {"uczenie_partie": train.count(), "strojone": summary, "pozostale": extra})


def step_players(cfg, spark, data, results) -> None:
    """Te same algorytmy i parametry na podziale po graczach."""
    a, seed = cfg["problem_a"], cfg["seed"]
    ps_train = spark.read.parquet(f"file://{data}/gracze_train").cache()
    ps_test = spark.read.parquet(f"file://{data}/gracze_test").cache()
    tuned = load_json(results / "strojenie.json")["strojone"]
    frequent = compute_frequent(ps_train, a["rare_min_share"])
    out = {}
    for name, algo, label in TUNED:
        params = {**a["defaults"][algo], **tuned[name]["najlepsze"]}
        model = build_pipeline(algo, label, frequent, params, seed)[0].fit(ps_train)
        out[name] = evaluate(model, ps_test, label)
        print(name, out[name])
    save_json(results / "podzial_po_graczach.json", {"train_partie": ps_train.count(), "test_partie": ps_test.count(),
                                                     "modele": out})


def main() -> None:
    parser = tryb_parser(__doc__.splitlines()[0])
    parser.add_argument("--krok", choices=["bez_strojenia", "strojenie", "gracze"], required=True)
    args = parser.parse_args()
    cfg = load_config("probka" if args.probka else "full")
    data = resolve(cfg, cfg["storage"]["problem_a"])
    results = resolve(cfg, cfg["storage"]["results"]) / "a"
    models = resolve(cfg, cfg["storage"]["models"])
    spark = get_spark(cfg, f"a-train-{args.krok}-{cfg['tryb']}")

    if args.krok == "gracze":
        step_players(cfg, spark, data, results)
        spark.stop()
        return

    # Zbiór uczący czytamy wiele razy (kilkanaście dopasowań, foldy CV): w pamięci,
    # 400 tys. partii po kilkanaście kolumn to kilkadziesiąt MB.
    train = spark.read.parquet(f"file://{data}/train").cache()
    frequent = compute_frequent(train, cfg["problem_a"]["rare_min_share"])
    save_json(results / "czeste_kategorie.json", {k: {"liczba": len(v), "wartosci": v} for k, v in frequent.items()})
    if args.krok == "bez_strojenia":
        step_untuned(cfg, train, frequent, results)
    else:
        step_tuning(cfg, train, frequent, results, models)
    spark.stop()


if __name__ == "__main__":
    main()
