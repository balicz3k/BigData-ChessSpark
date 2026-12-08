"""Metryki problemu A liczone ewaluatorami Sparka na DataFrame z predykcjami.

Wejście: kolumny ``label`` (albo ``label_bin``), ``prediction`` i ``probability`` (wektor).
Te same funkcje liczą metryki modeli i baseline'ów, więc liczby są porównywalne.
"""

from __future__ import annotations

from pyspark.ml.evaluation import BinaryClassificationEvaluator, MulticlassClassificationEvaluator
from pyspark.sql import DataFrame

LABEL_NAMES = ["biale", "remis", "czarne"]


def multiclass(pred: DataFrame, label: str = "label") -> dict:
    """accuracy, F1 ważone i makro, log loss, precyzja/czułość/F1 dla każdej klasy."""
    ev = MulticlassClassificationEvaluator(labelCol=label, predictionCol="prediction", probabilityCol="probability")
    out = {
        "n": pred.count(),
        "accuracy": ev.evaluate(pred, {ev.metricName: "accuracy"}),
        "f1_wazone": ev.evaluate(pred, {ev.metricName: "f1"}),
        "log_loss": ev.evaluate(pred, {ev.metricName: "logLoss"}),
    }
    f1s = []
    present = {int(r[label]) for r in pred.select(label).distinct().collect()}
    for i, name in enumerate(LABEL_NAMES):
        if i not in present:  # np. brak remisów w małej grupie: miara dla tej klasy nie istnieje
            out[f"precyzja_{name}"] = out[f"czulosc_{name}"] = out[f"f1_{name}"] = None
            continue
        p = {ev.metricLabel: float(i)}
        out[f"precyzja_{name}"] = ev.evaluate(pred, {**p, ev.metricName: "precisionByLabel"})
        out[f"czulosc_{name}"] = ev.evaluate(pred, {**p, ev.metricName: "recallByLabel"})
        out[f"f1_{name}"] = ev.evaluate(pred, {**p, ev.metricName: "fMeasureByLabel"})
        f1s.append(out[f"f1_{name}"])
    out["f1_makro"] = sum(f1s) / len(f1s)  # średnia po klasach obecnych w danych
    return {k: (round(v, 6) if isinstance(v, float) else v) for k, v in out.items()}


def binary(pred: DataFrame, label: str = "label_bin") -> dict:
    """ROC AUC, PR AUC (z prawdopodobieństwa klasy 1), accuracy i log loss."""
    roc = BinaryClassificationEvaluator(labelCol=label, rawPredictionCol="probability", metricName="areaUnderROC")
    ev = MulticlassClassificationEvaluator(labelCol=label, predictionCol="prediction", probabilityCol="probability")
    out = {
        "n": pred.count(),
        "roc_auc": roc.evaluate(pred),
        "pr_auc": roc.evaluate(pred, {roc.metricName: "areaUnderPR"}),
        "accuracy": ev.evaluate(pred, {ev.metricName: "accuracy"}),
        "log_loss": ev.evaluate(pred, {ev.metricName: "logLoss"}),
    }
    return {k: (round(v, 6) if isinstance(v, float) else v) for k, v in out.items()}


def confusion(pred: DataFrame, label: str = "label") -> list[dict]:
    """Macierz pomyłek jako lista (prawdziwa klasa, przewidziana klasa, liczba)."""
    rows = pred.groupBy(label, "prediction").count().collect()
    return sorted(({"prawda": int(r[label]), "predykcja": int(r["prediction"]), "n": r["count"]} for r in rows),
                  key=lambda r: (r["prawda"], r["predykcja"]))


TEMPO_ORDER = ["ultrabullet", "bullet", "blitz", "rapid", "classical"]


def by_tempo(pred: DataFrame, fn, label: str) -> dict:
    """Metryki dla całego zbioru i osobno dla każdego tempa (``fn`` = ``multiclass`` albo ``binary``)."""
    out = {"wszystkie": fn(pred, label)}
    present = {r["tempo"] for r in pred.select("tempo").distinct().collect()}
    for tempo in TEMPO_ORDER:
        if tempo in present:
            out[tempo] = fn(pred.filter(pred.tempo == tempo), label)
    return out
