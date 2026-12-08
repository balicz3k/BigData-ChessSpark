"""Problem A: przygotowanie cech i modele jako jeden ``Pipeline`` (dopasowywany tylko na train).

Cechy (wszystkie znane przed pierwszym ruchem):

| Cecha | Przekształcenie | Dlaczego |
|---|---|---|
| ``elo_diff``, ``elo_mean`` | liczby | dwa rankingi zapisane jako różnica i poziom; ``white_elo`` i ``black_elo`` pomijamy, bo korelują z ``elo_mean`` na 0,99 (EDA) i nic nie dodają |
| ``elo_expected`` | ``1/(1+10^(−Δ/400))`` | nieliniowa wersja różnicy (wzór Elo); regresja logistyczna sama by jej nie zbudowała |
| ``base_seconds``, ``increment`` | liczby | dokładne tempo, a nie tylko klasa |
| ``white_titled``, ``black_titled`` | 0/1 | tytuł (GM, FM, …) bez rozbijania na rzadkie rodzaje |
| ``tempo``, ``eco_group``, ``event_kind`` | ``StringIndexer`` + ``OneHotEncoder`` | kategorie bez porządku: kod liczbowy udawałby, że „blitz” leży między „bullet” i „rapid” w sensie odległości |
| ``eco``, ``opening_family`` | rzadkie → „inne”, potem jak wyżej | ponad 400 kodów ECO; rzadkie poziomy dawałyby setki pustych kolumn i przeuczenie |

Próg „rzadkości” liczymy na zbiorze uczącym i wpisujemy do ``SQLTransformer`` – jest więc
częścią zapisanego modelu i nie podgląda testu. ``handleInvalid="keep"``: kategoria
niewidziana w train (np. nowy kod ECO w teście) dostaje osobny indeks zamiast błędu.

``StandardScaler`` (bez centrowania) tylko przed regresją logistyczną: regularyzacja L1/L2
karze wagi, więc cechy muszą mieć porównywalną skalę (Elo w setkach, inkrement w jednostkach).
Centrowanie zamieniłoby rzadki wektor (one-hot) na gęsty, a wyraz wolny i tak przejmuje średnią.
Drzewa (RF, GBT) dzielą po progach, więc skala nic dla nich nie zmienia.
"""

from __future__ import annotations

from pyspark.ml import Pipeline
from pyspark.ml.classification import GBTClassifier, LogisticRegression, RandomForestClassifier
from pyspark.ml.feature import OneHotEncoder, SQLTransformer, StandardScaler, StringIndexer, VectorAssembler
from pyspark.sql import DataFrame
from pyspark.sql import functions as F

CATEGORICAL = ["tempo", "eco_group", "event_kind", "eco_r", "opening_r"]
NUMERIC = ["elo_diff", "elo_mean", "elo_expected", "base_seconds", "increment", "white_titled", "black_titled"]
RARE = {"eco": "eco_r", "opening_family": "opening_r"}


def frequent_values(train: DataFrame, col: str, min_share: float) -> list[str]:
    """Wartości kolumny, które w zbiorze uczącym mają co najmniej ``min_share`` partii."""
    n = train.count()
    rows = train.groupBy(col).count().filter(F.col("count") >= min_share * n).collect()
    return sorted(r[col] for r in rows)


def sql_quote(value: str) -> str:
    return "'" + value.replace("\\", "\\\\").replace("'", "\\'") + "'"


def prepare_stage(frequent: dict[str, list[str]]) -> SQLTransformer:
    """Kolumny pochodne: rzadkie wartości -> 'inne', flagi tytułów, oczekiwany wynik Elo."""
    rare_cols = [
        f"CASE WHEN {col} IN ({', '.join(sql_quote(v) for v in frequent[col])}) THEN {col} ELSE 'inne' END AS {out}"
        for col, out in RARE.items()
    ]
    titled = [f"CASE WHEN {side}_title IS NOT NULL THEN 1.0 ELSE 0.0 END AS {side}_titled" for side in ("white", "black")]
    expected = "1.0 / (1.0 + POWER(10.0, -elo_diff / 400.0)) AS elo_expected"
    return SQLTransformer(statement=f"SELECT *, {', '.join(rare_cols + titled + [expected])} FROM __THIS__")


def feature_stages(frequent: dict[str, list[str]], scale: bool) -> list:
    stages = [
        prepare_stage(frequent),
        StringIndexer(inputCols=CATEGORICAL, outputCols=[f"{c}_idx" for c in CATEGORICAL], handleInvalid="keep"),
        OneHotEncoder(inputCols=[f"{c}_idx" for c in CATEGORICAL], outputCols=[f"{c}_ohe" for c in CATEGORICAL],
                      handleInvalid="keep"),
        VectorAssembler(inputCols=NUMERIC + [f"{c}_ohe" for c in CATEGORICAL],
                        outputCol="features_raw" if scale else "features"),
    ]
    if scale:
        stages.append(StandardScaler(inputCol="features_raw", outputCol="features", withMean=False, withStd=True))
    return stages


def make_classifier(name: str, label: str, params: dict, seed: int, weight_col: str | None = None):
    """``lr``, ``rf`` albo ``gbt`` z parametrami z config.yaml."""
    common = {"featuresCol": "features", "labelCol": label}
    if name == "lr":
        clf = LogisticRegression(**common, family="multinomial" if label == "label" else "binomial", **params)
        if weight_col:
            clf.setWeightCol(weight_col)
        return clf
    if name == "rf":
        return RandomForestClassifier(**common, seed=seed, **params)
    if name == "gbt":
        return GBTClassifier(**common, seed=seed, **params)
    raise ValueError(name)


def build_pipeline(name: str, label: str, frequent: dict, params: dict, seed: int, weight_col: str | None = None):
    """Pełny Pipeline: cechy (+ skaler dla LR) i klasyfikator. Zwraca też sam klasyfikator (do siatki)."""
    clf = make_classifier(name, label, params, seed, weight_col)
    return Pipeline(stages=feature_stages(frequent, scale=(name == "lr")) + [clf]), clf


def compute_frequent(train: DataFrame, min_share: float) -> dict[str, list[str]]:
    return {col: frequent_values(train, col, min_share) for col in RARE}


def feature_names(df: DataFrame) -> list[str]:
    """Nazwy pozycji wektora cech z metadanych VectorAssemblera (np. ``tempo_ohe_blitz``).

    Skaler gubi nazwy, więc w modelu LR czytamy je z wektora przed skalowaniem.
    """
    col = "features_raw" if "features_raw" in df.columns else "features"
    attrs = df.schema[col].metadata["ml_attr"]["attrs"]
    names = {}
    for group in attrs.values():
        for a in group:
            names[a["idx"]] = a["name"]
    return [names[i] for i in range(len(names))]
