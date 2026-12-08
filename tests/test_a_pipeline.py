"""Problem A: etykiety, cechy w Pipeline (dopasowanie tylko na train), baseline wzoru Elo."""

from __future__ import annotations

import pytest

from src.a_baselines import elo_formula
from src.a_dataset import add_labels, player_bucket
from src.a_pipeline import build_pipeline, compute_frequent, feature_names
from src.metrics import binary, multiclass

COLS = ("game_id string, white string, black string, tempo string, white_elo int, black_elo int, elo_diff int, "
        "elo_mean double, base_seconds int, increment int, eco string, eco_group string, opening_family string, "
        "event_kind string, white_title string, black_title string, result string")


def game(i, eco, family, result, diff=0, title=None):
    return (f"g{i}", f"w{i}", f"b{i}", "blitz", 1500 + diff, 1500, diff, 1500 + diff / 2.0, 180, 0, eco, eco[0],
            family, "zwykla", title, None, result)


@pytest.fixture(scope="module")
def train(spark):
    rows = [game(i, "B20", "Sicilian Defense", "1-0" if i % 2 else "0-1", diff=(100 if i % 2 else -100))
            for i in range(40)]
    rows += [game(100, "A00", "Van't Kruijs Opening", "1/2-1/2", title="GM")]  # rzadki kod, apostrof w nazwie
    return add_labels(spark.createDataFrame(rows, COLS))


def test_etykiety(train):
    labels = {r.result: (r.label, r.label_bin) for r in train.select("result", "label", "label_bin").collect()}
    assert labels == {"1-0": (0.0, 1.0), "1/2-1/2": (1.0, 0.0), "0-1": (2.0, 0.0)}


def test_rzadkie_kategorie_z_train_i_cechy(spark, train):
    frequent = compute_frequent(train, min_share=0.05)
    assert frequent["eco"] == ["B20"]  # A00 ma 1 partię na 41 (< 5%)
    model = build_pipeline("lr", "label", frequent, {"maxIter": 10}, seed=1)[0].fit(train)
    out = model.transform(train)
    row = out.filter("game_id = 'g100'").first()
    assert row.eco_r == "inne" and row.opening_r == "inne"
    assert row.white_titled == 1.0 and row.black_titled == 0.0
    names = feature_names(out)
    assert names[:3] == ["elo_diff", "elo_mean", "elo_expected"]
    # Kategoria niewidziana w train (handleInvalid="keep") nie wywołuje błędu.
    unseen = spark.createDataFrame([game(200, "E99", "Nowy Debiut", "1-0")], COLS)
    assert model.transform(add_labels(unseen)).count() == 1


def test_wzor_elo_jako_baseline(train):
    multi, binr = elo_formula(train, draw_rate=0.05)
    row = binr.filter("game_id = 'g1'").first()  # różnica +100
    assert row.probability[1] == pytest.approx(1 / (1 + 10 ** (-100 / 400)))
    assert row.prediction == 1.0
    assert multi.filter("game_id = 'g0'").first().prediction == 2.0  # różnica -100 -> czarne
    assert multiclass(multi)["accuracy"] == pytest.approx(40 / 41)
    assert binary(binr)["roc_auc"] > 0.9


def test_kubelek_gracza_jest_staly(spark):
    df = spark.createDataFrame([("ala",), ("ala",), ("bartek",)], ["white"])
    buckets = [r.b for r in df.select(player_bucket("white", 5).alias("b")).collect()]
    assert buckets[0] == buckets[1] and all(0 <= b < 5 for b in buckets)
