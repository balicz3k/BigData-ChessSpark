"""Problem A: ocena zapisanych modeli na odłożonym zbiorze testowym.

Dla każdego modelu: metryki na całym teście i osobno dla każdego tempa, macierz pomyłek
(3 klasy), ważność cech (drzewa) i współczynniki (regresja logistyczna). Na końcu jedna
tabela porównawcza razem z baseline'ami oraz porównanie z kontrolnym podziałem po graczach.

Uruchomienie: ``.venv/bin/python -m src.a_evaluate [--probka]`` (po ``a_train --krok strojenie``)
Wynik: wyniki/{tryb}/a/test.json, porownanie_test.csv, tempo_*.csv, waznosc_cech.csv, wspolczynniki_lr.csv
"""

from __future__ import annotations

from collections import defaultdict

from pyspark.ml import PipelineModel

from src.a_pipeline import feature_names
from src.config import load_config, resolve, tryb_parser
from src.metrics import TEMPO_ORDER, binary, by_tempo, confusion, multiclass
from src.results_io import load_json, save_csv, save_json
from src.spark_session import get_spark

# nazwa modelu -> (etykieta, opis do tabel)
MODELS = {
    "lr": ("label", "regresja logistyczna"),
    "lr_wagi": ("label", "regresja logistyczna z wagami klas"),
    "rf": ("label", "las losowy"),
    "lr_tylko_elo": ("label", "regresja logistyczna, tylko różnica Elo"),
    "lr_bin": ("label_bin", "regresja logistyczna"),
    "rf_bin": ("label_bin", "las losowy"),
    "gbt_bin": ("label_bin", "gradient boosting (GBT)"),
    "lr_tylko_elo_bin": ("label_bin", "regresja logistyczna, tylko różnica Elo"),
}
BASELINES = {"wiekszosciowa": "klasa większościowa", "wzor_elo": "wzór Elo"}


def group_of(name: str) -> str:
    """``tempo_ohe_blitz`` -> ``tempo``, ``eco_r_ohe_B20`` -> ``eco_r``; cechy liczbowe bez zmian."""
    return name.split("_ohe_")[0]


def importances(model: PipelineModel, pred) -> tuple[list[dict], list[dict]]:
    names = feature_names(pred)
    values = model.stages[-1].featureImportances.toArray()
    single = sorted(({"cecha": n, "waznosc": round(float(v), 5)} for n, v in zip(names, values)),
                    key=lambda r: -r["waznosc"])
    grouped = defaultdict(float)
    for n, v in zip(names, values):
        grouped[group_of(n)] += float(v)
    return single, sorted(({"grupa": g, "waznosc": round(v, 5)} for g, v in grouped.items()), key=lambda r: -r["waznosc"])


def lr_coefficients(model: PipelineModel, pred) -> list[dict]:
    """Współczynniki binarnej regresji logistycznej (po standaryzacji, więc porównywalne)."""
    names = feature_names(pred)
    coefs = model.stages[-1].coefficients.toArray()
    return sorted(({"cecha": n, "wspolczynnik": round(float(c), 5)} for n, c in zip(names, coefs)),
                  key=lambda r: -abs(r["wspolczynnik"]))


def table_row(model: str, wariant: str, opis: str, m: dict) -> dict:
    keys = ["accuracy", "f1_makro", "f1_wazone", "log_loss", "czulosc_remis", "roc_auc", "pr_auc"]
    return {"model": model, "opis": opis, "wariant": wariant, **{k: m.get(k) for k in keys}}


def main() -> None:
    args = tryb_parser(__doc__.splitlines()[0]).parse_args()
    cfg = load_config("probka" if args.probka else "full")
    data = resolve(cfg, cfg["storage"]["problem_a"])
    results = resolve(cfg, cfg["storage"]["results"]) / "a"
    models_dir = resolve(cfg, cfg["storage"]["models"])
    spark = get_spark(cfg, f"a-evaluate-{cfg['tryb']}")
    test = spark.read.parquet(f"file://{data}/test").cache()

    out, rows, tempo_rows = {}, [], []
    importance_rows, coef_rows = [], []
    for name, (label, opis) in MODELS.items():
        model = PipelineModel.load(str(models_dir / name))
        # Predykcje liczymy raz i trzymamy w pamięci: z nich idzie kilkanaście metryk.
        pred = model.transform(test).cache()
        fn = multiclass if label == "label" else binary
        metrics = by_tempo(pred, fn, label)
        out[name] = {"opis": opis, "metryki": metrics}
        if label == "label":
            out[name]["macierz_pomylek"] = confusion(pred)
        if name in ("rf", "gbt_bin"):
            single, grouped = importances(model, pred)
            out[name]["waznosc_grup"] = grouped
            importance_rows += [{"model": name, **r} for r in single[:20]]
        if name == "lr_bin":
            coef_rows = lr_coefficients(model, pred)[:20]
        wariant = "3_klasy" if label == "label" else "binarnie"
        rows.append(table_row(name, wariant, opis, metrics["wszystkie"]))
        for tempo in TEMPO_ORDER:
            if tempo in metrics:
                tempo_rows.append({"tempo": tempo, **table_row(name, wariant, opis, metrics[tempo])})
        pred.unpersist()
        print(name, rows[-1])

    baseline = load_json(results / "baseline.json")
    for name, opis in BASELINES.items():
        for wariant in ("3_klasy", "binarnie"):
            rows.append(table_row(name, wariant, opis, baseline[name][wariant]["wszystkie"]))
            for tempo in TEMPO_ORDER:
                if tempo in baseline[name][wariant]:
                    tempo_rows.append({"tempo": tempo, **table_row(name, wariant, opis, baseline[name][wariant][tempo])})

    # Podział losowy a podział po graczach: te same algorytmy i parametry.
    players = load_json(results / "podzial_po_graczach.json")
    control = []
    for name in players["modele"]:
        m_rand, m_play = out[name]["metryki"]["wszystkie"], players["modele"][name]
        for k in ("accuracy", "log_loss", "f1_makro", "roc_auc"):
            if k in m_rand and k in m_play:
                control.append({"model": name, "metryka": k, "podzial_losowy": m_rand[k], "podzial_po_graczach": m_play[k]})

    save_json(results / "test.json", out)
    save_csv(results / "porownanie_test.csv", rows)
    save_csv(results / "tempo_test.csv", [{k: v for k, v in r.items() if k != "opis"} for r in tempo_rows])
    save_csv(results / "waznosc_cech.csv", importance_rows)
    save_csv(results / "wspolczynniki_lr.csv", coef_rows)
    save_csv(results / "kontrola_graczy.csv", control)
    spark.stop()


if __name__ == "__main__":
    main()
