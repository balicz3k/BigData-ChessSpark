"""Powtarzalność: wczytuje zapisane modele, wzorce i metryki i sprawdza, że dają te same wyniki.

1. Każdy zapisany ``PipelineModel`` (problem A) liczy metryki na zapisanym zbiorze testowym
   jeszcze raz; porównanie z ``wyniki/{tryb}/a/test.json`` (różnica musi być ≤ 1e-5).
2. Zapisany model FPGrowth i reguły w Parquet (problem B): liczba reguł zgodna z
   ``wyniki/{tryb}/b/podsumowanie.json``; reguły z wczytanego modelu = reguły z Parquet.
3. Wynik idzie do ``wyniki/{tryb}/evaluate_saved.json``.

Uruchomienie: ``.venv/bin/python -m src.evaluate_saved [--probka]``
"""

from __future__ import annotations

from pyspark.ml import PipelineModel
from pyspark.ml.fpm import FPGrowthModel
from pyspark.sql import functions as F

from src.a_evaluate import MODELS
from src.config import load_config, resolve, tryb_parser
from src.metrics import binary, multiclass
from src.results_io import load_json, save_json
from src.spark_session import get_spark

# Metryki są zaokrąglane do 6 miejsc, a ROC AUC lasu losowego może się różnić w ostatniej cyfrze
# (kolejność remisów w sortowaniu prawdopodobieństw), więc dopuszczamy różnicę 1e-5.
TOLERANCE = 1e-5


def main() -> None:
    args = tryb_parser(__doc__.splitlines()[0]).parse_args()
    cfg = load_config("probka" if args.probka else "full")
    results = resolve(cfg, cfg["storage"]["results"])
    spark = get_spark(cfg, f"evaluate-saved-{cfg['tryb']}")
    test = spark.read.parquet(f"file://{resolve(cfg, cfg['storage']['problem_a'])}/test").cache()
    saved = load_json(results / "a" / "test.json")

    report, ok = {"problem_a": {}}, True
    for name, (label, _) in MODELS.items():
        model = PipelineModel.load(str(resolve(cfg, cfg["storage"]["models"]) / name))
        pred = model.transform(test)
        now = multiclass(pred, label) if label == "label" else binary(pred, label)
        before = saved[name]["metryki"]["wszystkie"]
        diffs = {k: abs(now[k] - before[k]) for k in now if isinstance(now[k], float) and before.get(k) is not None}
        worst = max(diffs.values())
        ok &= worst <= TOLERANCE + 1e-12
        report["problem_a"][name] = {"metryki_teraz": {k: now[k] for k in ("accuracy", "log_loss", "roc_auc") if k in now},
                                     "max_roznica": worst}
        print(f"{name:>18}: max różnica metryk = {worst:.2e}")

    store = resolve(cfg, cfg["storage"]["problem_b"])
    fp = FPGrowthModel.load(f"{store}/model_fpgrowth")
    rules_parquet = spark.read.parquet(f"file://{store}/reguly")
    key = [F.array_sort("antecedent").alias("a"), "consequent"]
    missing = fp.associationRules.select(*key).exceptAll(rules_parquet.select(*key)).count()
    n_rules = rules_parquet.count()
    expected = load_json(results / "b" / "podsumowanie.json")["ustawienie_glowne"]["reguly"]
    ok &= missing == 0 and n_rules == expected
    top = rules_parquet.orderBy(F.desc("lift")).limit(3).collect()
    report["problem_b"] = {"reguly_parquet": n_rules, "reguly_w_podsumowaniu": expected,
                           "reguly_modelu_bez_pary_w_parquet": missing,
                           "top3_lift": [{"poprzednik": r["antecedent"], "nastepnik": r["consequent"],
                                          "lift": round(r["lift"], 3)} for r in top]}
    report["wszystko_zgodne"] = ok
    save_json(results / "evaluate_saved.json", report)
    print(f"Reguły: {n_rules} (oczekiwano {expected}), bez pary: {missing}. Zgodne: {ok}")
    spark.stop()
    if not ok:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
