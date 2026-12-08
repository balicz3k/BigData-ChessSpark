"""Wyniki do lokalnej MongoDB z projektu 1 (kontener ``partie-mongo``, TLS + hasło).

Połączenie robi ``src/mongo_io.py`` z projektu 1, wczytany bezpośrednio z pliku: ten sam kod
TLS (plik CA, bez ``tlsAllowInvalidCertificates``) i ten sam ``.env`` projektu 1, więc hasła
nie są kopiowane do tego repozytorium.

Kolekcje w bazie ``chess``:
- ``p2_metrics``: jeden dokument na (tryb, problem, model, wariant, zbiór, tempo) – metryki
  modeli i baseline'ów z problemu A oraz wyniki strojenia,
- ``p2_rules``: reguły FPGrowth z ustawienia głównego (problem B).

Zapis to upsert po kluczu z unikalnym indeksem, więc ponowne uruchomienie nie dubluje
dokumentów (skrypt sprawdza to, zapisując dwa razy).

Uruchomienie: ``.venv/bin/python -m src.mongo_store [--probka]``
"""

from __future__ import annotations

import importlib.util
from datetime import datetime, timezone

from src.config import load_config, resolve, tryb_parser
from src.results_io import load_json, save_json

METRIC_KEY = ["tryb", "problem", "model", "wariant", "zbior", "tempo"]
RULE_KEY = ["tryb", "poprzednik", "nastepnik"]


def project1_mongo(cfg):
    """Moduł ``mongo_io`` z projektu 1 (szuka swojego ``.env`` i certyfikatów w projekcie 1)."""
    path = resolve(cfg, cfg["project1_dir"]) / "src" / "mongo_io.py"
    spec = importlib.util.spec_from_file_location("p1_mongo_io", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def metric_docs(cfg) -> list[dict]:
    a = resolve(cfg, cfg["storage"]["results"]) / "a"
    tryb = cfg["tryb"]
    docs = []
    for name, entry in load_json(a / "test.json").items():
        for tempo, m in entry["metryki"].items():
            wariant = "binarnie" if "roc_auc" in m else "3_klasy"
            docs.append({"tryb": tryb, "problem": "A", "model": name, "wariant": wariant, "zbior": "test",
                         "tempo": tempo, "opis": entry["opis"], "metryki": m})
    baseline = load_json(a / "baseline.json")
    for name in ("wiekszosciowa", "wzor_elo"):
        for wariant in ("3_klasy", "binarnie"):
            for tempo, m in baseline[name][wariant].items():
                docs.append({"tryb": tryb, "problem": "A", "model": name, "wariant": wariant, "zbior": "test",
                             "tempo": tempo, "opis": "baseline", "metryki": m})
    tuning = load_json(a / "strojenie.json")
    for name, s in tuning["strojone"].items():
        docs.append({"tryb": tryb, "problem": "A", "model": name, "wariant": "strojenie", "zbior": "cv",
                     "tempo": "wszystkie", "opis": "CrossValidator", "metryki": s})
    b = load_json(resolve(cfg, cfg["storage"]["results"]) / "b" / "podsumowanie.json")
    docs.append({"tryb": tryb, "problem": "B", "model": "fpgrowth", "wariant": "glowne", "zbior": "wszystkie",
                 "tempo": "wszystkie", "opis": "FPGrowth", "metryki": b})
    return docs


def rule_docs(cfg, spark) -> list[dict]:
    from src.b_fpm import rule_rows  # import tutaj: moduł potrzebuje Sparka

    store = resolve(cfg, cfg["storage"]["problem_b"])
    rules = spark.read.parquet(f"file://{store}/reguly")
    return [{"tryb": cfg["tryb"], **r} for r in rule_rows(rules)]


def upsert(col, docs: list[dict], key: list[str]) -> None:
    from pymongo import UpdateOne

    col.create_index([(k, 1) for k in key], unique=True)
    now = datetime.now(timezone.utc)
    col.bulk_write([UpdateOne({k: d[k] for k in key}, {"$set": {**d, "updated_at": now}}, upsert=True) for d in docs])


def main() -> None:
    args = tryb_parser(__doc__.splitlines()[0]).parse_args()
    cfg = load_config("probka" if args.probka else "full")
    from src.spark_session import get_spark

    spark = get_spark(cfg, f"mongo-{cfg['tryb']}")
    metrics, rules = metric_docs(cfg), rule_docs(cfg, spark)
    spark.stop()

    mongo = project1_mongo(cfg)
    client = mongo.local_client()
    db = client[mongo.DB_NAME]
    counts = []
    for attempt in (1, 2):  # drugi zapis tych samych danych nie może zwiększyć liczby dokumentów
        upsert(db["p2_metrics"], metrics, METRIC_KEY)
        upsert(db["p2_rules"], rules, RULE_KEY)
        counts.append({
            "p2_metrics": db["p2_metrics"].count_documents({"tryb": cfg["tryb"]}),
            "p2_rules": db["p2_rules"].count_documents({"tryb": cfg["tryb"]}),
        })
        print(f"zapis {attempt}: {counts[-1]}")
    if counts[0] != counts[1]:
        raise SystemExit("BŁĄD: drugi zapis zmienił liczbę dokumentów")
    best = db["p2_rules"].find({"tryb": cfg["tryb"], "kategoria": "do_przodu"}, {"_id": 0, "poprzednik": 1,
                               "nastepnik": 1, "lift": 1}).sort("lift", -1).limit(3)
    save_json(resolve(cfg, cfg["storage"]["results"]) / "mongo.json", {
        "baza": mongo.DB_NAME, "dokumenty_po_zapisie_1": counts[0], "dokumenty_po_zapisie_2": counts[1],
        "zapytanie_top3_do_przodu": list(best),
    })
    client.close()


if __name__ == "__main__":
    main()
