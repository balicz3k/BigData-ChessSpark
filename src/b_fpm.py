"""Problem B: częste wzorce w debiutach (FPGrowth) – struktura i popularność otwarć.

Transakcja = jedna partia, elementy = pierwsze ``n_plies`` półruchów z numerem ruchu i stroną,
np. ``1w:e4``, ``1b:c5``, ``2w:Nf3``. Numer jest potrzebny, bo FPGrowth traktuje transakcję
jak zbiór: bez numeru ``e4`` w 1. ruchu i ``e4`` w 5. ruchu byłyby tym samym elementem.
Wyniku partii celowo NIE ma w transakcjach: problem B opisuje, jak się gra debiuty, a nie
kto wygrywa (to problem A).

Kroki:
1. FPGrowth dla kilku progów minSupport/minConfidence: liczba zbiorów częstych, reguł, czas.
2. Ustawienie główne: zbiory i reguły zapisane w Parquet; reguły podzielone na kategorie
   (odbicie, wsteczna, do przodu) i najlepsze według liftu i ufności.
3. Stabilność: reguły wyznaczone osobno na dwóch losowych połowach partii – czy się powtarzają?
4. Popularność najczęstszych początków partii w przedziałach Elo i w tempach.
5. Dla porównania PrefixSpan (wzorce sekwencyjne bez numerów ruchów) na losowej frakcji.

Uruchomienie: ``.venv/bin/python -m src.b_fpm [--probka]``
Wynik: data/problem_b/{tryb}/ (Parquet) i wyniki/{tryb}/b/*.csv, *.json
"""

from __future__ import annotations

import re
import time

from pyspark.ml.fpm import FPGrowth, PrefixSpan
from pyspark.sql import DataFrame
from pyspark.sql import functions as F

from src.config import load_config, resolve, tryb_parser
from src.metrics import TEMPO_ORDER
from src.results_io import save_csv, save_json
from src.spark_session import get_spark

ELO_ORDER = ["u1200", "1200", "1600", "2000", "2400"]
_ITEM = re.compile(r"^(\d+)([wb]):(.+)$")


def transactions(games: DataFrame, n_plies: int) -> DataFrame:
    """Kolumna ``items``: ``{numer ruchu}{w|b}:{SAN}`` dla pierwszych ``n_plies`` półruchów."""
    item = lambda san, i: F.concat(  # noqa: E731
        (F.floor(i / 2) + 1).cast("string"), F.when(i % 2 == 0, F.lit("w")).otherwise(F.lit("b")), F.lit(":"), san)
    return games.withColumn("items", F.transform(F.slice("moves", 1, n_plies), item))


def elo_bucket(col: str):
    """Te same przedziały Elo co w projekcie 1 (``src/pgn.py: elo_bucket``), ze średniej pary."""
    c = F.col(col)
    return (F.when(c < 1200, "u1200").when(c < 1600, "1200").when(c < 2000, "1600")
            .when(c < 2400, "2000").otherwise("2400"))


def ply_index(item: str) -> int:
    """``2b:Nc6`` -> 3 (półruchy liczone od 0)."""
    number, side, _ = _ITEM.match(item).groups()
    return 2 * (int(number) - 1) + (0 if side == "w" else 1)


def target_square(item: str) -> str:
    """Pole docelowe ruchu SAN (bez promocji, szacha i mata), np. ``exd5`` -> ``d5``."""
    san = _ITEM.match(item).group(3).rstrip("+#")
    san = san.split("=")[0]
    return san[-2:] if not san.startswith("O-O") else san


def rule_category(antecedent: list[str], consequent: list[str]) -> str:
    """Rodzaj reguły (następnik ma zawsze jeden element):

    - ``odbicie``: następnik bije na polu, na którym przeciwnik bił półruch wcześniej
      (np. 3w:exd5 → 3b:exd5) – odpowiedź praktycznie wymuszona, trywialna,
    - ``wsteczna``: następnik to półruch WCZEŚNIEJSZY niż któryś z poprzednika
      (np. 2w:Bg2 → 1w:g3) – zwykle wynika wprost z zasad gry (goniec nie wyjdzie na g2
      bez ruchu pionem g), więc też trywialna, mimo wysokiego liftu,
    - ``do_przodu``: następnik jest później niż cały poprzednik – plan lub teoria debiutu
      (np. 1w:g3 → 2w:Bg2). Tu szukamy reguł ciekawych.
    """
    target = consequent[0]
    plies = {ply_index(a): a for a in antecedent}
    t = ply_index(target)
    before = plies.get(t - 1)
    if before and "x" in _ITEM.match(target).group(3) and "x" in _ITEM.match(before).group(3) \
            and target_square(before) == target_square(target):
        return "odbicie"
    if t < max(plies):
        return "wsteczna"
    return "do_przodu"


def run_fpgrowth(tx: DataFrame, min_support: float, min_confidence: float):
    fp = FPGrowth(itemsCol="items", minSupport=min_support, minConfidence=min_confidence)
    start = time.time()
    model = fp.fit(tx)
    itemsets = model.freqItemsets.cache()
    rules = model.associationRules.cache()
    n_itemsets, n_rules = itemsets.count(), rules.count()
    return model, itemsets, rules, {
        "minSupport": min_support, "minConfidence": min_confidence,
        "zbiory_czeste": n_itemsets, "reguly": n_rules,
        "najdluzszy_zbior": itemsets.agg(F.max(F.size("items"))).first()[0] or 0,
        "czas_s": round(time.time() - start, 1),
    }


def rule_rows(rules: DataFrame) -> list[dict]:
    rows = []
    for r in rules.collect():
        rows.append({
            "poprzednik": " ".join(sorted(r["antecedent"], key=ply_index)),
            "nastepnik": r["consequent"][0],
            "kategoria": rule_category(r["antecedent"], r["consequent"]),
            # ile półruchów dzieli następnik od ostatniego półruchu poprzednika
            "odstep": ply_index(r["consequent"][0]) - max(ply_index(a) for a in r["antecedent"]),
            "support": round(r["support"], 5), "confidence": round(r["confidence"], 4), "lift": round(r["lift"], 3),
        })
    return rows


def prefix_shares(tx: DataFrame, group: str, order: list[str], n_plies: int, top: int) -> list[dict]:
    """Udział ``top`` najczęstszych początków (pierwsze ``n_plies`` półruchów) w każdej grupie."""
    pref = tx.filter(F.size("moves") >= n_plies).withColumn("poczatek", F.concat_ws(" ", F.slice("moves", 1, n_plies)))
    best = [r["poczatek"] for r in pref.groupBy("poczatek").count().orderBy(F.desc("count")).limit(top).collect()]
    totals = {r[group]: r["count"] for r in tx.groupBy(group).count().collect()}
    counts = {(r[group], r["poczatek"]): r["count"]
              for r in pref.filter(F.col("poczatek").isin(best)).groupBy(group, "poczatek").count().collect()}
    return [{"poczatek": p, **{g: round(100 * counts.get((g, p), 0) / totals[g], 3) for g in order if g in totals}}
            for p in best]


def main() -> None:
    args = tryb_parser(__doc__.splitlines()[0]).parse_args()
    cfg = load_config("probka" if args.probka else "full")
    b, seed = cfg["problem_b"], cfg["seed"]
    results = resolve(cfg, cfg["storage"]["results"]) / "b"
    store = resolve(cfg, cfg["storage"]["problem_b"])
    spark = get_spark(cfg, f"b-fpm-{cfg['tryb']}")

    games = spark.read.parquet("file://" + str(resolve(cfg, cfg["storage"]["parquet"])))
    tx = (transactions(games, b["n_plies"]).withColumn("elo", elo_bucket("elo_mean"))
          .select("game_id", "items", "moves", "tempo", "elo"))
    # Transakcje idą do FPGrowth kilka razy (4 progi, 2 połowy, grupy): trzymamy je w pamięci.
    tx.cache()
    n = tx.count()

    # 1. Porównanie progów.
    settings = []
    for s in b["settings"]:
        _, itemsets, rules, info = run_fpgrowth(tx.select("items"), s["minSupport"], s["minConfidence"])
        settings.append(info)
        itemsets.unpersist()
        rules.unpersist()
        print(info)
    save_csv(results / "progi.csv", settings)

    # 2. Ustawienie główne: zapis i analiza reguł.
    main_s = b["main"]
    model, itemsets, rules, info = run_fpgrowth(tx.select("items"), main_s["minSupport"], main_s["minConfidence"])
    itemsets.write.mode("overwrite").parquet(f"file://{store}/zbiory_czeste")
    rules.write.mode("overwrite").parquet(f"file://{store}/reguly")
    model.write().overwrite().save(f"{store}/model_fpgrowth")
    rows = rule_rows(rules)
    top = b["top_rules"]
    categories = {}
    for cat in ("odbicie", "wsteczna", "do_przodu"):
        sel = [r for r in rows if r["kategoria"] == cat]
        categories[cat] = {
            "reguly": len(sel),
            "srednia_confidence": round(sum(r["confidence"] for r in sel) / len(sel), 4) if sel else None,
            "srednia_lift": round(sum(r["lift"] for r in sel) / len(sel), 3) if sel else None,
        }
        save_csv(results / f"reguly_{cat}_top_lift.csv", sorted(sel, key=lambda r: -r["lift"])[:top] or [{"brak": ""}])
    save_csv(results / "reguly_top_lift.csv", sorted(rows, key=lambda r: -r["lift"])[:top])
    save_csv(results / "reguly_top_confidence.csv", sorted(rows, key=lambda r: (-r["confidence"], -r["support"]))[:top])
    top_sets = itemsets.orderBy(F.desc("freq")).filter(F.size("items") >= 4).limit(top).collect()
    save_csv(results / "zbiory_top.csv", [{"zbior": " ".join(sorted(r["items"], key=ply_index)), "liczba": r["freq"],
                                           "support": round(r["freq"] / n, 5)} for r in top_sets])

    # 3. Stabilność: te same progi na dwóch losowych połowach.
    half_a, half_b = tx.select("items").randomSplit([0.5, 0.5], seed=seed)
    keyed = []
    for half in (half_a, half_b):
        _, _, r_half, _ = run_fpgrowth(half, main_s["minSupport"], main_s["minConfidence"])
        keyed.append(r_half.select(F.array_sort("antecedent").alias("a"), F.col("consequent").alias("c"),
                                   "confidence", "lift"))
    joined = keyed[0].join(keyed[1].withColumnRenamed("confidence", "conf2").withColumnRenamed("lift", "lift2"),
                           ["a", "c"])
    stats = joined.agg(F.count("*").alias("wspolne"), F.corr("lift", "lift2").alias("korelacja_lift"),
                       F.avg(F.abs(F.col("confidence") - F.col("conf2"))).alias("sr_roznica_confidence"),
                       F.max(F.abs(F.col("confidence") - F.col("conf2"))).alias("max_roznica_confidence")).first()
    stability = {"reguly_polowa_1": keyed[0].count(), "reguly_polowa_2": keyed[1].count(),
                 **{k: (round(v, 5) if isinstance(v, float) else v) for k, v in stats.asDict().items()}}

    # 4. Popularność początków partii (pierwsze 4 półruchy) w przedziałach Elo i w tempach.
    save_csv(results / "poczatki_wg_elo.csv", prefix_shares(tx, "elo", ELO_ORDER, 4, 10))
    save_csv(results / "poczatki_wg_tempa.csv", prefix_shares(tx, "tempo", TEMPO_ORDER, 4, 10))

    # 5. PrefixSpan: sekwencje SAN bez numerów (kolejność ma znaczenie, pozycja w partii nie).
    ps = b["prefixspan"]
    seqs = tx.sample(fraction=ps["fraction"], seed=seed).select(
        F.transform(F.slice("moves", 1, b["n_plies"]), lambda m: F.array(m)).alias("sequence"))
    n_seqs = seqs.count()
    start = time.time()
    patterns = PrefixSpan(minSupport=ps["minSupport"], maxPatternLength=ps["maxPatternLength"]) \
        .findFrequentSequentialPatterns(seqs).cache()
    n_patterns = patterns.count()
    ps_time = round(time.time() - start, 1)
    long_patterns = patterns.filter(F.size("sequence") >= 4).orderBy(F.desc("freq")).limit(top).collect()
    save_csv(results / "prefixspan_top.csv", [{"sekwencja": " ".join(e[0] for e in r["sequence"]),
                                               "liczba": r["freq"], "support": round(r["freq"] / n_seqs, 5)}
                                              for r in long_patterns])

    save_json(results / "podsumowanie.json", {
        "transakcje": n, "polruchy_w_transakcji": b["n_plies"],
        "elementy_rozne": tx.select(F.explode("items")).distinct().count(),
        "ustawienie_glowne": info, "kategorie_regul": categories, "stabilnosc": stability,
        "prefixspan": {**ps, "sekwencje": n_seqs, "wzorce": n_patterns, "czas_s": ps_time},
    })
    print(info, categories, stability)
    spark.stop()


if __name__ == "__main__":
    main()
