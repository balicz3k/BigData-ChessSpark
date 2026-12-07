"""Przygotowanie danych: surowy PGN -> DataFrame -> czyszczenie -> Parquet.

Uruchomienie:
    .venv/bin/python -m src.prepare --probka   # 50 MB, ok. 1 min
    .venv/bin/python -m src.prepare            # pełne 5,5 GB

Wynik:
- Parquet czystych partii, partycjonowany po tempie: data/parquet/{tryb}/games (lokalnie)
  i kopia w HDFS (storage.parquet_hdfs), jeśli ustawiona,
- wyniki/{tryb}/czyszczenie.json i czyszczenie.csv (liczniki odrzuceń, czasy).

PGN parsujemy raz; kolejne kroki (statystyki, problem A i B) czytają już Parquet.
"""

from __future__ import annotations

import time

from pyspark import StorageLevel

from src.clean import clean, counts_table
from src.config import load_config, resolve, tryb_parser
from src.load_pgn import read_games
from src.results_io import save_csv, save_json
from src.spark_session import get_spark, hdfs_uri, input_path


def main() -> None:
    args = tryb_parser(__doc__.splitlines()[0]).parse_args()
    cfg = load_config("probka" if args.probka else "full")
    results = resolve(cfg, cfg["storage"]["results"])
    parquet = resolve(cfg, cfg["storage"]["parquet"])
    spark = get_spark(cfg, f"prepare-{cfg['tryb']}")
    times = {}

    start = time.time()
    source = input_path(cfg)
    raw = read_games(spark, source, cfg["input"]["max_plies"])
    # Parsowanie PGN w Pythonie to najdroższy krok. Czyszczenie wykonuje na tych samych
    # danych kilka akcji (liczby, duplikaty, powody), a potem zapis, więc wynik parsowania
    # utrwalamy. MEMORY_AND_DISK: gdy 12 GB sterownika nie wystarczy, część partycji trafia
    # na dysk zamiast liczyć się od nowa.
    raw.persist(StorageLevel.MEMORY_AND_DISK)

    games, counts = clean(raw, cfg["cleaning"])
    times["parsowanie_i_czyszczenie_s"] = round(time.time() - start, 1)

    # Partycje po tempie: problem A ocenia wyniki osobno dla każdego tempa, a filtr
    # po tempie czyta wtedy tylko jeden podkatalog (partition pruning).
    step = time.time()
    games.write.mode("overwrite").partitionBy("tempo").parquet("file://" + str(parquet))
    times["zapis_parquet_lokalnie_s"] = round(time.time() - step, 1)
    raw.unpersist()

    hdfs_target = cfg["storage"].get("parquet_hdfs")
    if hdfs_target:
        # Kopia w HDFS: ten sam zbiór w drugiej lokalizacji (czytamy już z lokalnego Parquet).
        step = time.time()
        target = hdfs_uri(cfg) + hdfs_target.format(tryb=cfg["tryb"])
        spark.read.parquet("file://" + str(parquet)).write.mode("overwrite").partitionBy("tempo").parquet(target)
        times["zapis_parquet_hdfs_s"] = round(time.time() - step, 1)
    times["razem_s"] = round(time.time() - start, 1)

    table = counts_table(counts)
    save_csv(results / "czyszczenie.csv", table)
    save_json(results / "czyszczenie.json", {
        "zrodlo": f"{cfg['input']['source']}: {cfg['input'][cfg['input']['source'] + '_' + cfg['tryb']]}",
        "reguly": cfg["cleaning"],
        "liczniki": counts,
        "parquet_lokalnie": str(parquet.relative_to(resolve(cfg, "."))),
        "parquet_hdfs": hdfs_target.format(tryb=cfg["tryb"]) if hdfs_target else None,
        "czasy": times,
    })
    for row in table:
        print(f"{row['powod']:>16}: {row['liczba']:>10}  ({row['procent']}%)")
    print(f"Czasy: {times}. Wyniki: {results}")
    spark.stop()


if __name__ == "__main__":
    main()
