"""Przygotowanie danych: surowy PGN -> DataFrame -> czyszczenie -> liczniki odrzuceń.

Uruchomienie:
    .venv/bin/python -m src.prepare --probka   # 50 MB, ok. 1 min
    .venv/bin/python -m src.prepare            # pełne 5,5 GB

Wynik: wyniki/{tryb}/czyszczenie.json i czyszczenie.csv.
"""

from __future__ import annotations

import time

from pyspark import StorageLevel

from src.clean import clean, counts_table
from src.config import load_config, resolve, tryb_parser
from src.load_pgn import read_games
from src.results_io import save_csv, save_json
from src.spark_session import get_spark, input_path


def main() -> None:
    args = tryb_parser(__doc__.splitlines()[0]).parse_args()
    cfg = load_config("probka" if args.probka else "full")
    results = resolve(cfg, cfg["storage"]["results"])
    spark = get_spark(cfg, f"prepare-{cfg['tryb']}")

    start = time.time()
    source = input_path(cfg)
    raw = read_games(spark, source, cfg["input"]["max_plies"])
    # Parsowanie PGN w Pythonie to najdroższy krok. Czyszczenie wykonuje na tych samych
    # danych kilka akcji (liczby, duplikaty, powody), więc wynik parsowania utrwalamy.
    # MEMORY_AND_DISK: gdy 12 GB sterownika nie wystarczy, część partycji trafia na dysk
    # zamiast liczyć się od nowa.
    raw.persist(StorageLevel.MEMORY_AND_DISK)

    games, counts = clean(raw, cfg["cleaning"])
    elapsed = time.time() - start

    table = counts_table(counts)
    save_csv(results / "czyszczenie.csv", table)
    save_json(results / "czyszczenie.json", {
        "zrodlo": f"{cfg['input']['source']}: {cfg['input'][cfg['input']['source'] + '_' + cfg['tryb']]}",
        "reguly": cfg["cleaning"],
        "liczniki": counts,
        "czas_s": round(elapsed, 1),
    })
    for row in table:
        print(f"{row['powod']:>16}: {row['liczba']:>10}  ({row['procent']}%)")
    print(f"Czas: {elapsed:.0f} s. Wyniki: {results}")

    raw.unpersist()
    spark.stop()


if __name__ == "__main__":
    main()
