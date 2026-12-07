"""Test środowiska: Spark startuje, widzi HDFS projektu 1 i czyta kilka całych partii.

Rekordem nie jest linia, tylko cała partia: separator rekordów Hadoopa ustawiamy na
pustą linię przed nagłówkiem ``[Event "``. Separator wypada z rekordu, więc każdy
rekord poza pierwszym w pliku zaczyna się od ``"Rated ... game"]``.

Uruchomienie: ``.venv/bin/python -m src.hello_spark --probka``
"""

from __future__ import annotations

from src.config import load_config, tryb_parser
from src.spark_session import get_spark, input_path


def main() -> None:
    args = tryb_parser(__doc__.splitlines()[0]).parse_args()
    cfg = load_config("probka" if args.probka else "full")
    spark = get_spark(cfg, "hello-spark")
    sc = spark.sparkContext
    print(f"Spark {spark.version}, master {sc.master}, rdzenie: {sc.defaultParallelism}")

    path = input_path(cfg)
    print(f"Wejście: {path}")
    records = sc.newAPIHadoopFile(
        path,
        "org.apache.hadoop.mapreduce.lib.input.TextInputFormat",
        "org.apache.hadoop.io.LongWritable",
        "org.apache.hadoop.io.Text",
        conf={"textinputformat.record.delimiter": '\n\n[Event "'},
    ).values()
    print(f"Partycje (splity wejścia): {records.getNumPartitions()}")

    for i, text in enumerate(records.take(3)):
        lines = text.splitlines()
        site = next((line for line in lines if line.startswith("[Site ")), "?")
        print(f"rekord {i}: {len(lines)} linii, pierwsza: {lines[0][:45]!r}, {site}")

    spark.stop()


if __name__ == "__main__":
    main()
