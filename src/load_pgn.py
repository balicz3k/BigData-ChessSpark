"""Wczytanie surowego PGN do Spark DataFrame: rekord = cała partia, jawny schemat."""

from __future__ import annotations

from functools import partial

from src.parse import GAME_SCHEMA, RECORD_DELIMITER, parse_record


def read_records(spark, path: str, extra_conf: dict | None = None):
    """RDD tekstów partii. ``TextInputFormat`` z własnym separatorem rekordów.

    Hadoop sam pilnuje granic splitów: rekord przecięty granicą bloku czyta do końca
    split, w którym się zaczął, a następny split go pomija.
    """
    conf = {"textinputformat.record.delimiter": RECORD_DELIMITER, **(extra_conf or {})}
    return spark.sparkContext.newAPIHadoopFile(
        path,
        "org.apache.hadoop.mapreduce.lib.input.TextInputFormat",
        "org.apache.hadoop.io.LongWritable",
        "org.apache.hadoop.io.Text",
        conf=conf,
    ).values()


def read_games(spark, path: str, max_plies: int, extra_conf: dict | None = None):
    """DataFrame partii (GAME_SCHEMA). Parsowanie w Pythonie na wykonawcach Sparka."""
    rows = read_records(spark, path, extra_conf).flatMap(partial(parse_record, max_plies=max_plies))
    return spark.createDataFrame(rows, GAME_SCHEMA)
