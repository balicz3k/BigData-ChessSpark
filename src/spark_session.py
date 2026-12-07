"""SparkSession w trybie lokalnym i adres wejścia (HDFS z projektu 1 albo dysk).

HDFS: kontener ``partie-hadoop`` z projektu 1 nie wystawia portu NameNode (9000) na
hosta, a jego konfiguracji nie zmieniamy. NameNode słucha jednak na 0.0.0.0 w sieci
Dockera, więc Spark z hosta łączy się po adresie IP kontenera (``docker inspect``).
DataNode też zgłasza się pod tym adresem IP, więc odczyt bloków działa bez zmian.
"""

from __future__ import annotations

import os
import subprocess
import sys

from src.config import ROOT, resolve


def hdfs_uri(cfg: dict) -> str:
    """``hdfs://<IP kontenera>:9000``. Adres IP zmienia się po restarcie Dockera, więc pytamy za każdym razem."""
    container = cfg["input"]["hdfs_container"]
    ip = subprocess.run(
        ["docker", "inspect", "-f", "{{range .NetworkSettings.Networks}}{{.IPAddress}}{{end}}", container],
        capture_output=True, text=True, check=True,
    ).stdout.strip()
    if not ip:
        raise SystemExit(f"BŁĄD: kontener {container} nie ma adresu IP (czy działa?)")
    return f"hdfs://{ip}:{cfg['input']['hdfs_port']}"


def input_path(cfg: dict) -> str:
    """Ścieżka surowego PGN dla bieżącego trybu: katalog części albo jeden plik."""
    source = cfg["input"]["source"]
    tryb = cfg["tryb"]
    if source == "hdfs":
        return hdfs_uri(cfg) + cfg["input"][f"hdfs_{tryb}"]
    if source == "local":
        return "file://" + str(resolve(cfg, cfg["input"][f"local_{tryb}"]))
    raise ValueError(f"input.source ma być hdfs albo local, jest {source!r}")


def get_spark(cfg: dict, app_name: str, master: str | None = None):
    """SparkSession z ustawieniami z config.yaml.

    Zmienne środowiskowe ustawiamy przed startem JVM:
    - PYSPARK_PYTHON: wykonawcy mają używać tego samego Pythona co sterownik (z .venv),
    - PYTHONPATH: wykonawcy importują nasz parser (``src.parse``, ``src.pgn``),
    - JAVA_HOME: Java 11, wspierana przez Spark 3.5.
    """
    from pyspark.sql import SparkSession

    os.environ["PYSPARK_PYTHON"] = sys.executable
    os.environ["PYSPARK_DRIVER_PYTHON"] = sys.executable
    os.environ["PYTHONPATH"] = os.pathsep.join(filter(None, [str(ROOT), os.environ.get("PYTHONPATH")]))
    os.environ.setdefault("JAVA_HOME", cfg["spark"]["java_home"])

    spark = (
        SparkSession.builder.appName(app_name)
        .master(master or cfg["spark"]["master"])
        .config("spark.driver.memory", cfg["spark"]["driver_memory"])
        .config("spark.sql.shuffle.partitions", cfg["spark"]["shuffle_partitions"])
        .config("spark.sql.session.timeZone", "UTC")
        # HDFS w kontenerze ma jeden DataNode; domyślna replikacja klienta (3) dawałaby
        # bloki z brakującymi replikami.
        .config("spark.hadoop.dfs.replication", "1")
        .config("spark.ui.showConsoleProgress", "false")
        .getOrCreate()
    )
    spark.sparkContext.setLogLevel(cfg["spark"]["log_level"])
    return spark
