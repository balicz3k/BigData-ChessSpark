# BigData ChessSpark

Projekt 2 z przedmiotu Big Data (Jakub Balicki): partie szachowe Lichess w Apache Spark.

**Temat:** przewidywanie wyniku partii przed jej rozpoczęciem oraz odkrywanie częstych wzorców w debiutach.

Dwa odrębne problemy analityczne:

| Problem | Cel | Metody (`pyspark.ml`) | Ocena |
|---|---|---|---|
| A – klasyfikacja | wynik partii (wygrana białych / remis / wygrana czarnych) z danych znanych przed pierwszym ruchem | `LogisticRegression`, `RandomForestClassifier`, `GBTClassifier` (wariant binarny) | accuracy, F1, ROC AUC, macierz pomyłek; porównanie z klasą większościową i wzorem Elo |
| B – Frequent Pattern Mining | częste zestawy pierwszych ruchów i reguły „debiut → wynik” | `FPGrowth` | support, confidence, lift dla kilku progów |

## Dane

Ten sam wycinek co w projekcie 1 ([BigData-ChessAnalyzer](https://github.com/balicz3k/BigData-ChessAnalyzer)):
Lichess Open Database, plik `lichess_db_standard_rated_2026-09.pgn.zst` (licencja CC0), pierwsze 5,5 GB PGN
po rozpakowaniu. Surowy PGN leży w HDFS kontenera `partie-hadoop` z projektu 1
(`/user/chess/raw/lichess_2026-09/part-000.pgn … part-007.pgn`) i lokalnie w `ChessAnalyzer/data/`.
Danych nie ma w tym repozytorium. Jeśli ich brak, pobiera je skrypt z projektu 1:

```bash
cd ../ChessAnalyzer && .venv/bin/python -m src.download --full
```

## Przepływ

```text
PGN w HDFS (projekt 1) ─► Spark: rekord = cała partia ─► parser PGN ─► DataFrame (jawny schemat)
   ─► czyszczenie (liczniki odrzuceń) ─► Parquet partycjonowany po tempie
   ─► statystyki, rozkłady, korelacje ─► problem A i problem B ─► JSON/CSV + MongoDB
```

Konfiguracja całego przebiegu (ścieżki, ziarno, frakcje, parametry) jest w `config.yaml`.

## Uruchomienie (etap 1: dane i analiza statystyczna)

```bash
.venv/bin/python -m pytest -q              # testy (parser, czyszczenie, odczyt w Sparku)
.venv/bin/python -m src.prepare            # PGN -> czyszczenie -> Parquet (lokalnie + kopia w HDFS)
.venv/bin/python -m src.describe           # statystyki opisowe i rozkłady -> wyniki/full/eda/
.venv/bin/python -m src.dependencies       # korelacje, chi-kwadrat, wynik vs różnica Elo -> wyniki/full/eda/
.venv/bin/python -m src.eda_plots          # wykresy z plików CSV -> plots/full/
```

Każdy skrypt przyjmuje `--probka` (50 MB zamiast 5,5 GB, wyniki w `wyniki/probka/`).
Reguły czyszczenia i kolumny pochodne: `docs/DANE.md`. Liczniki odrzuceń: `wyniki/full/czyszczenie.csv`.

| Lokalizacja | Format | Zawartość |
|---|---|---|
| HDFS `/user/chess/raw/lichess_2026-09/` | PGN | surowe dane (z projektu 1) |
| `data/parquet/full/games/tempo=…/` | Parquet | czyste partie, partycje po tempie (poza gitem) |
| HDFS `/user/chess/spark/full/games/` | Parquet | kopia tego samego zbioru |
| `wyniki/full/` | JSON, CSV | liczniki, statystyki, metryki (w gicie) |

## Środowisko

Spark działa lokalnie (`local[*]`, 16 rdzeni CPU) z pakietu `pyspark` w `.venv`, bez osobnego kontenera.
To prostsze niż kontener Spark: jeden proces, który czyta HDFS z kontenera projektu 1.

| Składnik | Wersja | Uwagi |
|---|---|---|
| PySpark | 3.5.10 | `spark.driver.memory = 12g` (`config.yaml`) |
| Java | OpenJDK 11 | już zainstalowana na PC, wspierana przez Spark 3.5 (Java 17 wymagałaby `sudo apt`) |
| Python | 3.12 | PySpark 3.5 nie deklaruje wsparcia dla 3.14, więc `.venv` powstaje z `python3.12` |
| HDFS | kontener `partie-hadoop` z projektu 1 | bez zmian w jego konfiguracji, patrz niżej |

```bash
python3.12 -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/python -m src.hello_spark --probka   # Spark + HDFS + odczyt trzech całych partii
```

**Dostęp do HDFS.** Kontener `partie-hadoop` nie wystawia portu NameNode (9000) na hosta, a jego
konfiguracji nie zmieniamy. NameNode słucha jednak na wszystkich interfejsach w sieci Dockera, a DataNode
zgłasza się pod adresem IP kontenera. Spark łączy się więc z `hdfs://<IP kontenera>:9000`, a adres IP
odczytuje przy starcie z `docker inspect` (`src/spark_session.py`). Bez działającego kontenera można
czytać te same części z dysku: `input.source: local` w `config.yaml`.

**Rekord = cała partia.** Separator rekordów Hadoopa (`textinputformat.record.delimiter`) to pusta linia
przed nagłówkiem `[Event "`, więc `sc.newAPIHadoopFile` zwraca od razu całe partie, a nie linie.
Liczba partycji wejścia (po jednej na blok HDFS 128 MB) jest w `wyniki/logi/hello_spark_full.txt`.
