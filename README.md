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

Stan prac i polecenia uruchomienia są opisane niżej, w miarę dodawania kolejnych etapów.
