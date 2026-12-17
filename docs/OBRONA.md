# Obrona projektu 2: pokaz na żywo i plan nauki

Wszystkie liczby pochodzą z `wyniki/full/` oraz `sprawozdanie_latex/tables_generated.tex`.
Polecenia uruchamiamy z katalogu repozytorium na Kubuntu.

---

## 0. Projekt w trzech zdaniach (tak zacząć)

> Biorę z HDFS te same 5,5 GB partii z Lichess co w projekcie 1 i przetwarzam je w Apache Spark: wczytanie,
> czyszczenie, zapis do Parquet, statystyki. Na tych danych rozwiązuję dwa osobne problemy:
> **A**, czyli przewidywanie wyniku partii przed pierwszym ruchem (klasyfikacja w `pyspark.ml`), oraz
> **B**, czyli szukanie częstych wzorców w pierwszych ruchach (FP-Growth). Metryki i reguły zapisuję do MongoDB.

Główny wniosek: **ranking Elo daje prawie całą informację, jaką mamy przed partią.** Najlepszy model
(regresja logistyczna) ma ROC AUC 0,5806, a sam wzór Elo 0,5790. Remisów nie da się przewidzieć.

---

## 1. Pokaz na żywo – scenariusz (ok. 10 min)

### Przed zajęciami (5 min wcześniej)

```bash
cd ~/Documents/.../BigData-ChessSpark            # właściwa ścieżka
docker ps --format '{{.Names}}: {{.Status}}'     # muszą działać: partie-hadoop i partie-mongo
docker start partie-hadoop partie-mongo          # jeśli nie działają
.venv/bin/python -m pytest -q                    # szybki test, że środowisko żyje
```
Otwórz w przeglądarce plików lub w VS Code: `plots/full/`, `wyniki/full/`, `sprawozdanie_latex/sprawozdanie.pdf`.

Na pokazie wszystko uruchamiamy na **próbce 50 MB** (`--probka`), bo pełne dane to 45–60 minut.
Wyniki z pełnych danych pokazujemy z plików, które już są policzone.

### Krok 1. Spark czyta HDFS, a rekord to cała partia (ok. 20 s)
```bash
.venv/bin/python -m src.hello_spark --probka
```
**Co powiedzieć:** Spark działa lokalnie (`local[*]`, czyli na wszystkich rdzeniach procesora) i czyta HDFS
z kontenera z projektu 1. Adres IP kontenera bierze z `docker inspect`. Separator rekordów to pusta linia
przed `[Event "`, więc `newAPIHadoopFile` zwraca od razu całe partie, a nie pojedyncze linie.
Wypisują się trzy pełne partie.

### Krok 2. Czyszczenie i Parquet (ok. 15 s)
```bash
.venv/bin/python -m src.prepare --probka
cat wyniki/full/czyszczenie.csv
ls data/parquet/full/games/
```
**Co powiedzieć:** stosuję 10 reguł po kolei. Każda partia jest liczona przy pierwszej regule, którą łamie,
więc liczniki sumują się do liczby wszystkich partii. Na pełnych danych z 2 362 417 partii zostaje
2 341 453 (99,11%). Odpadają boty (11 369), partie bez ruchów (7 115), partie korespondencyjne bez tempa
(2 260) i wynik `*` (220). Duplikatów jest 0. Parquet jest partycjonowany po tempie (katalogi `tempo=blitz`
itd.), a kopia trafia do HDFS. PGN parsujemy raz, potem wszystko czyta Parquet.
Wczytanie i czyszczenie 5,5 GB zajmuje 83,5 s.

### Krok 3. Analiza danych – pokazać wykresy (bez uruchamiania)
Otwórz `plots/full/wynik_vs_roznica_elo.png` i inne wykresy z `plots/full/`.
**Co powiedzieć:**
- białe wygrywają 49,81%, czarne 46,48%, remisy to tylko 3,71%;
- korelacja wyniku z różnicą Elo (Pearson) wynosi 0,161;
- test chi-kwadrat: najsilniej z wynikiem wiąże się różnica Elo (V Craméra 0,114), tempo słabo (0,030),
  debiut prawie wcale (0,014);
- **ciekawostka:** wzór Elo przecenia faworyta. Przy średniej różnicy +424 białe zdobywają 0,829 pkt,
  a wzór daje 0,920. Dlatego model ML ma szansę pobić wzór.

### Krok 4. Problem A – zapisane modele i wyniki (ok. 30 s)
```bash
.venv/bin/python -m src.evaluate_saved --probka
```
**Co powiedzieć:** modele zapisane jako `PipelineModel` wczytuję z dysku i liczę metryki jeszcze raz.
Wyniki zgadzają się z tymi z treningu, co pokazuje, że zapis i odczyt modelu działają.
Strojenia nie puszczamy na żywo, bo nawet na próbce trwa ok. 4,5 min.

Potem pokaż `wyniki/full/a/porownanie_test.csv` albo tabelę w sprawozdaniu (wyniki na pełnym teście,
468 833 partie):

| Model | Accuracy | Log loss | ROC AUC (białe vs reszta) |
|---|---|---|---|
| klasa większościowa | 0,498 | 0,825 | 0,500 |
| wzór Elo | 0,532 | 0,815 | 0,5790 |
| regresja logistyczna (LR) | **0,536** | **0,808** | **0,5806** |
| las losowy (RF) | 0,535 | 0,811 | 0,5799 |
| GBT | – | – | 0,5795 |
| LR z wagami klas | 0,358 | 1,076 | – (remis: czułość 0,48) |

Pokaż też `plots/full/a_waznosc_cech.png` i `a_roc_auc_wg_tempa.png`.

### Krok 5. Problem B – FP-Growth na żywo (ok. 20 s)
```bash
.venv/bin/python -m src.b_fpm --probka
head -12 wyniki/full/b/reguly_do_przodu_top_lift.csv
```
**Co powiedzieć:** transakcja to pierwsze 8 półruchów partii, np. `1w:e4 1b:e5 2w:Nf3`. Na pełnych
danych to 2 341 453 transakcje. Przy minSupport 0,01 i minConfidence 0,3 wychodzi 1176 zbiorów częstych
i 1860 reguł w 41 s. Najciekawsze są reguły „do przodu”, czyli ruch z poprzednika pociąga późniejszy ruch:
- `1w:g3 → 2w:Bg2`: confidence 0,887, lift 52 (fianchetto),
- `1w:b3 → 2w:Bb2`: confidence 0,926, lift 48,
- `1w:d4 1b:e5 → 2w:dxe5`: lift 52 (przyjęcie gambitu).

Duży lift mają systemy i typowe odpowiedzi, a nie najpopularniejsze debiuty.
Najczęstszy zbiór to `e4 e5 Nf3 Nc6` (8,5% partii). Poniżej 1200 Elo gra go 12,9% par,
a powyżej 2400 tylko 2,9%. Mocniejsi gracze grają bardziej różnorodnie (`plots/full/b_poczatki_wg_elo.png`).

### Krok 6. MongoDB (ok. 10 s)
```bash
.venv/bin/python -m src.mongo_store --probka
cat wyniki/full/mongo.json | head -25
```
**Co powiedzieć:** w bazie `chess` są kolekcje `p2_metrics` (76 dokumentów) i `p2_rules` (1860).
Zapis jest **idempotentny**: po drugim zapisie liczba dokumentów jest taka sama, bo nic się nie dubluje.
W pliku widać też przykładowe zapytanie, czyli 3 reguły z najwyższym liftem.

### Zakończenie (30 s)
Na koniec pokaż `run_all.sh`. Odtwarza cały projekt od zera jednym poleceniem, a `--probka` robi to
samo na 50 MB w ok. 8 minut. Wybór końcowy: w problemie A regresja logistyczna (najlepszy log loss i AUC,
najprostsza), w problemie B FP-Growth z progami 0,01 / 0,3 i reguły „do przodu”.

**Plan B, gdyby Docker lub HDFS nie działał:** w `config.yaml` ustaw `input.source: local`
(te same pliki z dysku) albo pokaż log `wyniki/logi/run_all_probka.txt` i gotowe wyniki.

---

## 2. Plan nauki (ok. 1,5 h, po kolei)

| # | Czas | Co | Pliki |
|---|---|---|---|
| 1 | 10 min | Cel i dwa problemy, przepływ danych | `README.md`, slajdy 1–2 |
| 2 | 15 min | Wczytanie: rekord = partia, HDFS po IP kontenera, jawny schemat | `src/load_pgn.py`, `src/parse.py`, `src/spark_session.py` |
| 3 | 15 min | Czyszczenie: 10 reguł, liczniki, Parquet po tempie | `docs/DANE.md`, `src/clean.py`, `src/prepare.py` |
| 4 | 10 min | Analiza danych: rozkłady, korelacje, chi-kwadrat, wzór Elo | `src/dependencies.py`, `plots/full/` |
| 5 | 20 min | Problem A: podział, cechy, pipeline, punkty odniesienia, CrossValidator, wyniki | `src/a_dataset.py`, `a_pipeline.py`, `a_baselines.py`, `a_train.py`, `a_evaluate.py` |
| 6 | 15 min | Problem B: transakcje, FP-Growth, progi, kategorie reguł, stabilność, PrefixSpan | `src/b_fpm.py` |
| 7 | 5 min | MongoDB i ponowne wczytanie modeli | `src/mongo_store.py`, `src/evaluate_saved.py` |
| 8 | 10 min | Próbne przejście pokazu z sekcji 1 i pytania z sekcji 4 | – |

---

## 3. Pojęcia, które trzeba umieć wyjaśnić

- **HDFS** (Hadoop Distributed File System): rozproszony system plików, który dzieli plik na bloki po 128 MB. Spark tworzy jedną partycję wejścia na blok.
- **RDD** (Resilient Distributed Dataset): podstawowa rozproszona kolekcja w Sparku. Tu używana tylko do wczytania partii, potem zamieniana na DataFrame.
- **DataFrame z jawnym schematem**: tabela z ustalonymi kolumnami i typami (20 kolumn). Spark nie musi zgadywać typów.
- **Parquet**: kolumnowy format pliku. Partycjonowanie po tempie oznacza osobny katalog dla każdego tempa, więc filtr po tempie czyta tylko potrzebne pliki.
- **Leniwe wykonanie (lazy evaluation)**: transformacje tylko budują plan, a liczenie rusza dopiero przy akcji (`count`, `write`).
- **Pipeline** (`StringIndexer` → `OneHotEncoder` → `VectorAssembler` → `StandardScaler` → model): przekształcenia dopasowane tylko na danych treningowych, więc nic nie przecieka z testu.
- **CrossValidator**: walidacja krzyżowa, tu 3 foldy. Wybiera parametry z siatki tylko na części treningowej (16 konfiguracji, ok. 19 min).
- **Log loss**: kara za pewne, ale błędne prawdopodobieństwa. Im mniej, tym lepiej. Mierzy kalibrację, a nie tylko trafienia.
- **ROC AUC**: prawdopodobieństwo, że model da wyższy wynik losowej wygranej białych niż losowej partii bez wygranej białych. 0,5 to losowanie.
- **F1 makro**: średnia F1 po klasach. Każda klasa waży tyle samo, więc remis, którego model nigdy nie przewiduje, mocno ją obniża.
- **FP-Growth**: algorytm szukający zbiorów częstych bez generowania wszystkich kandydatów. Buduje drzewo FP (FP-tree) i rozwija je rekurencyjnie, przez co jest szybszy niż Apriori.
- **Support**: jaka część transakcji zawiera dany zbiór. **Confidence**: P(następnik | poprzednik). **Lift**: confidence podzielone przez support następnika. Lift 1 oznacza brak związku, a lift 52 to 52 razy częściej niż przypadkiem.
- **Kategorie reguł:**
  - *odbicie*: następnik bije na polu, na którym przeciwnik bił chwilę wcześniej (oczywiste),
  - *wsteczna*: następnik jest wcześniejszym ruchem niż poprzednik (wynika z kolejności ruchów, nie jest przewidywaniem),
  - *do przodu*: następnik jest później, więc reguła mówi o planie lub teorii debiutu (te są ciekawe).
- **PrefixSpan**: szukanie częstych **sekwencji**, czyli z uwzględnieniem kolejności, w przeciwieństwie do FP-Growth. Liczony na 10% partii: 709 wzorców w 7,3 s.
- **Idempotentny zapis**: ponowne uruchomienie daje ten sam stan bazy, bez duplikatów.

---

## 4. Prawdopodobne pytania i krótkie odpowiedzi

1. **Dlaczego model prawie nie bije wzoru Elo?** Przed partią wiemy głównie, jakie rankingi mają gracze, a Elo jest dokładnie po to zbudowane. Zysk ML (AUC +0,0015, log loss −0,006) to głównie kalibracja: przewaga białych i to, że wzór przecenia faworyta.
2. **Dlaczego remis nigdy nie jest przewidywany?** Remisy to 3,7% partii i żadna cecha ich dobrze nie wyróżnia, więc najbardziej prawdopodobna klasa nigdy nie jest remisem. Z wagami klas (remis waga 8,98) czułość remisu rośnie do 0,48, ale accuracy spada do 0,36, a log loss rośnie do 1,08. Dlatego wybrałem wariant bez wag.
3. **Jak uniknąłeś przecieku danych?** Test (20%, 468 833 partie) odkładam na samym początku z ziarnem 42. Strojenie odbywa się tylko wewnątrz części treningowej. Rzadkie kody ECO są liczone na danych treningowych. Wszystkie przekształcenia są w Pipeline.
4. **Ci sami gracze są w train i test – czy to problem?** Sprawdziłem to kontrolnym podziałem po graczach (hash nicku): AUC GBT 0,5795 przy losowym podziale i 0,5827 po graczach. Model nie zapamiętuje graczy, bo cechy nie zawierają nicku, tylko rankingi.
5. **Dlaczego uczysz na 400 tys. partii, a nie na wszystkich?** Strojenie 3 foldy × 16 konfiguracji na 1,9 mln partii trwałoby kilka razy dłużej (już teraz ok. 19 min). Frakcja (21,4% części uczącej) i ziarno są w `config.yaml`, a dokładna liczba partii jest w sprawozdaniu. Statystyki i FP-Growth liczę na całości.
6. **Dlaczego wynik partii nie jest w transakcjach w problemie B?** Żeby B był osobnym problemem od A, czyli opisem, jak się gra, a nie kolejną klasyfikacją wyniku.
7. **Skąd wiesz, że reguły są stabilne?** Policzyłem je osobno na dwóch połowach danych: 1841 wspólnych reguł z około 1860, a korelacja lift między połowami wynosi 0,99998.
8. **Dlaczego Spark lokalnie, a nie klaster?** Jedna maszyna z 16 wątkami i 12 GB dla drivera wystarcza na 5,5 GB, a HDFS zostaje z projektu 1. Kod nie zależy od trybu, więc zmiana `master` w `config.yaml` przenosi go na klaster.
9. **Dlaczego Parquet partycjonowany po tempie?** Analizy często filtrują po tempie. Partycjonowanie pozwala czytać tylko potrzebne katalogi (partition pruning), a format kolumnowy czyta tylko potrzebne kolumny.
10. **Ograniczenia?** Dane z jednego dnia (1.09.2026), brak historii graczy (forma, seria), Spark tylko lokalnie, a ECO jest ustalane dopiero po kilku ruchach, więc to nie do końca informacja sprzed partii.
11. **Co nowego względem projektu 1?** Projekt 1 to MapReduce z policzeniem statystyk. Teraz są DataFrame, czyszczenie z licznikami i duplikatami, Parquet, ML z walidacją, FPM i MongoDB z metrykami modeli.
12. **Ile to trwa?** Wczytanie i czyszczenie 83,5 s, zapis Parquet 7,7 s lokalnie i 4,2 s do HDFS, FP-Growth 41 s, strojenie ok. 19 min, całość 45–60 min.
