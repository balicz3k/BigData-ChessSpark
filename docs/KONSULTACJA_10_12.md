# Konsultacja 10.12 – etap 1 (dane w Sparku, czyszczenie, EDA)

Każda liczba poniżej pochodzi z pliku podanego w nawiasie (katalog `wyniki/full/`).

## Co pokazać (ok. 5 minut)

1. **Temat i dwa problemy** (`README.md`): A – klasyfikacja wyniku partii przed pierwszym ruchem,
   B – FPGrowth na pierwszych ruchach. Dane: ten sam wycinek Lichess co w projekcie 1 (zasady na to pozwalają).
2. **Wczytanie w Sparku** (`src/load_pgn.py`, `src/parse.py`): `newAPIHadoopFile` z separatorem
   `"\n\n[Event \""`, więc rekord = cała partia; parser z projektu 1; jawny schemat. Spark czyta PGN prosto
   z HDFS kontenera z projektu 1, po adresie IP kontenera, bez zmian w jego konfiguracji.
   Test `tests/test_load_spark.py` tnie plik na splity po 700 bajtów i sprawdza, że żadna partia nie ginie
   ani się nie dubluje.
3. **Czyszczenie z licznikami** (`czyszczenie.csv`): z 2 362 417 odczytanych partii zostaje 2 341 453
   (99,113%). Odpadają: boty 11 369, partie bez ruchów 7 115, partie korespondencyjne bez `TimeControl` 2 260,
   wynik `*` 220. Duplikatów, braków Elo, Elo spoza zakresu i braków ECO: 0. Reguły i różnice względem projektu 1:
   `docs/DANE.md`.
4. **Parquet partycjonowany po tempie** – lokalnie i kopia w HDFS (`czyszczenie.json`). Parsowanie
   i czyszczenie 5,5 GB trwało 83,5 s, zapis Parquet 7,7 s lokalnie i 4,2 s do HDFS. PGN parsujemy raz,
   dalej wszystko czyta Parquet.
5. **EDA** (`plots/full/`):
   - wyniki: białe 49,813%, remisy 3,708%, czarne 46,478% (`eda/podsumowanie.json`); remisów przybywa od
     ultrabulletu (1,493%) do klasyka (5,39%) (`eda/tempo.csv`),
   - korelacja wyniku białych z różnicą Elo: Pearson 0,1613, Spearman 0,1384; z samymi rankingami prawie zero
     (`eda/korelacje_*.csv`),
   - chi-kwadrat (wszystkie p < 0,001): najsilniejsza zależność wyniku od przedziału różnicy Elo
     (V Craméra 0,1142), słaba od tempa (0,0299) i grupy ECO (0,0142), prawie żadna od rodzaju partii
     (0,0041) (`eda/chi2.csv`),
   - **ciekawostka do problemu A:** wzór Elo przecenia faworyta. Przy średniej różnicy +423,8 białe
     zdobywają średnio 0,8287 pkt, a wzór daje 0,9198 (`eda/wynik_vs_roznica_elo.csv`, wykres
     `wynik_vs_roznica_elo.png`). Model ML ma więc z czym wygrać, nawet z samą różnicą rankingów.

## O co zapytać

1. **Zespół 2–3 osoby, a robię sam.** PDF projektu 2 podaje „Zespół: 2–3 osoby”. Czy praca jednoosobowa
   jest dopuszczalna i czy zmienia wymagania (np. zakres na 5.0)?
2. **Dwa problemy na 5.0.** Czy klasyfikacja wyniku (A) i FPGrowth na debiutach (B) to „odrębne cele
   i osobna ocena” w rozumieniu doprecyzowania zasad? W B planuję dodać element wyniku (`res:1-0`) do
   transakcji, żeby reguły mówiły o skuteczności debiutu – czy to nie zbliży B za bardzo do A?
3. **Podział na zbiór testowy.** W danych jest 589 960 różnych graczy na 2 341 453 partie
   (`eda/podsumowanie.json`), więc ci sami gracze trafią do zbioru uczącego i testowego. Cechy nie zawierają
   nicku, tylko rankingi. Czy losowy `randomSplit` z ziarnem wystarczy, czy woli Pani podział po graczach?
4. **Wycinek z jednego dnia.** Pierwsze 5,5 GB miesiąca to partie z jednego dnia: daty UTC od 2026.09.01
   do 2026.09.01 (`eda/podsumowanie.json`). Czy to wystarczy, czy lepiej dobrać losową próbkę z całego
   miesiąca (inny wycinek niż w projekcie 1)?
5. **Ile danych do uczenia.** Czy uczenie na losowej frakcji (zapisanej w `config.yaml`, np. kilkaset
   tysięcy partii) jest w porządku, jeśli w sprawozdaniu podam dokładną liczbę partii, a statystyki i FPM
   policzę na całości?
6. **Klasy niezrównoważone.** Remisy to 3,708% partii. Czy wystarczy raport F1 makro i macierzy pomyłek,
   czy oczekuje Pani ważenia klas, a wariant binarny („wygrana białych vs reszta”) do ROC AUC jest dobrym
   uzupełnieniem?
7. **Boty.** Partie z botami wykluczam (11 369 partii, `czyszczenie.csv`). Czy to rozsądne, czy lepiej
   zostawić je z cechą „gra bot”?
8. **Prezentacja.** PDF na 3.0 mówi, że prezentacja nie jest wymagana, a na 4.0 „Zaprezentuj działanie
   aplikacji”. Jaka forma i kiedy (termin oddania 14.01 / 21.01)?

## Co dalej (etap 2, do 17.12)

Problem A: pipeline cech (`StringIndexer`, `OneHotEncoder`, `VectorAssembler`, `StandardScaler`), baseline
(klasa większościowa, wzór Elo), trzy modele, `CrossValidator`/`TrainValidationSplit`, ocena per tempo.
Problem B: transakcje z pierwszych 6–8 półruchów, FPGrowth dla kilku progów, reguły z liftem. Zapis modeli,
reguł i metryk (Parquet/JSON) oraz do MongoDB (`p2_metrics`, `p2_rules`).
