# Dane, wczytanie i czyszczenie

Liczby (ile partii odpadło z jakiego powodu) są tylko w plikach `wyniki/{tryb}/czyszczenie.csv`
i `czyszczenie.json`. Ten opis podaje reguły, nie wyniki.

## Źródło

Lichess Open Database, https://database.lichess.org/ , plik `lichess_db_standard_rated_2026-09.pgn.zst`
(licencja CC0). Bierzemy ten sam wycinek co w projekcie 1: początek miesiąca, ucięty na granicy partii
po przekroczeniu 5 500 000 000 bajtów PGN. Wycinek obejmuje partie z początku września, a nie losową
próbkę całego miesiąca.

Wejście Sparka to 8 części w HDFS (`/user/chess/raw/lichess_2026-09/part-000.pgn … part-007.pgn`),
przygotowanych w projekcie 1. Tryb `--probka` czyta 50 MB z `/user/chess/raw/lichess_2026-09.sample.pgn`.

## Wczytanie (rekord = partia)

1. `sc.newAPIHadoopFile` z `TextInputFormat` i separatorem rekordów `"\n\n[Event \""`
   (`src/load_pgn.py`). Każdy rekord to jedna partia: nagłówki i ruchy.
2. Separator wypada z rekordu, więc `restore_event` dokleja z powrotem `[Event "` (`src/parse.py`).
3. Rekord parsują funkcje z projektu 1: `iter_games`, `parse_movetext`, `parse_time_control`,
   `tempo_class` (`src/pgn.py`). To kopia pliku z projektu 1 bez żadnej zmiany; test
   `tests/test_pgn_copy.py` sprawdza, że jest identyczna z oryginałem. Kopia zamiast importu, bo
   wykonawcy Sparka muszą zaimportować moduł z katalogu tego repo, a projekt 1 nie jest pakietem.
4. `spark.createDataFrame(rdd, GAME_SCHEMA)`: jawny schemat (20 kolumn, typy w `src/parse.py`).

Parser niczego nie odrzuca. Wartość, której nie da się odczytać (np. Elo `"?"`, `TimeControl "-"`),
zostaje jako NULL, a decyzja należy do czyszczenia. Dzięki temu każdy powód ma licznik.

Zapisujemy tylko pierwsze 16 półruchów (`input.max_plies`) zamiast całego zapisu partii: problem B
potrzebuje 6–8 pierwszych półruchów, a pełny zapis z zegarami zajmowałby kilka razy więcej miejsca.
Liczba wszystkich półruchów (`n_plies`) zostaje jako osobna kolumna do opisu danych.

## Czyszczenie

Reguły sprawdzane są po kolei (`src/clean.py`). Partia łamiąca kilka reguł liczy się przy pierwszej,
więc liczniki sumują się do liczby wszystkich partii (pilnuje tego test).

| Kolejność | Powód | Reguła | Skąd |
|---|---|---|---|
| 1 | `brak_id` | brak ID w nagłówku `Site` | nowe |
| 2 | `duplikat` | to samo ID partii drugi raz (`dropDuplicates`) | nowe |
| 3 | `wynik` | `Result` inny niż `1-0`, `0-1`, `1/2-1/2` (np. `*`) | projekt 1 |
| 4 | `elo_brak` | brak `WhiteElo`/`BlackElo` albo nie jest liczbą | projekt 1 |
| 5 | `elo_zakres` | Elo poza `[elo_min, elo_max]` z `config.yaml` | nowe |
| 6 | `tempo_brak` | brak `TimeControl` albo `-` (partie korespondencyjne) | projekt 1 |
| 7 | `tempo_zerowe` | czas bazowy + inkrement ≤ 0 | nowe |
| 8 | `bot` | `WhiteTitle` albo `BlackTitle` równe `BOT` | nowe |
| 9 | `za_malo_ruchow` | mniej niż `min_plies` półruchów | nowe |
| 10 | `eco_brak` | brak `ECO` albo `?` | nowe |

Różnice względem projektu 1 i powody:

- **Duplikaty i brak ID.** W projekcie 1 każda partia była liczona osobno w MapReduce i duplikatów nikt
  nie szukał. Tu partie są wierszami tabeli do uczenia, a powtórzona partia mogłaby trafić jednocześnie do
  zbioru uczącego i testowego.
- **Zakres Elo.** Ranking na Lichess nie spada poniżej 400. Reguła łapie błędy danych; jeśli licznik
  wynosi zero, to znaczy, że takich błędów w wycinku nie ma.
- **Tempo zerowe.** Ujemnych czasów nie da się zapisać w `TimeControl` (wyrażenie regularne z projektu 1
  przyjmuje tylko cyfry), więc reguła sprawdza jedyny inny błędny przypadek: `0+0`.
- **Boty.** Partia z botem to nie partia dwóch ludzi: bot gra z inną siłą niż sugeruje jego ranking i nie
  męczy się w czasówce. Odrzucamy całą partię, gdy gra w niej choć jeden bot. Inne tytuły (GM, FM, …)
  zostają.
- **Partie bez ruchów.** Partia przerwana przed pierwszym ruchem obu stron ma wynik, ale nie została
  rozegrana (zwykle `Termination "Abandoned"`). Nie wnosi nic do przewidywania wyniku gry ani do wzorców
  debiutowych. Reguła patrzy na liczbę półruchów, nie na `Termination`.
- **Brak ECO.** Kod ECO to jedna z cech problemu A i podstawa problemu B.

## Kolumny pochodne

Liczone w Sparku po czyszczeniu (`add_derived`):

| Kolumna | Definicja |
|---|---|
| `elo_diff` | `white_elo − black_elo` |
| `elo_mean` | średnia z dwóch rankingów |
| `eco_group` | pierwsza litera ECO (A–E) |
| `opening_family` | nazwa debiutu przed dwukropkiem, np. `Sicilian Defense` |
| `event_kind` | `arena` (turniej arena), `swiss` albo `zwykla` (pojedyncza partia) |
| `white_score` | 1 / 0,5 / 0 – wynik białych; to cel, nie cecha |

`termination`, `n_plies`, `has_eval` i zapis ruchów znane są dopiero po partii. Służą do opisu danych
i problemu B, nigdy jako cechy problemu A.
