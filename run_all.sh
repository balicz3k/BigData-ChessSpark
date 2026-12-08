#!/usr/bin/env bash
# Cały projekt 2 jednym poleceniem: PGN w HDFS -> Spark -> Parquet -> EDA -> problem A i B
# -> MongoDB -> kontrola zapisanych modeli -> wykresy i tabele do sprawozdania.
#
#   ./run_all.sh            pełne dane 5,5 GB (ok. 45–60 min, głównie strojenie modeli)
#   ./run_all.sh --probka   próbka 50 MB (ok. 8 min), wyniki w wyniki/probka/
#
# Potrzebne: kontenery partie-hadoop i partie-mongo z projektu 1 (katalog ../ChessAnalyzer,
# tam też .env z hasłem do MongoDB), Python 3.12, Java 11.
# Log całego przebiegu: wyniki/logi/run_all_<tryb>.txt
set -euo pipefail
cd "$(dirname "$0")"

TRYB=full
ARG=()
for arg in "$@"; do
  case $arg in
    --probka) TRYB=probka; ARG=(--probka) ;;
    *) echo "Nieznana opcja: $arg (dozwolone: --probka)" >&2; exit 1 ;;
  esac
done

PY=.venv/bin/python
mkdir -p wyniki/logi
LOG=wyniki/logi/run_all_$TRYB.txt
exec > >(tee "$LOG") 2>&1   # wszystko, co niżej, idzie też do logu
START=$SECONDS
krok() { echo; echo "=== [$(date '+%H:%M:%S')] $* ==="; }
uruchom() { $PY -m "$@" "${ARG[@]}" 2> >(grep -vE 'WARN|setLogLevel' >&2); }

krok "0. Środowisko"
if [[ ! -x $PY ]]; then
  python3.12 -m venv .venv
  $PY -m pip install -q -r requirements.txt
fi
$PY --version
for usluga in partie-hadoop partie-mongo; do
  echo "$usluga: $(docker inspect -f '{{.State.Health.Status}}' $usluga)"
done

krok "1. Testy"
$PY -m pytest -q

krok "2. PGN z HDFS -> czyszczenie -> Parquet (lokalnie i w HDFS)"
uruchom src.prepare

krok "3. Statystyki, korelacje, wykresy EDA"
uruchom src.describe
uruchom src.dependencies
uruchom src.eda_plots

krok "4. Problem A: podział danych i punkty odniesienia"
uruchom src.a_dataset
uruchom src.a_baselines

krok "5. Problem A: modele bez strojenia, strojenie (CrossValidator), kontrola podziału po graczach"
uruchom src.a_train --krok bez_strojenia
uruchom src.a_train --krok strojenie
uruchom src.a_train --krok gracze

krok "6. Problem A: ocena na zbiorze testowym"
uruchom src.a_evaluate

krok "7. Problem B: FPGrowth, reguły, PrefixSpan"
uruchom src.b_fpm

krok "8. MongoDB (p2_metrics, p2_rules), zapis dwa razy bez dublowania"
uruchom src.mongo_store

krok "9. Ponowne wczytanie zapisanych modeli i reguł"
uruchom src.evaluate_saved

krok "10. Wykresy A i B"
uruchom src.ab_plots

if [[ $TRYB == full ]]; then
  krok "11. Tabele i liczby do sprawozdania"
  $PY sprawozdanie_latex/generuj.py
fi

echo
echo "Gotowe w $(( (SECONDS - START) / 60 )) min $(( (SECONDS - START) % 60 )) s. Log: $LOG"
