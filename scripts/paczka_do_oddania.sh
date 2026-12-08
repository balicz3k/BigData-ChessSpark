#!/usr/bin/env bash
# Składa katalog do_oddania/: kod bez danych (zip), PDF sprawozdania i prezentacji,
# instrukcję pobrania danych. Kod bierze z ostatniego commita (git archive), więc w zipie
# nie ma danych, modeli, plików lokalnych ani notatek z konsultacji.
#
# Uruchomienie z katalogu projektu:  ./scripts/paczka_do_oddania.sh
set -euo pipefail
cd "$(dirname "$0")/.."

OUT=do_oddania
ZIP="$OUT/ChessSpark_kod.zip"
rm -rf "$OUT" && mkdir -p "$OUT"

# 1. PDF-y (kompilacja od zera, żeby liczby były zgodne z wyniki/full)
.venv/bin/python sprawozdanie_latex/generuj.py
(cd sprawozdanie_latex && latexmk -pdf -interaction=nonstopmode -halt-on-error sprawozdanie.tex > /dev/null)
(cd prezentacja && latexmk -pdf -interaction=nonstopmode -halt-on-error prezentacja.tex > /dev/null)
cp sprawozdanie_latex/sprawozdanie.pdf "$OUT/Balicki_148889_sprawozdanie.pdf"
cp prezentacja/prezentacja.pdf "$OUT/Balicki_148889_prezentacja.pdf"

# 2. Kod z ostatniego commita, bez notatek z konsultacji
git archive --format=zip --prefix=ChessSpark/ -o "$ZIP" HEAD
zip -q -d "$ZIP" "ChessSpark/docs/KONSULTACJA_*" > /dev/null || true

# 3. Instrukcja pobrania danych
cp docs/DANE.md "$OUT/INSTRUKCJA_DANYCH.md"

echo "Gotowe: $OUT/"
ls -la "$OUT"
echo "Pliki w zipie: $(unzip -l "$ZIP" | tail -1)"
echo "Notatki z konsultacji w zipie (ma być 0): $(unzip -l "$ZIP" | grep -c KONSULTACJA || true)"
