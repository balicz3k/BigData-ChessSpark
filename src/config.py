"""Wczytanie config.yaml i zamiana ścieżek na bezwzględne.

Tryb ``full`` to pełne 5,5 GB, tryb ``probka`` to 50 MB do szybkich prób.
W ścieżkach z config.yaml napis ``{tryb}`` zamienia się na nazwę trybu.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent.parent
TRYBY = ("full", "probka")


def load_config(tryb: str = "full", path: Path | None = None) -> dict:
    if tryb not in TRYBY:
        raise ValueError(f"nieznany tryb {tryb!r}, dozwolone: {TRYBY}")
    with open(path or ROOT / "config.yaml", encoding="utf-8") as fh:
        cfg = yaml.safe_load(fh)
    cfg["tryb"] = tryb
    return cfg


def resolve(cfg: dict, value: str) -> Path:
    """Ścieżka z config.yaml -> ścieżka bezwzględna (względem katalogu repo)."""
    path = Path(value.format(tryb=cfg["tryb"]))
    return path if path.is_absolute() else (ROOT / path).resolve()


def tryb_parser(description: str) -> argparse.ArgumentParser:
    """Wspólny parser argumentów skryptów: ``--probka`` przełącza na małą próbkę."""
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--probka", action="store_true", help="próbka 50 MB zamiast pełnych danych")
    return parser
