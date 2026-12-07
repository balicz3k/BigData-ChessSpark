"""src/pgn.py to kopia parsera z projektu 1 bez zmian. Test pilnuje, żeby się nie rozjechały."""

from __future__ import annotations

import pytest

from src.config import ROOT, load_config, resolve

ORIGINAL = resolve(load_config(), load_config()["project1_dir"]) / "src" / "pgn.py"


@pytest.mark.skipif(not ORIGINAL.is_file(), reason="brak projektu 1 obok tego repo")
def test_pgn_py_jest_identyczny_z_projektem_1():
    assert (ROOT / "src" / "pgn.py").read_bytes() == ORIGINAL.read_bytes()
