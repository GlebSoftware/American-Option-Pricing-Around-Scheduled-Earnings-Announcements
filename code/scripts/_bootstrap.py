"""Import shim shared by the scripts in code/scripts/.

Adds ``code/`` to sys.path, exposes the data-layer module ``kousej.data`` as ``kd`` and creates the data, table,
figure and output folders of the paper folder if they are missing (``kd.ensure_dirs()``).
"""
from __future__ import annotations

import sys
from pathlib import Path

CODE_DIR = Path(__file__).resolve().parents[1]
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

import kousej.data as kd  # noqa: E402

kd.ensure_dirs()

__all__ = ["kd", "CODE_DIR"]
