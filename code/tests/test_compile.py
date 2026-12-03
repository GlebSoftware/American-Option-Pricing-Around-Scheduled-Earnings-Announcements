"""Every Python file of the code compiles with warnings turned into errors (an invalid escape sequence in a string,
for example, is a SyntaxWarning that would otherwise pass unnoticed).  compile() is called on the source text, so
cached bytecode cannot hide a file, as it can with compileall."""
from __future__ import annotations

import warnings
from pathlib import Path

import pytest

CODE = Path(__file__).resolve().parents[1]
FILES = sorted(p for p in CODE.rglob("*.py") if "__pycache__" not in p.parts and "reference" not in p.parts)


@pytest.mark.parametrize("path", FILES, ids=[p.relative_to(CODE).as_posix() for p in FILES])
def test_compiles_without_warnings(path):
    src = path.read_text(encoding="utf-8")
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        compile(src, str(path), "exec")
