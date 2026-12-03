"""pytest configuration: make ``code/`` importable and locate the independent reference implementation."""
from __future__ import annotations

import os
import sys

import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
CODE = os.path.dirname(HERE)
if CODE not in sys.path:
    sys.path.insert(0, CODE)

# The independently written reference implementation used during development (kou_imex_reference.py and
# kou_scheduled_jump.py) is looked for in this order: the folder named by the environment variable
# KOUSEJ_REFERENCE_DIR, if set; code/reference/ (where the repository keeps it); code/tests/reference/ (its earlier
# location, next to this file).  The first folder that holds both files is used, and test_reference_bitwise.py then
# compares every solver path against it with a 1e-12 relative tolerance; if no folder holds them, its four tests are
# skipped.
REFERENCE_FILES = ("kou_imex_reference.py", "kou_scheduled_jump.py")
REFERENCE_CANDIDATES = [d for d in (os.environ.get("KOUSEJ_REFERENCE_DIR"),
                                    os.path.join(CODE, "reference"),
                                    os.path.join(HERE, "reference")) if d]


def find_reference_dir() -> str | None:
    """The first folder of ``REFERENCE_CANDIDATES`` that holds both reference modules, else None."""
    for d in REFERENCE_CANDIDATES:
        if all(os.path.isfile(os.path.join(d, f)) for f in REFERENCE_FILES):
            return os.path.abspath(d)
    return None


REFERENCE_DIR = find_reference_dir()


@pytest.fixture(scope="session")
def reference_modules():
    """Import ``kou_imex_reference`` and ``kou_scheduled_jump`` or skip."""
    if REFERENCE_DIR is None:
        pytest.skip("reference implementation not found (looked in KOUSEJ_REFERENCE_DIR, code/reference/ and "
                    "code/tests/reference/)")
    if REFERENCE_DIR not in sys.path:
        sys.path.insert(0, REFERENCE_DIR)
    import kou_imex_reference as R  # noqa: E402
    import kou_scheduled_jump as RS  # noqa: E402

    return R, RS
