#!/usr/bin/env python
r"""Write output/verification_env.json: the machine and software of the verification runs, and the
run time of the two verification scripts in --fast mode.

Records
  python, packages      the interpreter's version and the versions of numpy, scipy and matplotlib, each
                        with the modification time of its dist-info folder (the time it was installed)
  os                    platform.system(), platform.release(), platform.version()
  logical_processors    os.cpu_count()
  memory_GiB            total physical memory in units of 2**30 bytes
  fast                  verify_core.py --fast and then verify_scheduled.py --fast, run in that order with
                        this interpreter in a temporary copy of code/, so that no table, figure or output
                        file of the paper folder is touched: for each script the mode line and the
                        'total runtime' line of its own log, and the wall clock measured around it

The full runs record python and numpy in output/verification_log.txt; verif_macros.py checks that this
file agrees with the log before it quotes the other entries, and warns if a package was installed after
the runs.  The fast timings are measured on whatever else the machine is doing at the time.

Usage (from the paper folder):  python code/scripts/verif_env.py
"""
from __future__ import annotations

import datetime as dt
import json
import os
import platform
import re
import shutil
import subprocess
import sys
import tempfile
import time
from importlib import metadata
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
CODE = ROOT / "code"
TARGET = ROOT / "output" / "verification_env.json"
PACKAGES = ("numpy", "scipy", "matplotlib")
FAST_SCRIPTS = (("verify_core.py", "verification_core_log.txt"),
                ("verify_scheduled.py", "verification_scheduled_log.txt"))


def iso(ts: float) -> str:
    return dt.datetime.fromtimestamp(ts).astimezone().isoformat(timespec="seconds")


def package_record(name: str) -> dict:
    dist = metadata.distribution(name)
    rec = {"version": dist.version, "installed": None}
    path = getattr(dist, "_path", None)            # the dist-info folder of a regular installation
    if path is not None and Path(path).exists():
        rec["installed"] = iso(Path(path).stat().st_mtime)
    return rec


def memory_gib() -> float:
    if sys.platform == "win32":
        import ctypes

        class MemoryStatusEx(ctypes.Structure):
            _fields_ = [("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong),
                        ("ullTotalPhys", ctypes.c_ulonglong), ("ullAvailPhys", ctypes.c_ulonglong),
                        ("ullTotalPageFile", ctypes.c_ulonglong), ("ullAvailPageFile", ctypes.c_ulonglong),
                        ("ullTotalVirtual", ctypes.c_ulonglong), ("ullAvailVirtual", ctypes.c_ulonglong),
                        ("ullAvailExtendedVirtual", ctypes.c_ulonglong)]

        st = MemoryStatusEx()
        st.dwLength = ctypes.sizeof(MemoryStatusEx)
        if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(st)):
            raise OSError("GlobalMemoryStatusEx failed")
        total = st.ullTotalPhys
    else:
        total = os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES")
    return total / 2.0 ** 30


def time_fast() -> dict:
    """Run both verification scripts with --fast in a temporary copy of code/ and read their logs."""
    out: dict = {}
    env = dict(os.environ, PYTHONIOENCODING="utf-8")
    with tempfile.TemporaryDirectory(prefix="verif_fast_") as tmp:
        tmp = Path(tmp)
        shutil.copytree(CODE, tmp / "code", ignore=shutil.ignore_patterns("__pycache__", "*.pyc", "tests"))
        for script, logname in FAST_SCRIPTS:
            t0 = time.perf_counter()
            proc = subprocess.run([sys.executable, str(tmp / "code" / "scripts" / script), "--fast"], cwd=tmp,
                                  env=env, capture_output=True, text=True, encoding="utf-8", errors="replace")
            wall = time.perf_counter() - t0
            if proc.returncode != 0:
                tail = "\n".join((proc.stdout + proc.stderr).splitlines()[-30:])
                raise SystemExit(f"verif_env.py: {script} --fast failed (exit {proc.returncode}):\n{tail}")
            log = (tmp / "output" / logname).read_text(encoding="utf-8")
            head = log.splitlines()[0]
            m_head = re.match(re.escape(script) + r" -- (\w+) run; numpy ([\w.]+), python ([\w.]+); workers=(\d+)", head)
            m_tot = re.search(r"total runtime ([\d.]+) s", log)
            if m_head is None or m_tot is None or m_head.group(1) != "FAST":
                raise SystemExit(f"verif_env.py: unexpected log of {script} --fast: {head!r}")
            out[script] = {"mode": m_head.group(1).lower(), "numpy": m_head.group(2), "python": m_head.group(3),
                           "workers": int(m_head.group(4)), "total_runtime_s": float(m_tot.group(1)),
                           "wall_s": round(wall, 1), "log_first_line": head}
            print(f"verif_env.py: {script} --fast: total runtime {m_tot.group(1)} s (wall {wall:.1f} s)")
    return out


def main() -> int:
    rec = {
        "recorded": iso(time.time()),
        "python": platform.python_version(),
        "executable": Path(sys.executable).name,   # the file name only: no local path in the record
        "packages": {p: package_record(p) for p in PACKAGES},
        "os": {"system": platform.system(), "release": platform.release(), "version": platform.version()},
        "logical_processors": os.cpu_count(),
        "memory_GiB": round(memory_gib(), 3),
    }
    rec["fast"] = time_fast()
    TARGET.write_text(json.dumps(rec, indent=1) + "\n", encoding="utf-8", newline="\n")
    print(f"verif_env.py: wrote {TARGET.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
