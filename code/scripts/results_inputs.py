"""results_inputs.py -- sha256 record of the input files of the main-study pricer and of its analysis.

The specification freeze (output/spec_freeze.json, written by results_price.py --freeze) hashes code only.  This
script records the data inputs as well.

  --record   appends an amendment of kind 'input_hashes' (optional --reason / --diff texts) to
             output/spec_freeze.json with the sha256, size and
             last-write time (UTC) of every file results_price.py reads, of the files results_analysis.py reads in
             addition, and whether each file was last written before the freeze.  No code of the specification
             changes, so the spec hash (and the priced chunks stored under it) stay valid.  A record identical to the
             latest one is not appended again.
  --verify   compares the current files with the latest record and prints the result.  Run it before any re-run
             of results_price.py; results_analysis.py calls verify() itself and stores the outcome in
             output/results_summary.json (checks.input_hashes_vs_freeze_record).

Roles: 'pricing' = read by results_price.py to price; 'pricer checks' = read by results_price.py for checks only;
'analysis' = read by results_analysis.py; 'analysis checks' = read by results_analysis.py for a cross-check only.
A changed 'pricing' or 'analysis' file fails the verification; a changed check-only file is reported.

Run (from the paper folder): python code/scripts/results_inputs.py --record | --verify
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _bootstrap import kd  # noqa: E402

ROOT = kd.PAPER_DIR
F_FREEZE = kd.OUTPUT_DIR / "spec_freeze.json"
INPUTS = [
    (kd.DATA_DERIVED / "events.parquet", "pricing"),
    (kd.DATA_DERIVED / "sample_quotes.parquet", "pricing"),
    (kd.DATA_DERIVED / "atm_iv.parquet", "pricing"),
    (kd.DATA_DERIVED / "sample_expirations.parquet", "pricing"),
    (kd.DATA_RAW / "dividends.parquet", "pricing"),
    (kd.DATA_DERIVED / "event_laws.parquet", "pricer checks"),
    (kd.DATA_DERIVED / "results_priced.parquet", "analysis"),
    (kd.DATA_DERIVED / "results_events.parquet", "analysis"),
    (kd.DATA_DERIVED / "sample_weekly.parquet", "analysis"),
    (kd.DATA_DERIVED / "premium_events.parquet", "analysis"),
    (kd.OUTPUT_DIR / "estimation_firms.json", "analysis checks"),
    (kd.OUTPUT_DIR / "results_price_checks.json", "analysis checks"),
]
KIND = "input_hashes"


def utc() -> str:
    return dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def rel(p: Path) -> str:
    return p.resolve().relative_to(ROOT).as_posix()


def current(frozen_utc: str | None) -> dict:
    fz = dt.datetime.strptime(frozen_utc, "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=dt.timezone.utc) if frozen_utc else None
    out = {}
    for p, role in INPUTS:
        if not p.exists():
            out[rel(p)] = dict(role=role, exists=False)
            continue
        st = p.stat()
        mt = dt.datetime.fromtimestamp(st.st_mtime, dt.timezone.utc)
        out[rel(p)] = dict(role=role, exists=True, sha256=kd.sha256_file(p), bytes=int(st.st_size),
                           last_written_utc=mt.strftime("%Y-%m-%dT%H:%M:%SZ"),
                           written_before_freeze=(bool(mt < fz) if fz else None))
    return out


def load_freeze() -> dict:
    if not F_FREEZE.exists():
        raise SystemExit("output/spec_freeze.json does not exist")
    return json.loads(F_FREEZE.read_text(encoding="utf-8"))


def latest_record(fz: dict) -> dict | None:
    recs = [a for a in fz.get("amendments", []) if a.get("kind") == KIND]
    return recs[-1] if recs else None


def spec_hash_now() -> str:
    from results_price import spec_hash  # the pricer's own definition
    return spec_hash()


DEFAULT_REASON = "record the sha256 of the input files of the pricer and of the analysis (the freeze hashed code only)"
DEFAULT_DIFF = ("no file of the specification changed (spec hash unchanged); the inputs were hashed after the holdout run, "
                "and the last-write times show which files predate the freeze")


def record(reason: str = DEFAULT_REASON, diff_summary: str = DEFAULT_DIFF) -> dict:
    fz = load_freeze()
    cur = current(fz.get("frozen_utc"))
    last = latest_record(fz)
    if last and {k: v.get("sha256") for k, v in last["inputs"].items()} == {k: v.get("sha256") for k, v in cur.items()}:
        print(f"input hashes unchanged since the record of {last['time_utc']}; nothing appended")
        return last
    entry = dict(
        time_utc=utc(), kind=KIND,
        reason=reason, diff_summary=diff_summary, files={}, spec_hash=spec_hash_now(), inputs=cur)
    fz.setdefault("amendments", []).append(entry)
    kd.write_json(F_FREEZE, fz)
    for k, v in cur.items():
        print(f"  {k:48s} {v.get('role', ''):16s} {str(v.get('sha256', 'missing'))[:16]} "
              f"written {v.get("last_written_utc", "-")} before freeze: {v.get("written_before_freeze")}")
    print(f"amendment '{KIND}' appended to {F_FREEZE.name}")
    return entry


def verify() -> dict:
    """Compare the current input files with the latest input-hash record of spec_freeze.json."""
    try:
        fz = load_freeze()
    except SystemExit as exc:
        return dict(verdict="no freeze file", detail=str(exc))
    last = latest_record(fz)
    if last is None:
        return dict(verdict="no record", detail="spec_freeze.json has no input_hashes amendment")
    cur = current(fz.get("frozen_utc"))
    changed, changed_checks = [], []
    for k, v in last["inputs"].items():
        c = cur.get(k, {})
        if c.get("sha256") != v.get("sha256"):
            (changed_checks if "checks" in v.get("role", "") else changed).append(k)
    return dict(record_time_utc=last["time_utc"], files=len(last["inputs"]), changed=changed,
                changed_check_only=changed_checks, verdict="pass" if not changed else "fail")


def main() -> None:
    ap = argparse.ArgumentParser()
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--record", action="store_true")
    g.add_argument("--verify", action="store_true")
    ap.add_argument("--reason", default=DEFAULT_REASON, help="reason stored with --record")
    ap.add_argument("--diff", default=DEFAULT_DIFF, help="diff summary stored with --record")
    a = ap.parse_args()
    if a.record:
        record(a.reason, a.diff)
    else:
        v = verify()
        print(json.dumps(v, indent=2))
        if v.get("verdict") == "fail":
            raise SystemExit(1)


if __name__ == "__main__":
    main()
