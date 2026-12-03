"""exante_stamp.py -- when was the ex-ante table of Appendix E first written, and which versions did it replace?

recent_price.py rewrites tables/exante_forecasts.tex, and the 'written' time stamp of output/exante_hash.txt, on every
run, even when the table comes out byte for byte the same.  The ex-ante claim of Appendix E rests on the first time
the current content of the table existed, not on the latest re-run.  This script reads every recorded write of the
table, finds the first and the latest time at which the current table hash (SHA-256 of tables/exante_forecasts.tex)
was written and the number of later re-runs that reproduced it, and lists the superseded versions of the table.  It
writes the macros that Appendix E prints (tables/exante_stamp_macros.tex, prefix \\ExAnte) and output/exante_stamp.json.
It changes no forecast and runs no pricing.

Records of a write (each a time stamp and a table hash):
  * output/recent_price_log.txt: the console output of the runs of recent_price.py, appended run after run; each run
    ends with a line 'EEP {...} | exante {..., 'stamp': ..., 'sha256_table': ...}';
  * output/exante_hash.txt: the stamp and the hash of the latest run;
  * output/recent_results.json: the same pair for the latest run;
  * output/exante_stamp.json: the records found by earlier runs of this script (so that no record is lost when a log
    is rotated).
A superseded version of the table is archived by --archive (before a run of recent_price.py that is expected to change
the table, i.e. after a recorded amendment) under output/exante_superseded/<first 12 hex digits of its hash>/ with its
file of priced quotes, so that its hash stays checkable; for an archived version the script also counts the priced
events whose listed expiration ends before the announcement (the error corrected by the amendment of 15 October 2026).

Checks (the script stops if one fails): the current table hash equals the one in output/exante_hash.txt; the first
write of the current table precedes the earliest scheduled announcement of the table (00:00 UTC of its date); every
archived file has the hash of its folder name.

Run (from the paper folder): python code/scripts/exante_stamp.py [--archive]
"""
from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import re
import shutil
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
TAB, OUT, DER, RAW = ROOT / "tables", ROOT / "output", ROOT / "data" / "derived", ROOT / "data" / "raw"
F_TABLE = TAB / "exante_forecasts.tex"
F_QUOTES = DER / "exante_forecasts.parquet"
F_LOG = OUT / "recent_price_log.txt"
F_HASH = OUT / "exante_hash.txt"
F_RESULTS = OUT / "recent_results.json"
F_JSON = OUT / "exante_stamp.json"
F_MACROS = TAB / "exante_stamp_macros.tex"
F_EVENTS = RAW / "recent_upcoming_events.csv"
ARCHIVE = OUT / "exante_superseded"
HEADER = "% Written by code/scripts/exante_stamp.py -- do not edit by hand."


def sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def ts(s: str) -> pd.Timestamp:
    t = pd.Timestamp(s)
    return t.tz_localize("UTC") if t.tzinfo is None else t.tz_convert("UTC")


def records() -> list[dict]:
    """Every recorded (stamp, hash) pair of a table write, de-duplicated, in time order."""
    rec = []
    pat = re.compile(r"exante \{.*?'stamp': '([^']+)', 'sha256_table': '([0-9a-f]{64})'")
    if F_LOG.exists():
        for line in F_LOG.read_text(encoding="utf-8", errors="replace").splitlines():
            m = pat.search(line)
            if m:
                rec.append(dict(stamp=m.group(1), sha256=m.group(2), source=F_LOG.name))
    if F_HASH.exists():
        txt = F_HASH.read_text(encoding="utf-8")
        m = re.search(r"# written (\S+)", txt)
        h = re.search(r"^([0-9a-f]{64})\s+tables/exante_forecasts\.tex", txt, re.M)
        if m and h:
            rec.append(dict(stamp=m.group(1), sha256=h.group(1), source=F_HASH.name))
    if F_RESULTS.exists():
        x = json.loads(F_RESULTS.read_text(encoding="utf-8")).get("exante", {})
        if x.get("stamp") and x.get("sha256_table"):
            rec.append(dict(stamp=x["stamp"], sha256=x["sha256_table"], source=F_RESULTS.name))
    if F_JSON.exists():
        for r in json.loads(F_JSON.read_text(encoding="utf-8")).get("records", []):
            # a stored record lists its sources joined by ", "; split them so that a re-run adds no duplicate
            for src in str(r.get("source") or F_JSON.name).split(", "):
                rec.append(dict(stamp=r["stamp"], sha256=r["sha256"], source=src))
    seen, out = {}, []
    for r in sorted(rec, key=lambda r: ts(r["stamp"])):
        k = (ts(r["stamp"]).isoformat(), r["sha256"])
        if k in seen:
            if r["source"] not in seen[k]["sources"]:
                seen[k]["sources"].append(r["source"])
            continue
        seen[k] = dict(stamp=ts(r["stamp"]).isoformat(), sha256=r["sha256"], sources=[r["source"]])
        out.append(seen[k])
    for r in out:
        r["source"] = ", ".join(r.pop("sources"))
    return out


def parse_table(path: Path) -> dict:
    """Rows of an ex-ante table: priced events, unpriced events, and priced events whose listed expiration (column
    Exp./DTE) does not contain the announcement (expiration >= event date for 'B', > event date otherwise)."""
    n_priced = n_unpriced = n_before = 0
    names_before = []
    for line in path.read_text(encoding="utf-8").splitlines():
        cells = [c.strip() for c in line.rstrip("\\ ").split("&")]
        if len(cells) < 3 or not re.fullmatch(r"[A-Z.]+", cells[0]):
            continue
        if "no two usable expirations" in line or "\\multicolumn" in line:
            n_unpriced += 1
            continue
        ev = re.match(r"(\d\d)-(\d\d)\s*(\S*)", cells[1])
        ex = re.match(r"(\d\d)-(\d\d)/", cells[3]) if len(cells) > 3 else None
        if not (ev and ex):
            continue
        n_priced += 1
        e, x = (int(ev.group(1)), int(ev.group(2))), (int(ex.group(1)), int(ex.group(2)))
        contains = x >= e if ev.group(3) == "B" else x > e
        if not contains:
            n_before += 1
            names_before.append(cells[0])
    return dict(n_priced=n_priced, n_unpriced=n_unpriced, n_priced_exp_before_event=n_before,
                symbols_exp_before_event=names_before)


def archive() -> Path | None:
    """Copy the current table and its priced-quote file to output/exante_superseded/<hash12>/ (once)."""
    if not F_TABLE.exists():
        return None
    h = sha(F_TABLE)
    d = ARCHIVE / h[:12]
    d.mkdir(parents=True, exist_ok=True)
    for f in (F_TABLE, F_QUOTES):
        if f.exists() and not (d / f.name).exists():
            shutil.copy2(f, d / f.name)
    (d / "README.txt").write_text(
        f"Superseded version of the ex-ante table of Appendix E, archived by code/scripts/exante_stamp.py --archive.\n"
        f"sha256 {h}  {F_TABLE.name}\n"
        + (f"sha256 {sha(d / F_QUOTES.name)}  {F_QUOTES.name}\n" if (d / F_QUOTES.name).exists() else ""),
        encoding="utf-8")
    return d


def fmt_time(t: pd.Timestamp) -> str:
    return f"{t.day} {t:%B %Y}, {t:%H:%M}~UTC"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--archive", action="store_true", help="archive the current table before it is replaced")
    args = ap.parse_args()
    if args.archive:
        d = archive()
        print(f"archived the current ex-ante table to {d.relative_to(ROOT).as_posix() if d else None}")
    cur = sha(F_TABLE)
    txt = F_HASH.read_text(encoding="utf-8")
    h = re.search(r"^([0-9a-f]{64})\s+tables/exante_forecasts\.tex", txt, re.M)
    if not h or h.group(1) != cur:
        raise SystemExit("check failed: the table hash differs from output/exante_hash.txt")
    rec = records()
    mine = [r for r in rec if r["sha256"] == cur]
    if not mine:
        raise SystemExit("check failed: no recorded write of the current table")
    first, last = ts(mine[0]["stamp"]), ts(mine[-1]["stamp"])
    ev = pd.read_csv(F_EVENTS, parse_dates=["event_date"])
    first_event = pd.Timestamp(ev.event_date.min()).tz_localize("UTC")
    if not first < first_event:
        raise SystemExit(f"check failed: first write {first} does not precede the first announcement {first_event}")
    cur_tab = parse_table(F_TABLE)
    # superseded versions: other hashes, in order of their first write
    prev = []
    for hsh in dict.fromkeys(r["sha256"] for r in rec if r["sha256"] != cur):
        rs = [r for r in rec if r["sha256"] == hsh]
        o = dict(sha256=hsh, first_written=rs[0]["stamp"], last_written=rs[-1]["stamp"], n_writes=len(rs))
        d = ARCHIVE / hsh[:12]
        if (d / F_TABLE.name).exists():
            if sha(d / F_TABLE.name) != hsh:
                raise SystemExit(f"check failed: archived table {d} does not have the hash of its folder")
            o.update(archived=(d / F_TABLE.name).relative_to(ROOT).as_posix(), **parse_table(d / F_TABLE.name))
        prev.append(o)
    out = dict(generated_utc=dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
               current=dict(sha256=cur, first_written=first.isoformat(), last_written=last.isoformat(),
                            n_writes=len(mine), n_later_identical=len(mine) - 1, **cur_tab),
               first_announcement=str(first_event.date()), superseded=prev, records=rec)
    OUT.mkdir(exist_ok=True)
    F_JSON.write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8")
    words = {0: "no", 1: "one", 2: "two", 3: "three", 4: "four", 5: "five", 6: "six", 7: "seven", 8: "eight",
             9: "nine"}
    M = {"ExAnteFirstWritten": fmt_time(first), "ExAnteLastWritten": fmt_time(last),
         "ExAnteHash": cur[:16], "ExAnteNlater": str(len(mine) - 1), "ExAnteNlaterWord": words.get(len(mine) - 1,
                                                                                                 str(len(mine) - 1)),
         "ExAnteNpriced": str(cur_tab["n_priced"]), "ExAnteNunpriced": str(cur_tab["n_unpriced"]),
         "ExAnteNexpBefore": str(cur_tab["n_priced_exp_before_event"]),
         "ExAnteFirstEvent": f"{first_event.day} {first_event:%B %Y}"}
    nl = len(mine) - 1
    M["ExAnteLaterText"] = ("" if nl == 0 else
                            f"A later run of the script, on {fmt_time(last)}, reproduced the identical table." if nl == 1
                            else f"{words.get(nl, str(nl)).capitalize()} later runs of the script, the last on "
                                 f"{fmt_time(last)}, reproduced the identical table.")
    if prev:
        p = prev[0]
        M.update({"ExAntePrevHash": p["sha256"][:16], "ExAntePrevFirstWritten": fmt_time(ts(p["first_written"])),
                  "ExAntePrevNpriced": str(p.get("n_priced", "--")),
                  "ExAntePrevNexpBefore": str(p.get("n_priced_exp_before_event", "--")),
                  "ExAntePrevNunpriced": str(p.get("n_unpriced", "--")),
                  "ExAntePrevArchive": "\\texttt{" + p.get("archived", "--").replace("_", "\\_") + "}"})
    L = [HEADER + "  Loaded by sections/E_exante.tex."]
    L += [f"\\providecommand{{\\{k}}}{{{v}}}" for k, v in M.items()]
    F_MACROS.write_text("\n".join(L) + "\n", encoding="utf-8")
    print(json.dumps(dict(current=out["current"], superseded=[{k: v for k, v in p.items() if k != "records"}
                                                                for p in prev]), indent=1))
    return None


if __name__ == "__main__":
    sys.exit(main())
