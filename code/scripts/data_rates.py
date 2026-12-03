"""data_rates.py -- risk-free rates and VIX.

Downloads
  * DoltHub rates.us_treasury, 2019-01-01 .. 2025-06-30 (all tenors)      -> data/raw/us_treasury.parquet
  * FRED DGS1MO (1-month constant-maturity Treasury, percent, daily)      -> data/raw/fred_DGS1MO.csv
  * FRED VIXCLS (CBOE VIX close, daily)                                   -> data/raw/fred_VIXCLS.csv
and derives a calendar-daily table data/derived/rates_daily.parquet with
  date, r_1m (decimal p.a., us_treasury 1_month forward-filled; FRED DGS1MO where the DoltHub
  value is missing), r_1m_source, r_3m, vix (forward-filled), is_trading_day.

Every download is recorded in data/raw/MANIFEST.json.  Run:  python code/scripts/data_rates.py
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _bootstrap import kd  # noqa: E402

START, END = "2019-01-01", "2025-06-30"
TENORS = ["1_month", "2_month", "3_month", "6_month", "1_year", "2_year", "3_year", "5_year",
          "7_year", "10_year", "20_year", "30_year"]


def download_treasury() -> pd.DataFrame:
    log: list[dict] = []
    cols = "`date`, " + ", ".join(f"`{c}`" for c in TENORS)
    rows = list(kd.dolt_keyset("rates", cols, "us_treasury", f"`date` BETWEEN '{START}' AND '{END}'",
                               ["date"], log=log))
    df = pd.DataFrame(rows)
    df["date"] = pd.to_datetime(df["date"])
    for c in TENORS:
        df[c] = pd.to_numeric(df[c], errors="coerce")  # percent, NULL -> NaN
    df = df.sort_values("date").drop_duplicates("date").reset_index(drop=True)
    out = kd.DATA_RAW / "us_treasury.parquet"
    df.to_parquet(out, index=False)
    logp = kd.DATA_RAW / "us_treasury_requests.jsonl"
    with open(logp, "w", encoding="utf-8") as f:
        for e in log:
            f.write(pd.Series(e).to_json() + "\n")
    kd.manifest_record(kd.rel(out), {
        "source": "DoltHub post-no-preference/rates, table us_treasury, branch master, SQL API",
        "url_template": kd.dolt_url("rates", "<SQL>"),
        "query": f"SELECT {cols} FROM us_treasury WHERE `date` BETWEEN '{START}' AND '{END}' "
                 f"ORDER BY `date` LIMIT 1000 (keyset pagination on date)",
        "n_requests": len(log), "requests_log": kd.rel(logp),
        "retrieved_utc": max(e["retrieved_utc"] for e in log),
        "rows": int(len(df)), "sha256": kd.sha256_file(out),
        "columns": ["date"] + TENORS, "units": "percent per annum (Treasury CMT yields); NULL -> NaN",
        "date_min": str(df["date"].min().date()), "date_max": str(df["date"].max().date()),
    })
    print(f"us_treasury: {len(df)} rows {df['date'].min().date()}..{df['date'].max().date()}, "
          f"{len(log)} requests; 1_month missing on {int(df['1_month'].isna().sum())} rows")
    return df


def download_fred() -> dict[str, pd.DataFrame]:
    out = {}
    for sid in ("DGS1MO", "VIXCLS"):
        dest = kd.DATA_RAW / f"fred_{sid}.csv"
        meta = kd.fred_csv(sid, dest)
        df = kd.read_fred_csv(dest, sid)
        kd.manifest_record(kd.rel(dest), {
            "source": f"FRED series {sid} (fredgraph.csv export, full history as served)",
            "url": meta["url"], "retrieved_utc": meta["retrieved_utc"], "rows": int(meta["rows"]),
            "sha256": meta["sha256"], "notes": "raw CSV as downloaded; missing values '.' or blank -> NaN",
            "date_min": str(df["date"].min().date()), "date_max": str(df["date"].max().date()),
        })
        print(f"FRED {sid}: {len(df)} rows {df['date'].min().date()}..{df['date'].max().date()}"
              f"{' (cached)' if meta['from_cache'] else ''}")
        out[sid] = df
    return out


def build_daily(tsy: pd.DataFrame, fred: dict[str, pd.DataFrame]) -> pd.DataFrame:
    days = pd.DataFrame({"date": pd.date_range(START, END, freq="D")})
    t = tsy[["date", "1_month", "3_month"]].rename(columns={"1_month": "tsy_1m", "3_month": "tsy_3m"})
    d = days.merge(t, on="date", how="left")
    d = d.merge(fred["DGS1MO"].rename(columns={"DGS1MO": "dgs1mo"}), on="date", how="left")
    d = d.merge(fred["VIXCLS"].rename(columns={"VIXCLS": "vix"}), on="date", how="left")
    # observed value on the day: DoltHub first, FRED where DoltHub is missing on a trading day
    src = np.where(d["tsy_1m"].notna(), "us_treasury", np.where(d["dgs1mo"].notna(), "fred_DGS1MO", None))
    r_obs = d["tsy_1m"].where(d["tsy_1m"].notna(), d["dgs1mo"])
    d["r_1m_obs"] = r_obs / 100.0
    d["r_1m_source_obs"] = src
    d["r_1m"] = d["r_1m_obs"].ffill()
    d["r_1m_source"] = pd.Series(src, index=d.index).ffill()
    d["r_1m_ffill"] = d["r_1m_obs"].isna()
    d["r_3m"] = (d["tsy_3m"] / 100.0).ffill()
    d["vix"] = d["vix"].ffill()
    d["is_trading_day"] = kd.is_trading_day(d["date"])
    d = d[["date", "r_1m", "r_1m_source", "r_1m_ffill", "r_3m", "vix", "is_trading_day"]]
    out = kd.DATA_DERIVED / "rates_daily.parquet"
    d.to_parquet(out, index=False)
    n_td = int(d["is_trading_day"].sum())
    n_td_missing = int((d["is_trading_day"] & d["r_1m_ffill"]).sum())
    print(f"rates_daily: {len(d)} calendar days, {n_td} trading days, 1-month rate forward-filled on "
          f"{n_td_missing} trading days; r_1m range {d['r_1m'].min():.4f}..{d['r_1m'].max():.4f}; "
          f"VIX range {d['vix'].min():.2f}..{d['vix'].max():.2f}")
    kd.write_json(kd.OUTPUT_DIR / "rates_summary.json", {
        "treasury_rows": int(len(tsy)), "calendar_days": int(len(d)), "trading_days": n_td,
        "trading_days_r1m_forward_filled": n_td_missing,
        "r_1m_min": float(d["r_1m"].min()), "r_1m_max": float(d["r_1m"].max()),
        "vix_min": float(d["vix"].min()), "vix_max": float(d["vix"].max()),
        "n_fred_fallback_days": int((d["r_1m_source"] == "fred_DGS1MO").sum()),
    })
    return d


def main() -> None:
    t0 = time.time()
    tsy = download_treasury()
    fred = download_fred()
    build_daily(tsy, fred)
    print(f"data_rates.py done in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
