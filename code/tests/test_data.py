"""Tests of the data layer (kousej/data.py): calendar, expiration flags, Black-Scholes inversion,
SQL helpers, the location of the options database.  Run (from the paper folder):  python -m pytest code/tests -q
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

CODE_DIR = Path(__file__).resolve().parents[1]
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))
import kousej.data as kd  # noqa: E402


def test_nyse_calendar_known_days():
    assert not kd.is_trading_day(["2022-04-15"])[0]          # Good Friday
    assert not kd.is_trading_day(["2025-01-09"])[0]          # Carter day of mourning
    assert not kd.is_trading_day(["2023-06-19"])[0]          # Juneteenth
    assert not kd.is_trading_day(["2021-12-24"])[0]          # Christmas observed
    assert kd.is_trading_day(["2021-12-31"])[0]              # New Year 2022 fell on Saturday: no observance
    assert kd.is_trading_day(["2024-07-17"])[0]
    assert not kd.is_trading_day(["2024-07-13"])[0]          # Saturday
    td = kd.nyse_trading_days("2024-01-01", "2024-12-31")
    assert len(td) == 252


def test_previous_and_next_trading_day():
    prev = kd.previous_trading_day(["2019-05-11", "2020-01-20", "2022-04-15"])
    assert [str(d.date()) for d in prev] == ["2019-05-10", "2020-01-17", "2022-04-14"]
    nxt = kd.next_trading_day(["2022-04-14", "2025-01-08"])
    assert [str(d.date()) for d in nxt] == ["2022-04-18", "2025-01-10"]


def test_monthly_expiration_flag():
    flags = kd.is_monthly_expiration(["2024-03-15", "2024-03-01", "2022-04-14", "2022-04-15", "2019-04-18",
                                      "2025-04-17", "2024-02-16", "2024-02-23"])
    assert flags.tolist() == [True, False, True, False, True, True, True, False]
    assert kd.third_friday(2024, 3) == pd.Timestamp("2024-03-15")
    assert kd.third_friday(2025, 4) == pd.Timestamp("2025-04-18")


def test_bs_inversion_roundtrip():
    rng = np.random.default_rng(0)
    n = 500
    S = 100.0
    K = S * np.exp(rng.uniform(-0.3, 0.3, n))
    T = rng.uniform(5 / 365, 90 / 365, n)
    r = 0.04
    sigma = rng.uniform(0.08, 1.5, n)
    is_call = rng.uniform(size=n) < 0.5
    price = kd.bs_price(S, K, T, r, sigma, is_call)
    iv = kd.implied_vol(price, S, K, T, r, is_call)
    vega = kd.bs_vega(S, K, T, r, sigma)
    # options with vega below ~1e-9 carry no time value at double precision: NaN is the correct answer
    informative = vega > 1e-6
    assert np.isnan(iv[informative]).sum() == 0
    assert np.all(vega[np.isnan(iv)] <= 1e-6)
    # price-space bisection cannot pin sigma better than ~1e-7 where vega is ~1e-6
    assert np.nanmax(np.abs(iv - sigma)[informative]) < 1e-6
    atm = np.abs(np.log(K / S)) < 0.05
    assert np.nanmax(np.abs(iv - sigma)[atm]) < 1e-10


def test_bs_inversion_rejects_arbitrage_violations():
    # call below intrinsic, put above K e^{-rT}, T <= 0
    iv = kd.implied_vol([0.5, 120.0, 3.0], 100.0, [90.0, 100.0, 100.0], [0.1, 0.1, 0.0], 0.02, [True, False, True])
    assert np.isnan(iv).all()


def test_bs_put_call_parity():
    c = kd.bs_price(100, 95, 0.25, 0.03, 0.3, True)
    p = kd.bs_price(100, 95, 0.25, 0.03, 0.3, False)
    assert abs((c - p) - (100 - 95 * np.exp(-0.03 * 0.25))) < 1e-10


def test_sql_helpers():
    assert kd.sql_in_list(["AAPL", "BRK.B", "O'R"]) == "('AAPL','BRK.B','O''R')"
    url = kd.dolt_url("earnings", "SELECT 1")
    assert url.startswith("https://www.dolthub.com/api/v1alpha1/post-no-preference/earnings/master?q=")
    assert "SELECT%201" in url
    # numpy scalars are plain SQL numbers (their repr under NumPy 2 is 'np.float64(1.5)'); booleans are keywords
    assert kd.sql_in_list([np.int64(1), 2, 2.5, np.float64(1.5), np.float32(0.25)]) == "(1,2,2.5,1.5,0.25)"
    assert kd.sql_in_list([True, np.bool_(False)]) == "(TRUE,FALSE)"
    assert kd.sql_in_list([pd.Timestamp("2024-03-15 16:00"), "a\\b"]) == "('2024-03-15','a\\\\b')"


def test_keyword_black_scholes_forms_match_the_positional_ones():
    S, K, T, r, sig, q = 100.0, np.array([90.0, 100.0, 110.0]), 0.25, 0.03, 0.3, 0.01
    ic = np.array([True, False, True])
    assert np.array_equal(kd.bs_price_vec(S, K, T, r, sigma=sig, is_call=ic, q=q), kd.bs_price(S, K, T, r, sig, ic, q))
    assert np.array_equal(kd.bs_vega_vec(S, K, T, r, sigma=sig, q=q), kd.bs_vega(S, K, T, r, sig, q))
    assert np.array_equal(kd.bs_delta_vec(S, K, T, r, sigma=sig, is_call=ic, q=q), kd.bs_delta(S, K, T, r, sig, ic, q))
    p = kd.bs_price(S, K, T, r, sig, ic, q)
    assert np.array_equal(kd.implied_vol_vec(p, S, K, T, r, is_call=ic, q=q), kd.implied_vol(p, S, K, T, r, ic, q))
    with pytest.raises(TypeError):
        kd.bs_price_vec(S, K, T, r, sig, ic)                    # sigma and is_call are keyword-only


def test_options_database_location(monkeypatch, tmp_path):
    for var in (kd.OPTIONS_DB_ENV, kd.OPTIONS_DB_ENV_OLD):
        monkeypatch.delenv(var, raising=False)
    f = tmp_path / "opts.parquet"
    monkeypatch.setenv(kd.OPTIONS_DB_ENV, str(f))
    assert kd.options_db_path() == f
    monkeypatch.delenv(kd.OPTIONS_DB_ENV)
    monkeypatch.setenv(kd.OPTIONS_DB_ENV_OLD, str(f))           # the earlier name of the variable
    assert kd.options_db_path() == f
    monkeypatch.delenv(kd.OPTIONS_DB_ENV_OLD)
    p = kd.options_db_path()
    assert p in (kd.OPTIONS_DB_DEFAULT, kd.PAPER_DIR.parent / kd.OPTIONS_DB_NAME)
    if not kd.OPTIONS_DB_DEFAULT.exists() and not (kd.PAPER_DIR.parent / kd.OPTIONS_DB_NAME).exists():
        assert p == kd.OPTIONS_DB_DEFAULT


def test_import_creates_no_folder(tmp_path):
    """Importing kousej.data writes nothing; ensure_dirs() (called by code/scripts/_bootstrap.py) creates the
    folders of the paper folder named by KOUSEJ_PAPER_DIR."""
    import os
    import subprocess

    env = dict(os.environ, KOUSEJ_PAPER_DIR=str(tmp_path), PYTHONPATH=str(CODE_DIR))
    code = "import kousej.data as kd; print(kd.PAPER_DIR)"
    subprocess.run([sys.executable, "-c", code], env=env, check=True, capture_output=True)
    assert list(tmp_path.iterdir()) == []
    subprocess.run([sys.executable, "-c", "import kousej.data as kd; kd.ensure_dirs()"], env=env, check=True)
    assert {p.name for p in tmp_path.iterdir()} == {"data", "tables", "figures", "output"}
