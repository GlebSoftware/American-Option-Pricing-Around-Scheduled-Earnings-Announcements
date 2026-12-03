"""kousej -- Kou jump-diffusion with a scheduled earnings jump (Kou-SEJ).

Core modules (pure numpy/scipy, no global state)
  model     Kou parameters, ScheduledJump law, KouSEJ composition, log-return CF and cumulants
  cos       COS European pricer for any model exposing cf_logreturn/cumulants (vectorized over S0 and K)
  fd        IMEX-CNAB finite-difference solver (hat weights, analytic tails, dense/FFT/recursion jump
            operator, Rannacher start, Ikonen-Toivanen / Brennan-Schwartz / PSOR LCP solvers,
            scheduled-jump step with restart, Greeks, exercise boundary, Richardson helper)
  bench     Black-Scholes price and Greeks, implied volatility, CRR, Dubinsky-Johannes, mixture benchmark

Subpackages/modules added by the scripts that need them:
  data      paths, DoltHub SQL client with on-disk cache and MANIFEST bookkeeping,
            FRED CSV client, NYSE trading calendar, Black-Scholes inversion
  plotting  matplotlib style shared by every figure in the paper

Public API (see README.md)
  Kou(sigma, r, q=0, lam=0, p=0.5, eta1=10, eta2=10); ScheduledJump(t_E, p, eta1, eta2); KouSEJ(base, jump)
  price_european_cos(model, S0, K, T, kind='put', N=4096, Lc=10.0)
  price_fd(model, option, grid, american=True, announcement=None, **solver_kwargs) -> FDResult
      with Option(K, T, kind), Grid(M, N, L=None, x_center=None, fit_strike=True)
  implied_vol(price, S, K, T, r, q=0.0, kind='put'); bs_price; bs_greeks; crr_price; dj_price; dj_decompose
"""
from __future__ import annotations

from .bench import (bs_greeks, bs_price, crr_american, crr_price, dj_decompose, dj_price, implied_vol,
                    mixture_price_bs)
from .cos import cos_price, cos_truncation, density_from_cf
from .fd import (FDResult, Grid, IMEXCNABSolver, JumpOperator, AnnouncementOperator, Option, brennan_schwartz_lcp,
                 cnab_stability_scan, cnab_stability_scan_kernel, greeks_on_grid, hat_weights, observed_orders,
                 price_fd, psor_lcp, richardson, trapezoid_weights)
from .model import Kou, KouSEJ, ScheduledJump, de_validate, normalize_kind

__version__ = "0.1.0"


def price_european_cos(model, S0, K, T, kind: str = "put", N: int = 2 ** 12, Lc: float = 10.0):
    """European price by the COS method; ``model`` is a ``Kou`` or ``KouSEJ`` (calls via put-call parity).

    Vectorized over ``S0`` and ``K`` (they broadcast against each other); returns a float for scalar inputs.
    """
    return cos_price(model, S0, K, T, kind=kind, N=N, Lc=Lc)


__all__ = [
    "Kou", "ScheduledJump", "KouSEJ", "normalize_kind", "de_validate",
    "price_european_cos", "cos_price", "cos_truncation", "density_from_cf",
    "Option", "Grid", "FDResult", "IMEXCNABSolver", "JumpOperator", "AnnouncementOperator", "price_fd",
    "hat_weights", "trapezoid_weights", "psor_lcp", "brennan_schwartz_lcp", "greeks_on_grid", "richardson",
    "observed_orders", "cnab_stability_scan", "cnab_stability_scan_kernel",
    "bs_price", "bs_greeks", "implied_vol", "crr_price", "crr_american", "dj_price", "dj_decompose",
    "mixture_price_bs",
]
