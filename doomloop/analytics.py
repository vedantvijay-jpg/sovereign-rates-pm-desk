"""Spread construction, bank-stress index and the sovereign-bank doom-loop monitor.

All rolling statistics are causal (use data up to t only) so the same functions can
drive the backtester without look-ahead.
"""
from __future__ import annotations

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view as swv

from . import config as C
from .data import Panel


# ============================================================ rolling helpers
def _pad(x, w):
    return np.concatenate([np.full(w - 1, np.nan), x])


def rolling(x: np.ndarray, w: int, fn: str, min_periods: int | None = None) -> np.ndarray:
    """Causal rolling mean/std/max/min with NaN tolerance."""
    mp = min_periods or w
    W = swv(_pad(np.asarray(x, float), w), w)
    n = (~np.isnan(W)).sum(1)
    with np.errstate(all="ignore"), _quiet():
        out = {"mean": np.nanmean, "std": lambda a, axis: np.nanstd(a, axis=axis, ddof=1),
               "max": np.nanmax, "min": np.nanmin, "sum": np.nansum}[fn](W, axis=1)
    out[n < mp] = np.nan
    return out


def rolling_corr(x, y, w, min_periods=None):
    mp = min_periods or w
    X, Y = swv(_pad(x, w), w), swv(_pad(y, w), w)
    ok = ~(np.isnan(X) | np.isnan(Y))
    n = ok.sum(1)
    Xm, Ym = np.where(ok, X, 0), np.where(ok, Y, 0)
    with np.errstate(all="ignore"):
        mx, my = Xm.sum(1) / n, Ym.sum(1) / n
        cov = (Xm * Ym).sum(1) / n - mx * my
        vx = (Xm ** 2).sum(1) / n - mx ** 2
        vy = (Ym ** 2).sum(1) / n - my ** 2
        r = cov / np.sqrt(vx * vy)
    r[n < mp] = np.nan
    return r


def rolling_beta(y, x, w, min_periods=None):
    """Causal OLS slope of y on x."""
    mp = min_periods or w
    X, Y = swv(_pad(x, w), w), swv(_pad(y, w), w)
    ok = ~(np.isnan(X) | np.isnan(Y))
    n = ok.sum(1)
    Xm, Ym = np.where(ok, X, 0), np.where(ok, Y, 0)
    with np.errstate(all="ignore"):
        mx, my = Xm.sum(1) / n, Ym.sum(1) / n
        b = ((Xm * Ym).sum(1) / n - mx * my) / ((Xm ** 2).sum(1) / n - mx ** 2)
    b[n < mp] = np.nan
    return b


def zscore(x, w, min_periods=None):
    with np.errstate(invalid="ignore", divide="ignore"):   # 0/0 in empty windows -> NaN (masked anyway)
        return (x - rolling(x, w, "mean", min_periods)) / rolling(x, w, "std", min_periods)


def diff(x, k=1):
    out = np.full(len(x), np.nan); out[k:] = x[k:] - x[:-k]; return out


class _quiet:
    def __enter__(self):
        import warnings
        self._w = warnings.catch_warnings(); self._w.__enter__()
        warnings.simplefilter("ignore", RuntimeWarning)
    def __exit__(self, *a): self._w.__exit__(*a)


# ============================================================ spreads
def spreads(P: Panel) -> dict[str, np.ndarray]:
    """10Y spreads in basis points for every pair in config.SPREADS available in P."""
    out = {}
    for name, (a, b) in C.SPREADS.items():
        ka, kb = f"{a} 10Y", f"{b} 10Y"
        if ka in P and kb in P:
            out[name] = 100 * (P[ka] - P[kb])
    return out


def sov_metric(P: Panel, c: str) -> np.ndarray:
    """Sovereign stress metric in bp (spread to Bund for euro, yield level otherwise)."""
    m = C.SOV_METRIC[c]
    if m.endswith("10Y"):
        return 100 * P[m]
    a, b = C.SPREADS[m]
    return 100 * (P[f"{a} 10Y"] - P[f"{b} 10Y"])


# ============================================================ bank stress
def bank_stress_index(P: Panel, c: str, freq: str = "M") -> tuple[np.ndarray, dict]:
    """Composite bank-stress index (z-score units; 0 = normal, >1 = stressed).

    Components (each z-scored on a rolling 10-year window):
      * drawdown of the bank equity basket from its trailing 12-month high
      * realised volatility of the bank basket
      * ECB CISS systemic-stress index (not available for Japan)
    """
    yr = 12 if freq == "M" else 252
    zw = 10 * yr
    idx = P[f"BANKS {c}"]
    dd = 100 * (1 - idx / rolling(idx, yr, "max", yr // 2))
    if freq == "M":
        vol = P[f"BANKVOL {c}"]
    else:
        r = np.full(len(idx), np.nan); r[1:] = np.log(idx[1:] / idx[:-1])
        vol = rolling(r, 63, "std", 40) * np.sqrt(252)
    comps = {"drawdown": dd, "volatility": vol}
    if f"CISS {c}" in P:
        comps["CISS"] = P[f"CISS {c}"]
    Z = np.vstack([zscore(v, zw, 3 * yr) for v in comps.values()])
    with _quiet():
        bsi = np.nanmean(Z, 0)
    bsi[(~np.isnan(Z)).sum(0) < 2] = np.nan
    return bsi, comps


# ============================================================ doom-loop monitor
REGIMES = [(0.25, "Calm"), (0.6, "Watch"), (1.0, "Alert"), (np.inf, "Doom loop")]


def regime(score: float) -> str:
    if np.isnan(score): return "n/a"
    return next(lbl for th, lbl in REGIMES if score < th)


def doom_loop(P: Panel, c: str, corr_window: int = 24) -> dict[str, np.ndarray]:
    """Doom-loop score: sovereign AND bank stress elevated AND moving together.

        joint    = sqrt(max(z_sov,0) * max(z_bank,0))     (both must be stressed)
        rho      = corr(d sov, d bank stress)              (rolling 24m)
        score    = joint * max(0.5 + rho, 0)               (negative co-movement cancels it)
    """
    sov = sov_metric(P, c)
    bsi, comps = bank_stress_index(P, c, "M")
    z_sov = zscore(sov, 120, 36)
    corr = rolling_corr(diff(sov), diff(bsi), corr_window, corr_window // 2)
    beta = rolling_beta(diff(bsi), diff(sov) / 100, corr_window, corr_window // 2)  # per 100bp
    joint = np.sqrt(np.clip(z_sov, 0, None) * np.clip(bsi, 0, None))
    score = joint * np.clip(0.5 + corr, 0, None)
    return dict(sov=sov, z_sov=z_sov, bsi=bsi, corr=corr, beta=beta, score=score, **{
        f"comp_{k}": v for k, v in comps.items()})


def monitor_all(M: Panel) -> dict[str, dict]:
    return {c: doom_loop(M, c) for c in C.DOOM_COUNTRIES}
