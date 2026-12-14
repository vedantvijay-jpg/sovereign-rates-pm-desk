"""Instruments and the indicator set a macro rates PM would look at.

Every instrument is a level `x` in basis points (a spread, a yield or a curve).
Convention throughout: the "receive / long-risk" side PROFITS WHEN x FALLS
(tightener for spreads, receiver for outright yields, flattener for curves).

Indicators (all causal - value at month t uses data up to t only):
  doom_loop     sovereign-bank doom-loop score of the relevant country
  bank_stress   composite bank-stress index (equity drawdown, vol, ECB CISS)
  bond_vol      realised vol of the instrument (12m of monthly changes) vs its 5y median
  value         36m z-score of the level (mean-reversion / rich-cheap)
  trend         6m change scaled by vol (time-series momentum)
  carry         annual carry of the receive side, bp (spread, or 10Y minus 3M rate)
  macro_fv      residual vs an expanding macro fair-value regression (rich/cheap to fundamentals)
  policy_mom    6m change in the 3M rate (policy momentum)
  vix           log VIX vs its 5y mean (global risk appetite)
  move          log MOVE vs its 5y mean (Treasury implied vol)
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from . import config as C
from .analytics import diff, doom_loop, rolling, zscore
from .data import Panel


@dataclass
class Instrument:
    name: str
    kind: str                 # spread | outright | curve
    country: str              # whose doom-loop / bank stress / macro applies
    legs: tuple               # yield columns: (long-yield, minus) or (single,)
    duration: float = 8.0     # modified duration of the risk leg
    falls_side: str = "tightener"
    rises_side: str = "widener"
    macro_countries: tuple = field(default_factory=tuple)  # (a,) or (a, b) for a-minus-b

    def level(self, P: Panel) -> np.ndarray:
        if len(self.legs) == 1:
            return 100 * P[self.legs[0]]
        return 100 * (P[self.legs[0]] - P[self.legs[1]])

    def carry_bp(self, P: Panel) -> np.ndarray:
        """Annual carry (bp of notional) earned by the side that profits when x falls."""
        if self.kind == "spread":
            return self.level(P)  # long the high-yielder, short the low-yielder
        if self.kind == "outright":
            return 100 * (P[self.legs[0]] - P[f"POLICY {self.country}"])  # receive 10Y, pay 3M
        return np.zeros(len(P.dates))  # DV01-neutral curve trade: carry ~ 0, ignored


INSTRUMENTS = {i.name: i for i in [
    Instrument("IT-DE", "spread", "IT", ("IT 10Y", "DE 10Y"), macro_countries=("IT",)),
    Instrument("FR-DE", "spread", "FR", ("FR 10Y", "DE 10Y"), macro_countries=("FR",)),
    Instrument("FR-IT", "spread", "FR", ("FR 10Y", "IT 10Y"), macro_countries=("FR", "IT")),
    Instrument("UK-DE", "spread", "UK", ("UK 10Y", "DE 10Y"), macro_countries=("UK",)),
    Instrument("US-DE", "spread", "US", ("US 10Y", "DE 10Y"), macro_countries=("US",)),
    Instrument("UK 10Y", "outright", "UK", ("UK 10Y",), falls_side="receiver", rises_side="payer",
               macro_countries=("UK",)),
    Instrument("US 10Y", "outright", "US", ("US 10Y",), falls_side="receiver", rises_side="payer",
               macro_countries=("US",)),
    Instrument("JP 10Y", "outright", "JP", ("JP 10Y",), falls_side="receiver", rises_side="payer",
               macro_countries=("JP",)),
    Instrument("UST 10s30s", "curve", "US", ("US 30Y", "US 10Y"), duration=16.0,
               falls_side="flattener", rises_side="steepener", macro_countries=("US",)),
    Instrument("JGB 10s30s", "curve", "JP", ("JP 30Y", "JP 10Y"), duration=18.0,
               falls_side="flattener", rises_side="steepener", macro_countries=("JP",)),
]}

INDICATORS = ["doom_loop", "bank_stress", "bond_vol", "value", "trend", "carry",
              "macro_fv", "policy_mom", "vix", "move"]
LABELS = {
    "doom_loop": "Doom-loop score", "bank_stress": "Bank stress (z)", "bond_vol": "Bond vol regime",
    "value": "Value (36m z)", "trend": "Trend (6m, vol-adj.)", "carry": "Carry (bp/yr)",
    "macro_fv": "Macro fair-value gap (bp)", "policy_mom": "Policy momentum (6m Δ3M rate)",
    "vix": "VIX (log vs 5y)", "move": "MOVE (log vs 5y)",
}
MACRO_VARS = ["POLICY", "CPI", "UNEMP", "DEBT", "GDP"]


def _macro_fv_gap(P: Panel, x: np.ndarray, countries: tuple, min_obs: int = 60) -> np.ndarray:
    """Residual of x vs an expanding OLS on macro levels (fit only on data up to t)."""
    cols = []
    for v in MACRO_VARS:
        a = P[f"{v} {countries[0]}"]
        cols.append(a - P[f"{v} {countries[1]}"] if len(countries) == 2 else a)
    X = np.column_stack([np.ones(len(x))] + cols)
    ok = ~(np.isnan(x) | np.isnan(X).any(1))
    gap = np.full(len(x), np.nan)
    for t in np.flatnonzero(ok):
        m = ok.copy(); m[t + 1:] = False
        if m.sum() < min_obs:
            continue
        b, *_ = np.linalg.lstsq(X[m], x[m], rcond=None)
        gap[t] = x[t] - X[t] @ b
    return gap


def _log_vs_mean(v: np.ndarray, w: int = 60) -> np.ndarray:
    lv = np.log(v)
    return lv - rolling(lv, w, "mean", 24)


def build(P: Panel, inst: Instrument, mon: dict | None = None) -> dict[str, np.ndarray]:
    """All indicators for one instrument on the monthly panel."""
    x = inst.level(P)
    dx = diff(x)
    vol = rolling(dx, 12, "std", 8)                       # bp per month
    c = inst.country
    if mon is None:
        mon = {c: doom_loop(P, c)} if inst.name != "FR-IT" else {k: doom_loop(P, k) for k in ("FR", "IT")}
    if inst.name == "FR-IT":
        doom = mon["FR"]["score"] - mon["IT"]["score"]
        bsi = mon["FR"]["bsi"] - mon["IT"]["bsi"]
    else:
        doom, bsi = mon[c]["score"], mon[c]["bsi"]
    with np.errstate(all="ignore"):
        ind = {
            "doom_loop": doom,
            "bank_stress": bsi,
            "bond_vol": np.log(vol / rolling(vol, 60, "mean", 24)),
            "value": zscore(x, 36, 18),
            "trend": diff(x, 6) / (vol * np.sqrt(6)),
            "carry": inst.carry_bp(P),
            "macro_fv": _macro_fv_gap(P, x, inst.macro_countries),
            "policy_mom": 100 * diff(P[f"POLICY {c}"], 6),
            "vix": _log_vs_mean(P["VIX"]),
            "move": _log_vs_mean(P["MOVE"]),
        }
    if inst.kind == "curve":
        ind["carry"] = np.full(len(x), np.nan)  # not modelled for curve trades
    return {"x": x, "vol": vol, **ind}


def build_all(M: Panel, mon: dict) -> dict[str, dict]:
    return {n: build(M, i, mon) for n, i in INSTRUMENTS.items()}
