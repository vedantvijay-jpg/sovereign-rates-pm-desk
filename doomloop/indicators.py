"""Instruments and the indicator set a macro rates PM would look at.

Every instrument is a level `x` in basis points (a spread, a yield or a curve).
Convention throughout: the "receive / long-risk" side PROFITS WHEN x FALLS
(tightener for spreads, receiver for outright yields, flattener for curves).

Directional indicators (feed the expected move; pooled across instruments):
  value          36m z-score of the level (mean-reversion / rich-cheap)
  trend          6m change scaled by vol (time-series momentum)
  carry          annual carry of the receive side, bp (spread, or 10Y minus 3M rate)
  macro_fv       residual vs an expanding macro fair-value regression
  policy_mom     6m change in the 3M rate (policy momentum)
  policy_pricing short-tenor yield minus policy rate: hikes (+) / cuts (-) the market prices
  bank_stress    composite bank-stress index (equity drawdown, vol, ECB CISS)
  vix, move      global equity / Treasury implied vol vs their 5y means

Risk indicators (scale the expected SIZE of moves, not their direction):
  doom_loop      sovereign-bank doom-loop score
  bond_vol       realised vol of the instrument vs its 5y mean

All indicators are causal: the value at month t uses data up to t only.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from . import config as C
from .analytics import _quiet, diff, rolling, zscore
from .data import Panel


@dataclass
class Instrument:
    name: str
    kind: str                 # spread | outright | curve
    country: str              # whose doom loop / bank stress / macro applies
    legs: tuple               # yield columns: (long-yield, minus) or (single,)
    duration: float = 8.0     # modified duration of the risk leg
    falls_side: str = "tightener"
    rises_side: str = "widener"
    macro_countries: tuple = field(default_factory=tuple)  # (a,) or (a, b) for a-minus-b
    doom_from: tuple = ()     # countries whose doom/bank stress apply (default: country)

    @property
    def ccy(self) -> str:
        return "EUR" if self.country in C.EURO else self.country

    def level(self, P: Panel) -> np.ndarray:
        if len(self.legs) == 1:
            return 100 * P[self.legs[0]]
        return 100 * (P[self.legs[0]] - P[self.legs[1]])

    def carry_bp(self, P: Panel) -> np.ndarray:
        """Annual carry (bp of notional) earned by the side that profits when x falls.

        Spreads: long the high-yielder, short the low-yielder. Within one currency both legs are
        funded at the same short rate, so carry is the yield spread. Across currencies (UK-DE,
        US-DE) each leg is funded (or FX-hedged) at its own short rate, so carry is
        (y_a - short_a) - (y_b - short_b): the yield spread minus the short-rate differential.
        Roll-down is not modelled."""
        if self.kind == "spread":
            ca, cb = (_ccy(leg.split()[0]) for leg in self.legs)
            if ca != cb:
                return 100 * ((P[self.legs[0]] - P[f"POLICY {_policy(ca)}"])
                              - (P[self.legs[1]] - P[f"POLICY {_policy(cb)}"]))
            return self.level(P)
        if self.kind == "outright":
            return 100 * (P[self.legs[0]] - P[f"POLICY {self.country}"])  # receive 10Y, pay 3M
        return np.full(len(P.dates), np.nan)  # DV01-neutral curve trade: carry not modelled


def _ccy(country: str) -> str:
    return "EUR" if country in C.EURO else country


def _policy(ccy: str) -> str:
    """Panel column suffix of a currency's short rate (euro: the German/euro-area 3M rate)."""
    return "DE" if ccy == "EUR" else ccy


def _spread(n, c, legs, **kw): return Instrument(n, "spread", c, legs, macro_countries=(c,), **kw)
def _out(n, c): return Instrument(n, "outright", c, (f"{c} 10Y",), falls_side="receiver",
                                  rises_side="payer", macro_countries=(c,))
def _curve(n, c, legs, dur, **kw): return Instrument(n, "curve", c, legs, duration=dur, falls_side="flattener",
                                                     rises_side="steepener", macro_countries=(c,), **kw)


INSTRUMENTS = {i.name: i for i in [
    _spread("IT-DE", "IT", ("IT 10Y", "DE 10Y")),
    _spread("FR-DE", "FR", ("FR 10Y", "DE 10Y")),
    _spread("ES-DE", "ES", ("ES 10Y", "DE 10Y")),
    _spread("PT-DE", "PT", ("PT 10Y", "DE 10Y")),
    _spread("GR-DE", "GR", ("GR 10Y", "DE 10Y")),
    Instrument("FR-IT", "spread", "FR", ("FR 10Y", "IT 10Y"), macro_countries=("FR", "IT"),
               doom_from=("FR", "IT")),
    _spread("UK-DE", "UK", ("UK 10Y", "DE 10Y")),
    _spread("US-DE", "US", ("US 10Y", "DE 10Y")),
    _out("UK 10Y", "UK"), _out("US 10Y", "US"), _out("JP 10Y", "JP"),
    _curve("UST 2s10s", "US", ("US 10Y", "US 2Y"), 8.5),
    _curve("Bund 2s10s", "DE", ("DE 10Y", "DE 2Y"), 8.5, doom_from=("IT", "FR", "ES")),
    _curve("Gilt 5s10s", "UK", ("UK 10Y", "UK 5Y"), 8.5),
    _curve("JGB 2s10s", "JP", ("JP 10Y", "JP 2Y"), 9.0),
    _curve("UST 10s30s", "US", ("US 30Y", "US 10Y"), 16.0),
    _curve("JGB 10s30s", "JP", ("JP 30Y", "JP 10Y"), 18.0),
]}

DIRECTIONAL = ["value", "trend", "carry", "macro_fv", "fv_lasso", "fv_factor", "policy_mom",
               "policy_pricing", "bank_stress", "vix", "move", "home_bias", "target2", "epu",
               "bond_vol"]   # bond_vol also predicts direction (pooled IC +0.08, t 3.3; added 23 Dec 2026)
RISK = ["doom_loop", "bond_vol"]   # features of the move-size (risk) model
INDICATORS = DIRECTIONAL + [k for k in RISK if k not in DIRECTIONAL]
LABELS = {
    "doom_loop": "Doom-loop score", "bank_stress": "Bank stress (z)", "bond_vol": "Bond vol regime",
    "value": "Value (36m z)", "trend": "Trend (6m, vol-adj.)", "carry": "Carry (bp/yr)",
    "macro_fv": "Macro FV gap, simple OLS (bp)",
    "fv_lasso": "FV gap, lasso (bp)", "fv_factor": "FV gap, factor model (bp)", "policy_mom": "Policy momentum (6m Δ3M rate, bp)",
    "policy_pricing": "Policy pricing (short yield − policy, bp)",
    "vix": "VIX (log vs 5y)", "move": "MOVE (log vs 5y)",
    "home_bias": "Bank home bias (12m Δ, pp of assets)",
    "target2": "TARGET2 outflow (12m, €bn)",
    "epu": "Policy uncertainty (log vs 5y)",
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


def policy_pricing(P: Panel, ccy: str) -> np.ndarray:
    """Short-tenor yield minus the policy (3M) rate, bp: market-implied hikes (+) / cuts (-)."""
    short = C.POLICY_PRICING_TENOR[ccy]
    pol = P["POLICY DE"] if ccy == "EUR" else P[f"POLICY {ccy}"]
    return 100 * (P[short] - pol)


def _channel(P: Panel, inst: Instrument, fn) -> np.ndarray:
    """Country-level channel indicator; FR-IT = FR minus IT; NaN where not available."""
    n = len(P.dates)
    if inst.name == "FR-IT":
        return fn("FR") - fn("IT")
    return fn(inst.country)


def build(P: Panel, inst: Instrument, mon: dict) -> dict[str, np.ndarray]:
    """All indicators for one instrument on the monthly panel."""
    x = inst.level(P)
    if inst.kind == "spread" and set(inst.legs[0].split()[:1]) <= C.EURO and inst.legs[1].split()[0] in C.EURO:
        x[P.dates < np.datetime64("1999-01-01")] = np.nan   # pre-euro spreads were FX risk
    dx = diff(x)
    vol = rolling(dx, 12, "std", 8)                       # bp per month
    src = inst.doom_from or (inst.country,)
    if inst.name == "FR-IT":
        doom = mon["FR"]["score"] - mon["IT"]["score"]
        bsi = mon["FR"]["bsi"] - mon["IT"]["bsi"]
    else:
        with np.errstate(all="ignore"), _quiet():   # all-NaN months -> NaN without warnings
            doom = np.nanmax(np.vstack([mon[c]["score"] for c in src]), 0) if len(src) > 1 else mon[src[0]]["score"]
            bsi = np.nanmean(np.vstack([mon[c]["bsi"] for c in src]), 0) if len(src) > 1 else mon[src[0]]["bsi"]
    c = inst.country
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
            "policy_pricing": policy_pricing(P, inst.ccy),
            "vix": _log_vs_mean(P["VIX"]),
            "move": _log_vs_mean(P["MOVE"]),
            # banks loading up on their own sovereign (moral suasion / foreigners selling)
            "home_bias": _channel(P, inst, lambda c: diff(P[f"HOMEBIAS {c}"], 12)
                                  if f"HOMEBIAS {c}" in P else np.full(len(x), np.nan)),
            # capital flight: TARGET2 liabilities rising (DE: claims rising = periphery outflows)
            "target2": _channel(P, inst, lambda c: (1 if c == "DE" else -1) * diff(P[f"TARGET2 {c}"], 12) / 1e3
                                if f"TARGET2 {c}" in P else np.full(len(x), np.nan)),
            # political / policy risk, 3m-smoothed
            "epu": _channel(P, inst, lambda c: _log_vs_mean(rolling(P[f"EPU {c}"], 3, "mean", 2))
                            if f"EPU {c}" in P else np.full(len(x), np.nan)),
        }
    return {"x": x, "vol": vol, **ind}


def build_all(M: Panel, mon: dict) -> dict[str, dict]:
    from . import fairvalue as FV
    out = {}
    for n, inst in INSTRUMENTS.items():
        d = build(M, inst, mon)
        wf = FV.walk_forward(d["x"], FV.drivers(M, inst, mon), M.dates)
        d["fv_lasso"], d["fv_factor"] = wf["gap_lasso"], wf["gap_factor"]
        d["_fv_wf"] = wf
        d["_fv"] = FV.summary(d["x"], wf, M.dates)
        out[n] = d
    return out
