"""Conviction: how strong is today's call relative to every call the model has made,
and how did calls that strong actually perform?

Signal  edge = (EV + carry, from the side the model picks) / sigma_adj, in sigma units.
Strength      walk-forward percentile of |edge| against ALL earlier signals pooled across
              instruments: "stronger than X% of everything the model has ever said".
Tiers         High >= 90th pctl, Medium 80-90, Low 60-80, Noise < 60.
Track record  for each tier: hit rate and average P&L (sigma units) of the signals that
              were in that tier AT THE TIME (walk-forward), over the next 3 months.

Indicator agreement was tested as a second criterion and did not separate winners
from losers, so it is reported for context only and does not affect the tier.
"""
from __future__ import annotations

import bisect

import numpy as np

from .indicators import DIRECTIONAL, INSTRUMENTS

TIERS = [(90, "High"), (80, "Medium"), (60, "Low"), (0, "Noise")]
MIN_HISTORY = 200   # pooled signals needed before percentiles are meaningful


def tier(pct: float) -> str:
    if pct is None or np.isnan(pct):
        return "n/a"
    return next(lbl for th, lbl in TIERS if pct >= th)


def driver(r: dict) -> str:
    """What the edge is made of, seen from the model's side: 'carry', 'direction' or 'carry and direction'
    (one part more than twice the other). Same rule as the automatic model reason on calls."""
    sgn = 1 if r["model_side"] == r["falls_side"] else -1
    carry, ev = sgn * r["carry_eq_bp"], sgn * -r["ev_bp"]
    if abs(carry) > 2 * abs(ev): return "carry"
    if abs(ev) > 2 * abs(carry): return "direction"
    return "carry and direction"


def label(cv: dict, quality: str) -> str:
    """Tier with its driver, e.g. 'High · carry-driven, no directional edge'."""
    d = cv.get("driver")
    if not d or cv["tier"] in ("Noise", "n/a"):
        return cv["tier"]
    s = f"{cv['tier']} · {d}-driven" if d != "carry and direction" else f"{cv['tier']} · carry and direction"
    if d == "carry" and quality in ("No edge", "Weak", "n/a"):
        s += ", no directional edge"
    return s


def signal_series(pm, ind: dict, h: int) -> dict:
    """Walk-forward edge, side, realised P&L (sigma units) and agreement per instrument."""
    out = {}
    for name in pm.names:
        inst = INSTRUMENTS[name]; d = ind[name]
        sig = pm.sig[name] * pm.risk_mult[name]
        carry = np.nan_to_num(d["carry"]) * h / 12 / inst.duration   # bp of level over h
        with np.errstate(all="ignore"):
            edge = (-pm.comp[name] + carry) / sig
            side = np.sign(edge)
            pnl = side * (-pm.fwd[name] + carry) / sig
        P = np.vstack([pm.pred[name][k] for k in DIRECTIONAL])
        W = np.vstack([(np.nan_to_num(pm.weight[k]) > 0).astype(float) for k in DIRECTIONAL])   # same set as the composite
        W = np.where(np.isnan(P), 0, W)
        votes = (np.sign(-np.nan_to_num(P)) == side).astype(float)
        with np.errstate(all="ignore"):
            agree = (W * votes).sum(0) / W.sum(0)
        with np.errstate(all="ignore"):
            e_dir, e_carry = -pm.comp[name] / sig, carry / sig
        out[name] = {"edge": edge, "pnl": pnl, "agree": agree, "edge_direction": e_dir, "edge_carry": e_carry}
    return out


def _tier_table(pn, pc):
    table = []
    for k, (th, lbl) in enumerate(TIERS):
        hi = TIERS[k - 1][0] if k else 101
        m = (pc >= th) & (pc < hi)
        table.append({"tier": lbl, "pctl_range": f"{th}–{min(hi, 100)}", "n": int(m.sum()),
                      "hit": float(np.mean(pn[m] > 0) * 100) if m.any() else np.nan,
                      "avg_pnl_sigma": float(pn[m].mean()) if m.any() else np.nan,
                      "ir_per_trade": float(pn[m].mean() / pn[m].std()) if m.sum() > 2 else np.nan})
    return table


def calibrate(series: dict, dates: np.ndarray, holdout_start: str | None = None) -> dict:
    """Walk-forward percentile of every historical signal, then performance by tier."""
    rows = []
    for name, s in series.items():
        for t in np.flatnonzero(~np.isnan(s["edge"])):
            rows.append((int(t), name, abs(float(s["edge"][t])), float(s["pnl"][t])))
    rows.sort()
    from collections import deque
    from . import config as C
    hist, scored, i = [], [], 0
    window = deque()                           # (month, |edge|) currently inside the ranking window
    while i < len(rows):                       # signals in the same month see only earlier months
        t = rows[i][0]; j = i
        while j < len(rows) and rows[j][0] == t: j += 1
        while window and window[0][0] < t - C.TIER_WINDOW_MONTHS:   # drop signals older than the window
            _, old = window.popleft(); del hist[bisect.bisect_left(hist, old)]
        for _, name, ae, p in rows[i:j]:
            pct = bisect.bisect_left(hist, ae) / len(hist) * 100 if len(hist) >= MIN_HISTORY else np.nan
            scored.append((t, name, ae, p, pct))
        for _, _, ae, _ in rows[i:j]:
            bisect.insort(hist, ae); window.append((t, ae))
        i = j
    done = [r for r in scored if not np.isnan(r[3]) and not np.isnan(r[4])]
    pn = np.array([r[3] for r in done]); pc = np.array([r[4] for r in done])
    td = np.array([dates[r[0]] for r in done])
    ho = td >= np.datetime64((holdout_start or "2100-01") + "-01", "D")
    first = str(dates[done[0][0]])[:7] if done else None
    return {"table": _tier_table(pn, pc), "table_dev": _tier_table(pn[~ho], pc[~ho]),
            "table_holdout": _tier_table(pn[ho], pc[ho]), "sorted_abs_edge": np.array(hist), "since": first, "n_signals": len(done),
            "by_inst": {n: [(r[4], r[3]) for r in done if r[1] == n] for n in series}}


def validated(tier_name: str, cal: dict, min_n: int = 20) -> bool | None:
    """True if signals in this tier earned a positive average P&L in the holdout (2019+),
    False if not, None if there are too few holdout signals to say."""
    row = next((r for r in cal["table_holdout"] if r["tier"] == tier_name), None)
    if not row or row["n"] < min_n or row["avg_pnl_sigma"] != row["avg_pnl_sigma"]:
        return None
    return bool(row["avg_pnl_sigma"] > 0)


def today(name: str, edge_now: float, series: dict, cal: dict) -> dict:
    """Conviction for today's call (edge_now from the live sheet, incl. PM blend if any)."""
    h = cal["sorted_abs_edge"]
    pct = float(bisect.bisect_left(h, abs(edge_now)) / len(h) * 100) if len(h) else np.nan
    tr = tier(pct)
    row = next((r for r in cal["table"] if r["tier"] == tr), {})
    s = series[name]; t = int(np.flatnonzero(~np.isnan(s["edge"]))[-1])
    own = [p for q, p in cal["by_inst"][name] if q >= 80]   # this instrument's past Medium+ calls
    return {"pctl": pct, "tier": tr, "exp_hit": row.get("hit"), "exp_pnl_sigma": row.get("avg_pnl_sigma"),
            "agreement": float(s["agree"][t]) if not np.isnan(s["agree"][t]) else None,
            "own_n": len(own), "own_hit": float(np.mean(np.array(own) > 0) * 100) if own else None}
