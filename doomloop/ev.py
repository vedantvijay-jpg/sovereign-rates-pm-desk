"""Expected-value engine: indicator readings -> expected moves, odds, P&L and scenarios.

For each instrument x and indicator I, at every month t (walk-forward, no look-ahead):

    fwd[s]   = x[s+h] - x[s]                         (h = 3 months)
    fit      fwd[s] = a + b * I[s]   on all s <= t-h  (outcomes already known at t)
    EV_I[t]  = b * (I[t] - mean(I))                  signal-implied move over the next h months

The forecast is drift-free: the intercept (the average historical move) is dropped.
Yields trended down for 30 years, so keeping it builds a "yields fall" bias into
every forecast. In walk-forward tests that bias turned the median IC negative (-0.06);
without it the median IC is ~0 and the genuinely useful pairs stand out.

Out-of-sample quality is measured by the information coefficient (IC): the rank
correlation between EV_I[t] made at t and the move that actually followed.
Indicators are combined with weights proportional to their *past* positive IC (again
walk-forward), so an indicator that has not worked for an instrument gets no say.

Everything is reported from the side that profits when x falls (tightener /
receiver / flattener): a negative expected move in x is a positive EV for that side.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from .analytics import _quiet
from .indicators import INDICATORS, INSTRUMENTS, LABELS, Instrument

H = 3                       # horizon, months
MIN_TRAIN = 60              # months of (indicator, outcome) pairs before a forecast is made
NOTIONAL = 10e6             # P&L shown per 10m notional of the risk leg
RISK_BUDGET = 250_000       # 1-sigma 3m loss budget per trade, for sizing
Z90 = 1.2816


def _rank(a: np.ndarray) -> np.ndarray:
    r = np.empty(len(a)); r[np.argsort(a, kind="stable")] = np.arange(len(a)); return r


def spearman(a, b) -> float:
    ok = ~(np.isnan(a) | np.isnan(b))
    if ok.sum() < 12:
        return np.nan
    ra, rb = _rank(a[ok]), _rank(b[ok])
    return float(np.corrcoef(ra, rb)[0, 1])


def forward_change(x: np.ndarray, h: int = H) -> np.ndarray:
    f = np.full(len(x), np.nan); f[:-h] = x[h:] - x[:-h]; return f


def walk_forward_ev(ind: np.ndarray, fwd: np.ndarray, h: int = H, min_train: int = MIN_TRAIN):
    """Expanding-window OLS of fwd on ind, using only pairs whose outcome is known.
    Returns per-month predictions plus the latest (a, b, n)."""
    n = len(ind)
    ok = ~(np.isnan(ind) | np.isnan(fwd))
    z = np.where(ok, 1.0, 0.0)
    xi, yi = np.where(ok, ind, 0.0), np.where(ok, fwd, 0.0)
    cs = [np.cumsum(v) for v in (z, xi, yi, xi * yi, xi * xi)]
    pred = np.full(n, np.nan)
    last = (np.nan, np.nan, 0)
    for t in range(n):
        k = t - h                   # last pair whose outcome is observed at t
        if k < 0 or np.isnan(ind[t]):
            continue
        N, Sx, Sy, Sxy, Sxx = (c[k] for c in cs)
        if N < min_train:
            continue
        var = Sxx / N - (Sx / N) ** 2
        if var <= 0:
            continue
        b = (Sxy / N - Sx / N * Sy / N) / var
        a = Sy / N - b * Sx / N
        pred[t] = b * (ind[t] - Sx / N)     # drift-free
        last = (a, b, int(N))
    return pred, last


def rolling_ic_weights(preds: dict, fwd: np.ndarray, h: int = H, min_obs: int = 36):
    """Walk-forward Pearson IC of each indicator's predictions (outcomes known by t)."""
    n = len(fwd)
    W = {}
    for k, p in preds.items():
        ok = ~(np.isnan(p) | np.isnan(fwd))
        a, b = np.where(ok, p, 0), np.where(ok, fwd, 0)
        cs = [np.cumsum(v) for v in (ok.astype(float), a, b, a * b, a * a, b * b)]
        w = np.full(n, np.nan)
        for t in range(h, n):
            N, Sa, Sb, Sab, Saa, Sbb = (c[t - h] for c in cs)
            if N < min_obs:
                continue
            cov = Sab / N - Sa * Sb / N ** 2
            den = math.sqrt(max(Saa / N - (Sa / N) ** 2, 0) * max(Sbb / N - (Sb / N) ** 2, 0))
            w[t] = cov / den if den > 0 else np.nan
        W[k] = w
    return W


def _phi(z: float) -> float:
    return 0.5 * (1 + math.erf(z / math.sqrt(2)))


@dataclass
class IndicatorRead:
    key: str
    label: str
    value: float
    percentile: float      # where today's reading sits in its own history (0-100)
    ev_bp: float           # expected move in x over H months (negative = falls)
    ic_oos: float          # walk-forward rank IC of this indicator's forecasts
    ic_t: float            # IC t-stat with overlap correction: IC * sqrt(n / h)
    hit_oos: float         # walk-forward % of forecasts with the right sign
    weight: float          # weight in today's composite
    bucket_mean: float     # avg move when the indicator was in today's quintile
    bucket_p_fall: float   # % of those episodes where x fell
    bucket_n: int


def analyse(name: str, data: dict, dates: np.ndarray, stress_rows: list | None = None,
            h: int = H) -> dict:
    inst: Instrument = INSTRUMENTS[name]
    x, vol = data["x"], data["vol"]
    fwd = forward_change(x, h)
    t = int(np.flatnonzero(~np.isnan(x))[-1])          # latest month with a reading

    preds, coefs = {}, {}
    for k in INDICATORS:
        preds[k], coefs[k] = walk_forward_ev(data[k], fwd, h)
    W = rolling_ic_weights(preds, fwd, h)

    # walk-forward composite: weights = max(past IC, 0)
    P = np.vstack([preds[k] for k in INDICATORS])
    Wm = np.vstack([np.clip(np.nan_to_num(W[k]), 0, None) for k in INDICATORS])
    Wm = np.where(np.isnan(P), 0, Wm)
    with np.errstate(all="ignore"):
        comp = np.where(Wm.sum(0) > 0, np.nansum(P * Wm, 0) / Wm.sum(0), 0.0)
    comp[np.isnan(P).all(0)] = np.nan

    reads = []
    wt_now = {k: float(np.clip(np.nan_to_num(W[k][t]), 0, None)) if not np.isnan(preds[k][t]) else 0.0
              for k in INDICATORS}
    tot = sum(wt_now.values())
    for k in INDICATORS:
        v = data[k]
        hist = v[: t + 1][~np.isnan(v[: t + 1])]
        cur = v[t]
        pct = (float(((hist < cur).mean() + 0.5 * (hist == cur).mean()) * 100)  # mid-rank: ties count half
               if len(hist) and not np.isnan(cur) else np.nan)
        # descriptive bucket stats: past months in the same quintile with a known outcome
        bm = bp = np.nan; bn = 0
        if len(hist) >= 40 and not np.isnan(cur):
            qs = np.quantile(hist, [0.2, 0.4, 0.6, 0.8])
            qi = np.searchsorted(qs, cur)
            past = ~(np.isnan(v) | np.isnan(fwd)); past[t - h + 1:] = False
            vb = np.searchsorted(qs, v[past])
            sel = fwd[past][vb == qi]
            bn = len(sel)
            if bn:
                bm, bp = float(sel.mean()), float((sel < 0).mean() * 100)
        ok = ~(np.isnan(preds[k]) | np.isnan(fwd))
        hit = float((np.sign(preds[k][ok]) == np.sign(fwd[ok])).mean() * 100) if ok.sum() > 12 else np.nan
        ic = spearman(preds[k], fwd)
        reads.append(IndicatorRead(k, LABELS[k], float(cur) if not np.isnan(cur) else np.nan, pct,
                                   float(preds[k][t]), ic, ic * math.sqrt(ok.sum() / h) if ok.sum() else np.nan, hit,
                                   wt_now[k] / tot if tot > 0 else 0.0, bm, bp, bn))

    ev = float(comp[t]) if not np.isnan(comp[t]) else 0.0
    sig = float(vol[t] * math.sqrt(h))                     # 1-sigma move over the horizon
    carry_ann = float(data["carry"][t]) if not np.isnan(data["carry"][t]) else 0.0
    dv01 = NOTIONAL * inst.duration * 1e-4
    carry_ccy = carry_ann / 1e4 * NOTIONAL * h / 12        # earned by the falls-side
    carry_eq = carry_ccy / dv01                            # in bp of x
    ok = ~(np.isnan(comp) | np.isnan(fwd))
    comp_ic = spearman(comp, fwd)
    comp_t = comp_ic * math.sqrt(ok.sum() / h) if ok.sum() else np.nan
    comp_hit = float((np.sign(comp[ok]) == np.sign(fwd[ok])).mean() * 100) if ok.sum() > 12 else np.nan

    # P&L and odds from the falls-side perspective (flip sign for the other side)
    ev_total_bp = -ev + carry_eq                           # bp of x, incl. carry
    p_fall = _phi(-ev / sig) if sig > 0 else np.nan
    edge = ev_total_bp / sig if sig > 0 else 0.0           # EV per unit of risk over H
    side = inst.falls_side if edge > 0 else inst.rises_side
    full_dv01 = RISK_BUDGET / sig if sig > 0 else 0.0
    model_dv01 = full_dv01 * min(abs(edge) / 0.5, 1.0)

    # historical analogues: months whose indicator vector most resembles today's
    with np.errstate(all="ignore"), _quiet():
        Z = np.vstack([(data[k] - np.nanmean(data[k])) / np.nanstd(data[k]) for k in INDICATORS]).T
        cur = Z[t]; use = ~np.isnan(cur)
        past = np.flatnonzero(~np.isnan(fwd)); past = past[past <= t - h]
        dist = np.array([np.sqrt(np.nanmean((Z[s, use] - cur[use]) ** 2)) for s in past])
    analogues = []
    for i in np.argsort(dist):
        s = past[i]
        if np.isnan(dist[i]) or any(abs(s - a["i"]) < 6 for a in analogues):
            continue
        analogues.append({"i": int(s), "date": str(dates[s])[:7], "distance": float(dist[i]),
                          "fwd_bp": float(fwd[s]), "level_bp": float(x[s])})
        if len(analogues) == 8:
            break
    an_mean = float(np.mean([a["fwd_bp"] for a in analogues])) if analogues else np.nan

    scen = [
        {"name": f"Bull ({inst.falls_side}) 10%", "d_bp": ev - Z90 * sig, "prob": 10},
        {"name": "Base (model composite)", "d_bp": ev, "prob": 80},
        {"name": f"Bear ({inst.falls_side}) 10%", "d_bp": ev + Z90 * sig, "prob": 10},
        {"name": "Historical analogues (avg of 8)", "d_bp": an_mean, "prob": None},
    ]
    for r in stress_rows or []:
        d = _stress_map(name, r, stress_rows)
        if d is not None:
            tag = "12m" if r["kind"] == "macro" else "episode replay"
            scen.append({"name": f"Stress: {r['scenario']} ({tag})", "d_bp": d, "prob": None})
    for s in scen:
        months = 12 if s["name"].startswith("Stress") else h
        s["pnl_falls_side"] = (-s["d_bp"] + carry_eq * months / h) * dv01
    scen = _dedupe(scen)

    return {
        "name": name, "kind": inst.kind, "country": inst.country, "asof": str(dates[t])[:7],
        "level_bp": float(x[t]), "falls_side": inst.falls_side, "rises_side": inst.rises_side,
        "duration": inst.duration, "dv01_per_10m": dv01, "horizon_m": h,
        "sigma_bp": sig, "carry_bp_yr": carry_ann, "carry_eq_bp": carry_eq,
        "ev_bp": ev, "ev_total_bp": ev_total_bp, "ev_pnl": ev_total_bp * dv01,
        "p_fall": p_fall * 100, "edge": edge, "model_side": side,
        "full_risk_dv01": full_dv01, "model_dv01": model_dv01,
        "composite_ic": comp_ic, "composite_ic_t": comp_t, "composite_hit": comp_hit,
        "indicators": [r.__dict__ for r in reads], "scenarios": scen, "analogues": analogues,
        "history": {"dates": [str(d)[:7] for d in dates], "x": _l(x), "composite": _l(comp), "fwd": _l(fwd)},
    }


def _l(a): return [None if np.isnan(v) else round(float(v), 2) for v in a]


def _dedupe(scen):
    seen, out = set(), []
    for s in scen:
        if s["name"] not in seen and s["d_bp"] is not None and not np.isnan(s["d_bp"]):
            seen.add(s["name"]); out.append(s)
    return out


def _stress_map(name: str, r: dict, rows: list) -> float | None:
    """Map a country stress result (12m move in its sovereign metric) onto an instrument."""
    get = lambda c: next((q["d_sov"] for q in rows if q["scenario"] == r["scenario"] and q["country"] == c), None)
    if r["country"] != INSTRUMENTS[name].country and name != "FR-IT":
        return None
    if name in ("IT-DE", "FR-DE", "UK 10Y", "US 10Y", "JP 10Y", "UK-DE", "US-DE"):
        return r["d_sov"]           # Bund assumed unchanged for X-DE
    if name == "FR-IT" and r["country"] == "FR":
        fr, it = get("FR"), get("IT")
        return fr - it if fr is not None and it is not None else None
    return None                     # curves: not mapped


def analyse_all(ind: dict, dates: np.ndarray, stress_rows: list | None = None) -> dict:
    return {n: analyse(n, d, dates, stress_rows) for n, d in ind.items()}
