"""Expected-value engine: indicator readings -> expected moves, odds, P&L and scenarios.

Two models, both walk-forward (at month t only outcomes already known at t are used):

1. DIRECTION - pooled across all instruments. For each directional indicator k, every
   instrument i contributes pairs (z_ik[s], fwd_i[s] / sigma_i[s]) where z is the
   indicator's expanding z-score and fwd/sigma the vol-standardised 3-month move.
   One slope b_k(t) per indicator is fitted on all pairs with s <= t-h, and

       EV_ik[t] = b_k(t) * (z_ik[t] - mean z) * sigma_i[t]        (drift-free, in bp)

   Pooling gives ~15x the observations of a single instrument, so the coefficients
   are far more stable. Indicators are combined by SUMMING the forecasts of every indicator
   whose past pooled IC is positive (an average would keep the forecast at the size of a
   single indicator however many agree; tested walk-forward in the 23 Dec 2026 review).

2. RISK - doom loop and bond vol don't predict direction but do predict how BIG the
   next move is. A pooled regression of |fwd| / sigma on [doom loop, bond vol] gives a
   risk multiplier; sigma_adj = sigma * multiplier drives odds, scenario bands and size.

Forecasts are drift-free: the average historical move (30 years of falling yields) is
not a signal. Everything is reported from the side that profits when x falls
(tightener / receiver / flattener).
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from .analytics import _quiet
from .indicators import DIRECTIONAL, INDICATORS, INSTRUMENTS, LABELS, RISK, Instrument

H = 3                       # horizon, months
MIN_PAIRS = 120             # pooled (instrument, month) pairs before a forecast is made
NOTIONAL = 10e6             # P&L shown per 10m notional of the risk leg
RISK_BUDGET = 250_000       # 1-sigma 3m loss budget per trade, for sizing
RISK_FEATURES = ["doom_loop", "bond_vol"]   # predict the SIZE of moves
# (VIX was tested as a third feature: walk-forward risk IC 0.187 vs 0.194 without it -> left out)
Z90 = 1.2816
HOLDOUT_START = "2019-01"   # signals from here on are reported separately as the holdout
HOLDOUT_IDX = [None]        # set per run from the date grid
SQRT_2_PI = math.sqrt(2 / math.pi)   # E|X| / sigma for a normal


# ============================================================ helpers
def _rank(a):
    r = np.empty(len(a)); r[np.argsort(a, kind="stable")] = np.arange(len(a)); return r


def spearman(a, b) -> float:
    a, b = np.asarray(a, float), np.asarray(b, float)
    ok = ~(np.isnan(a) | np.isnan(b))
    if ok.sum() < 12:
        return np.nan
    return float(np.corrcoef(_rank(a[ok]), _rank(b[ok]))[0, 1])


def forward_change(x: np.ndarray, h: int = H) -> np.ndarray:
    f = np.full(len(x), np.nan); f[:-h] = x[h:] - x[:-h]; return f


def expanding_z(v: np.ndarray, min_obs: int = 36) -> np.ndarray:
    ok = ~np.isnan(v)
    n = np.cumsum(ok); s = np.cumsum(np.where(ok, v, 0)); ss = np.cumsum(np.where(ok, v * v, 0))
    with np.errstate(all="ignore"):
        m = s / n; sd = np.sqrt(ss / n - m * m)
        z = (v - m) / sd
    z[(n < min_obs) | ~ok] = np.nan
    return z


def _phi(z: float) -> float:
    return 0.5 * (1 + math.erf(z / math.sqrt(2)))


def _cum_pairs(xs: list, ys: list):
    """Per-date sums over instruments of (n, Sx, Sy, Sxy, Sxx, Syy), then cumulated."""
    n = len(xs[0]); S = np.zeros((6, n))
    for x, y in zip(xs, ys):
        ok = ~(np.isnan(x) | np.isnan(y))
        a, b = np.where(ok, x, 0), np.where(ok, y, 0)
        S += np.vstack([ok, a, b, a * b, a * a, b * b])
    return np.cumsum(S, 1)


# ============================================================ pooled models
@dataclass
class PooledModel:
    names: list
    sig: dict           # instrument -> base sigma over H (bp)
    fwd: dict           # instrument -> realised H-month move (bp)
    z: dict             # instrument -> {indicator: expanding z}
    pred: dict          # instrument -> {indicator: EV bp}
    weight: dict        # indicator -> walk-forward weight over t
    slope: dict         # indicator -> b_k(t), in sigma-units per 1 z
    comp: dict          # instrument -> composite EV bp
    risk_mult: dict     # instrument -> calibrated sigma multiplier over t
    regime_mult: dict   # instrument -> multiplier vs normal conditions (doom 0, bond vol at norm)
    risk_beta: np.ndarray
    risk_ic: float
    league: list        # pooled IC table

    @classmethod
    def fit(cls, ind: dict, h: int = H) -> "PooledModel":
        names = list(ind)
        sig = {i: ind[i]["vol"] * math.sqrt(h) for i in names}
        fwd = {i: forward_change(ind[i]["x"], h) for i in names}
        with np.errstate(all="ignore"):
            y = {i: fwd[i] / sig[i] for i in names}
        z = {i: {k: expanding_z(ind[i][k]) for k in INDICATORS} for i in names}
        n = len(next(iter(fwd.values())))
        pred = {i: {} for i in names}; pnorm = {i: {} for i in names}; slope, weight = {}, {}

        for k in DIRECTIONAL:
            C = _cum_pairs([z[i][k] for i in names], [y[i] for i in names])
            b = np.full(n, np.nan); mz = np.full(n, np.nan)
            for t in range(h, n):
                N, Sx, Sy, Sxy, Sxx, _ = C[:, t - h]
                if N < MIN_PAIRS: continue
                var = Sxx / N - (Sx / N) ** 2
                if var <= 0: continue
                b[t] = (Sxy / N - Sx / N * Sy / N) / var
                mz[t] = Sx / N
            slope[k] = b
            for i in names:
                pnorm[i][k] = b * (z[i][k] - mz)
                pred[i][k] = pnorm[i][k] * sig[i]
            # walk-forward pooled IC of the normalised forecasts -> composite weight
            C2 = _cum_pairs([pnorm[i][k] for i in names], [y[i] for i in names])
            w = np.full(n, np.nan)
            for t in range(h, n):
                N, Sa, Sb, Sab, Saa, Sbb = C2[:, t - h]
                if N < MIN_PAIRS: continue
                cov = Sab / N - Sa * Sb / N ** 2
                den = math.sqrt(max(Saa / N - (Sa / N) ** 2, 0) * max(Sbb / N - (Sb / N) ** 2, 0))
                w[t] = cov / den if den > 0 else np.nan
            weight[k] = w

        comp = {}
        for i in names:
            P = np.vstack([pnorm[i][k] for k in DIRECTIONAL])
            W = np.vstack([(np.nan_to_num(weight[k]) > 0).astype(float) for k in DIRECTIONAL])   # in or out
            W = np.where(np.isnan(P), 0, W)
            with np.errstate(all="ignore"):
                cn = np.nansum(np.nan_to_num(P) * W, 0)                 # sum of the included forecasts
            cn[np.isnan(P).all(0)] = np.nan
            comp[i] = cn * sig[i]

        # ---- risk model: |fwd|/sigma on [1, doom+, bond_vol, vix], pooled, walk-forward
        def _feat(i, k):
            v = ind[i][k]
            return np.clip(np.nan_to_num(v, nan=0.0), 0, 3) if k == "doom_loop" else v
        feats = {i: np.vstack([np.ones(n)] + [_feat(i, k) for k in RISK_FEATURES]) for i in names}
        kf = 1 + len(RISK_FEATURES)
        with np.errstate(all="ignore"):
            r = {i: np.abs(fwd[i]) / sig[i] for i in names}
        XtX = np.zeros((n, kf, kf)); Xty = np.zeros((n, kf))
        for i in names:
            F = feats[i]; ok = ~(np.isnan(F).any(0) | np.isnan(r[i]))
            Fo = np.where(ok, F, 0)
            XtX += np.einsum("in,jn->nij", Fo, Fo)
            Xty += (Fo * np.where(ok, r[i], 0)).T
        XtX, Xty = np.cumsum(XtX, 0), np.cumsum(Xty, 0)
        risk_mult = {i: np.full(n, np.nan) for i in names}
        beta_t = np.full((n, kf), np.nan)
        for t in range(h, n):
            A, v = XtX[t - h], Xty[t - h]
            if A[0, 0] < MIN_PAIRS: continue
            beta_t[t] = np.linalg.solve(A + 1e-9 * np.eye(kf), v)
        rp, rr, regime_mult = [], [], {}
        for i in names:
            pr = np.einsum("nj,jn->n", beta_t, feats[i])
            # calibrated: E|move| = sigma_adj * sqrt(2/pi). The intercept alone already
            # exceeds 1 because 3m moves are fatter than sqrt-of-time scaling implies.
            risk_mult[i] = np.clip(pr / SQRT_2_PI, 0.5, 3.0)
            with np.errstate(all="ignore"):
                regime_mult[i] = np.clip(pr / beta_t[:, 0], 0.5, 3.0)
            rp.append(pr); rr.append(r[i])
        risk_ic = spearman(np.concatenate(rp), np.concatenate(rr))

        league = []
        split = np.tile(np.arange(n), len(names)) >= HOLDOUT_IDX[0] if HOLDOUT_IDX[0] is not None else None
        for k in DIRECTIONAL:
            P = np.concatenate([pnorm[i][k] for i in names]); Y = np.concatenate([y[i] for i in names])
            ok = ~(np.isnan(P) | np.isnan(Y)); ic = spearman(P, Y)
            ic_dev = spearman(P[~split], Y[~split]) if split is not None else np.nan
            ic_ho = spearman(P[split], Y[split]) if split is not None else np.nan
            league.append({"key": k, "label": LABELS[k], "pooled_ic": ic, "ic_dev": ic_dev, "ic_holdout": ic_ho,
                           "t": ic * math.sqrt(ok.sum() / h) if ok.sum() else np.nan, "n": int(ok.sum()),
                           "slope_now": float(slope[k][-1]) if not np.isnan(slope[k][-1]) else np.nan,
                           "weight_now": float(np.nan_to_num(weight[k][-1]) > 0)})
        tot = sum(l["weight_now"] for l in league) or 1.0
        for l in league:
            l["weight_now"] /= tot
        return cls(names, sig, fwd, z, pred, weight, slope, comp, risk_mult, regime_mult, beta_t[-1],
                   risk_ic, league)


# ============================================================ per-instrument sheet
def analyse(name: str, data: dict, pm: PooledModel, dates: np.ndarray,
            stress_rows: list | None = None, h: int = H) -> dict:
    inst: Instrument = INSTRUMENTS[name]
    x, fwd = data["x"], pm.fwd[name]
    t = int(np.flatnonzero(~np.isnan(x) & ~np.isnan(data["vol"]))[-1])
    comp = pm.comp[name]

    wt_now = {k: (float(np.nan_to_num(pm.weight[k][t]) > 0) if not np.isnan(pm.pred[name][k][t]) else 0.0)
              for k in DIRECTIONAL}
    tot = sum(wt_now.values()) or 1.0
    reads = []
    for k in INDICATORS:
        v = data[k]; cur = v[t]
        hist = v[: t + 1][~np.isnan(v[: t + 1])]
        pct = (float(((hist < cur).mean() + 0.5 * (hist == cur).mean()) * 100)
               if len(hist) and not np.isnan(cur) else np.nan)
        # same-quintile history: avg move, P(fall), and avg |move| (the risk read)
        bm = bp = ba = np.nan; bn = 0
        if len(hist) >= 40 and not np.isnan(cur):
            qs = np.quantile(hist, [0.2, 0.4, 0.6, 0.8]); qi = np.searchsorted(qs, cur)
            past = ~(np.isnan(v) | np.isnan(fwd)); past[t - h + 1:] = False
            sel = fwd[past][np.searchsorted(qs, v[past]) == qi]; bn = len(sel)
            if bn:
                bm, bp, ba = float(sel.mean()), float((sel < 0).mean() * 100), float(np.abs(sel).mean())
        if k in DIRECTIONAL:
            p = pm.pred[name][k]; ok = ~(np.isnan(p) | np.isnan(fwd)); ic = spearman(p, fwd)
            ev_k, wk = float(p[t]) if not np.isnan(p[t]) else np.nan, wt_now[k] / tot
            hit = float((np.sign(p[ok]) == np.sign(fwd[ok])).mean() * 100) if ok.sum() > 12 else np.nan
            ict = ic * math.sqrt(ok.sum() / h) if ok.sum() and not np.isnan(ic) else np.nan
        else:  # risk indicator: IC vs the SIZE of the move
            ok = ~(np.isnan(v) | np.isnan(fwd)); ic = spearman(v, np.abs(fwd))
            ev_k, wk, hit = np.nan, np.nan, np.nan
            ict = ic * math.sqrt(ok.sum() / h) if ok.sum() and not np.isnan(ic) else np.nan
        reads.append({"key": k, "label": LABELS[k], "role": "direction" if k in DIRECTIONAL else "risk",
                      "value": float(cur) if not np.isnan(cur) else np.nan, "percentile": pct, "ev_bp": ev_k,
                      "ic_oos": ic, "ic_t": ict, "hit_oos": hit, "weight": wk,
                      "bucket_mean": bm, "bucket_p_fall": bp, "bucket_abs": ba, "bucket_n": bn})

    ev = float(comp[t]) if not np.isnan(comp[t]) else 0.0
    sig_base = float(pm.sig[name][t])
    mult = float(pm.risk_mult[name][t]) if not np.isnan(pm.risk_mult[name][t]) else 1.0
    sig = sig_base * mult
    carry_ann = float(data["carry"][t]) if not np.isnan(data["carry"][t]) else 0.0
    dv01 = NOTIONAL * inst.duration * 1e-4
    carry_eq = carry_ann / 1e4 * NOTIONAL * h / 12 / dv01
    ok = ~(np.isnan(comp) | np.isnan(fwd))
    comp_ic = spearman(comp, fwd)
    comp_t = comp_ic * math.sqrt(ok.sum() / h) if ok.sum() and not np.isnan(comp_ic) else np.nan
    comp_hit = float((np.sign(comp[ok]) == np.sign(fwd[ok])).mean() * 100) if ok.sum() > 12 else np.nan

    total = -ev + carry_eq
    edge = total / sig if sig > 0 else 0.0
    full_dv01 = RISK_BUDGET / sig if sig > 0 else 0.0

    # historical analogues on the full indicator profile
    with np.errstate(all="ignore"), _quiet():
        Z = np.vstack([pm.z[name][k] for k in INDICATORS]).T
        cur = Z[t]; use = ~np.isnan(cur)
        past = np.flatnonzero(~np.isnan(fwd)); past = past[past <= t - h]
        dist = np.array([np.sqrt(np.nanmean((Z[s, use] - cur[use]) ** 2)) for s in past])
    analogues = []
    for j in np.argsort(dist):
        s = past[j]
        if np.isnan(dist[j]) or any(abs(s - a["i"]) < 6 for a in analogues): continue
        analogues.append({"i": int(s), "date": str(dates[s])[:7], "fwd_bp": float(fwd[s]), "level_bp": float(x[s])})
        if len(analogues) == 8: break
    an_mean = float(np.mean([a["fwd_bp"] for a in analogues])) if analogues else np.nan

    scen = [{"name": f"Bull ({inst.falls_side}) 10%", "d_bp": ev - Z90 * sig, "prob": 10, "months": h},
            {"name": "Base (model composite)", "d_bp": ev, "prob": 80, "months": h},
            {"name": f"Bear ({inst.falls_side}) 10%", "d_bp": ev + Z90 * sig, "prob": 10, "months": h},
            {"name": "Historical analogues (avg of 8)", "d_bp": an_mean, "prob": None, "months": h}]
    for r in stress_rows or []:
        d = _stress_map(name, r, stress_rows)
        if d is not None:
            tag = "12m" if r["kind"] == "macro" else "episode replay"
            scen.append({"name": f"Stress: {r['scenario']} ({tag})", "d_bp": d, "prob": None, "months": 12})
    seen, out = set(), []
    for s in scen:
        if s["name"] in seen or s["d_bp"] is None or np.isnan(s["d_bp"]): continue
        seen.add(s["name"]); s["pnl_falls_side"] = (-s["d_bp"] + carry_eq * s["months"] / h) * dv01; out.append(s)

    return {
        "name": name, "kind": inst.kind, "country": inst.country, "asof": str(dates[t])[:7],
        "level_bp": float(x[t]), "falls_side": inst.falls_side, "rises_side": inst.rises_side,
        "duration": inst.duration, "dv01_per_10m": dv01, "horizon_m": h,
        "sigma_base_bp": sig_base, "risk_mult": mult, "sigma_bp": sig,
        "regime_mult": float(pm.regime_mult[name][t]) if not np.isnan(pm.regime_mult[name][t]) else 1.0,
        "carry_bp_yr": carry_ann, "carry_eq_bp": carry_eq,
        "policy_pricing_bp": float(data["policy_pricing"][t]) if not np.isnan(data["policy_pricing"][t]) else None,
        "ev_bp": ev, "ev_total_bp": total, "ev_pnl": total * dv01,
        "edge_direction": (-ev / sig) if sig > 0 else 0.0, "edge_carry": (carry_eq / sig) if sig > 0 else 0.0,
        "p_fall": _phi(-ev / sig) * 100 if sig > 0 else np.nan, "edge": edge,
        "model_side": inst.falls_side if edge > 0 else inst.rises_side,
        "full_risk_dv01": full_dv01, "model_dv01": full_dv01 * min(abs(edge) / 0.5, 1.0),
        "composite_ic": comp_ic, "composite_ic_t": comp_t, "composite_hit": comp_hit,
        "indicators": reads, "scenarios": out, "analogues": analogues,
        "fair_value": data.get("_fv"),
        "history": {"dates": [str(d)[:7] for d in dates], "x": _l(x), "composite": _l(comp), "fwd": _l(fwd),
                    "fv_lasso": _l(data["_fv_wf"]["fv_lasso"]) if "_fv_wf" in data else None,
                    "fv_factor": _l(data["_fv_wf"]["fv_factor"]) if "_fv_wf" in data else None,
                    "sigma": _l(pm.sig[name] * np.nan_to_num(pm.risk_mult[name], nan=1.0))},
    }


def _l(a): return [None if np.isnan(v) else round(float(v), 2) for v in a]


def _stress_map(name: str, r: dict, rows: list) -> float | None:
    """Map a country stress result (move in its sovereign metric) onto an instrument."""
    get = lambda c: next((q["d_sov"] for q in rows if q["scenario"] == r["scenario"] and q["country"] == c), None)
    if name == "FR-IT":
        if r["country"] != "FR": return None
        fr, it = get("FR"), get("IT")
        return fr - it if fr is not None and it is not None else None
    if r["country"] != INSTRUMENTS[name].country: return None
    if name in ("IT-DE", "FR-DE", "UK 10Y", "US 10Y", "JP 10Y", "UK-DE", "US-DE"):
        return r["d_sov"]           # Bund assumed unchanged for X-DE
    return None                     # curves / periphery: not mapped


def _fv_evidence(ind, dates):
    from .fairvalue import evidence
    store = {n: (d["x"], d["_fv_wf"]) for n, d in ind.items() if "_fv_wf" in d}
    return evidence(store, dates, HOLDOUT_START) if store else None


def _overlap_share(r: dict) -> float | None:
    """Share of the direction EV that comes from the overlapping level/momentum indicators
    (config.OVERLAP_GROUP), counting only contributions that point the same way as the total."""
    from . import config as C
    ev = r["ev_bp"]
    if not ev:
        return None
    parts = {d["key"]: d["ev_bp"] for d in r["indicators"]
             if d["role"] == "direction" and d["weight"] and d["ev_bp"] == d["ev_bp"]}
    same = {k: v for k, v in parts.items() if np.sign(v) == np.sign(ev)}
    tot = sum(abs(v) for v in same.values())
    return float(sum(abs(v) for k, v in same.items() if k in C.OVERLAP_GROUP) / tot) if tot else None


def _strength_pctl(series: dict, key: str, now: float) -> float:
    """Percentile of |now| among every past month's |value| of `key`, pooled across instruments."""
    h = np.concatenate([np.abs(s[key][~np.isnan(s[key])]) for s in series.values()])
    return float((h < abs(now)).mean() * 100) if len(h) else np.nan


def _view_1m(ind: dict, dates: np.ndarray, res: dict) -> dict:
    """One-month view, only for instruments whose data is current (latest month on the panel):
    monthly-only series (euro spreads from ECB averages) would be stale for a 1-month call."""
    from . import conviction as CV
    pm1 = PooledModel.fit(ind, h=1)
    series1 = CV.signal_series(pm1, ind, 1)
    cal1 = CV.calibrate(series1, dates, HOLDOUT_START)
    latest = max(r["asof"] for r in res.values())
    out = {}
    for n, d in ind.items():
        inst = INSTRUMENTS[n]
        if res[n]["asof"] != latest:
            out[n] = {"available": False, "reason": f"data only to {res[n]['asof']} (monthly source)"}
            continue
        t = int(np.flatnonzero(~np.isnan(d["x"]) & ~np.isnan(d["vol"]))[-1])
        sig = float(pm1.sig[n][t] * np.nan_to_num(pm1.risk_mult[n][t], nan=1.0))
        ev = float(np.nan_to_num(pm1.comp[n][t]))
        carry = float(np.nan_to_num(d["carry"][t])) / 12 / inst.duration
        edge = (-ev + carry) / sig if sig > 0 else 0.0
        cv = CV.today(n, edge, series1, cal1)
        out[n] = {"available": True, "ev_bp": ev, "carry_bp": carry, "sigma_bp": sig, "edge": edge,
                  "side": inst.falls_side if edge > 0 else inst.rises_side, "tier": cv["tier"], "pctl": cv["pctl"],
                  "validated": CV.validated(cv["tier"], cal1)}
    return {"by_inst": out, "table_holdout": cal1["table_holdout"]}


def analyse_all(ind: dict, dates: np.ndarray, stress_rows: list | None = None):
    from . import conviction as CV
    HOLDOUT_IDX[0] = int(np.searchsorted(dates, np.datetime64(HOLDOUT_START + "-01", "D")))
    pm = PooledModel.fit(ind)
    res = {n: analyse(n, d, pm, dates, stress_rows) for n, d in ind.items()}
    series = CV.signal_series(pm, ind, H)
    cal = CV.calibrate(series, dates, HOLDOUT_START)
    for n in res:
        res[n]["conviction"] = CV.today(n, res[n]["edge"], series, cal)
        res[n]["conviction"]["driver"] = CV.driver(res[n])
        res[n]["conviction"]["validated"] = CV.validated(res[n]["conviction"]["tier"], cal)
        res[n]["direction_pctl"] = _strength_pctl(series, "edge_direction", res[n]["edge_direction"])
        res[n]["carry_pctl"] = _strength_pctl(series, "edge_carry", res[n]["edge_carry"])
        res[n]["overlap_share"] = _overlap_share(res[n])
    v1 = _view_1m(ind, dates, res)
    for n in res:
        res[n]["view_1m"] = v1["by_inst"][n]
    res = dict(sorted(res.items(), key=lambda kv: -np.nan_to_num(kv[1]["conviction"]["pctl"])))
    meta = {"league": pm.league, "risk_ic": pm.risk_ic,
            "risk_beta": dict(zip(["intercept"] + RISK_FEATURES, pm.risk_beta.tolist())),
            "holdout_start": HOLDOUT_START, "combine": "sum of positive-IC indicator forecasts",
            "calibration_1m_holdout": v1["table_holdout"],
            "fv_evidence": _fv_evidence(ind, dates),
            "calibration": {"table": cal["table"], "table_dev": cal["table_dev"], "table_holdout": cal["table_holdout"], "since": cal["since"], "n_signals": cal["n_signals"],
                            "tiers": CV.TIERS,
                            "edge_quantiles": np.quantile(cal["sorted_abs_edge"], np.linspace(0, 1, 201)).tolist()}}
    return res, meta
