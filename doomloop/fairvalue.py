"""Fair-value (FV) models: where *should* each instrument trade given fundamentals?

Two walk-forward estimators on a common set of ~20 candidate macro/market drivers:

  LASSO   L1-penalised regression: keeps only the drivers that matter for this instrument
          and shrinks the rest to exactly zero. Penalty chosen by time-ordered validation
          (train on the older part of the window, test on the most recent 24 months).
  FACTOR  macro factor model: principal components of the standardised drivers (common
          "global rates", "euro stress", "growth/inflation" factors), k = enough to explain
          80% of their variance (max 4), then OLS of the level on those factors.

Both are fitted on a rolling 10-year window using only data up to month t, refitted every
quarter (coefficients held in between), so every historical FV is genuinely out of sample.

From the FV we derive: the gap (level - FV, bp; positive = cheap for the receive side),
its mean-reversion speed (AR(1) of in-window residuals -> half-life) and the implied
convergence over the next 3 months: -gap * (1 - phi^3).

Euro spreads to Bunds use each driver as the country-minus-Germany differential
(policy rates are shared, so those use the euro level); FR-IT uses France minus Italy.
"""
from __future__ import annotations

import math

import numpy as np

from . import config as C
from .analytics import _quiet, diff

WINDOW, MIN_OBS, REFIT, CV_EVERY, VAL, H = 120, 60, 3, 12, 24, 3
CV_FOLDS, FOLD_LEN = 4, 12      # rolling-origin CV: 4 consecutive 12-month validation blocks
N_LAMBDA, MAX_K, VAR_TARGET = 10, 4, 0.80

DRIVER_LABELS = {
    "policy": "Policy rate", "pricing": "Policy pricing (short yield − policy)",
    "cpi": "Inflation (y/y)", "cpi_mom": "Inflation momentum (6m Δ)",
    "unemp": "Unemployment", "unemp_chg": "Unemployment (12m Δ)", "gdp": "Real GDP growth",
    "debt": "Debt/GDP", "deficit": "Deficit/GDP", "bank_stress": "Bank stress",
    "home_bias": "Bank home bias", "target2": "TARGET2 balance", "epu": "Policy uncertainty",
    "vix": "VIX", "move": "MOVE", "bund10": "Bund 10Y", "ust10": "UST 10Y",
}


# ============================================================ drivers
def drivers(P, inst, mon: dict) -> dict[str, np.ndarray]:
    n = len(P.dates)
    nan = np.full(n, np.nan)
    col = lambda k: P[k] if k in P else nan
    euro_spread = inst.kind == "spread" and inst.legs[1] == "DE 10Y" and inst.country in C.EURO
    if inst.name == "FR-IT":
        a, b = "FR", "IT"
    elif euro_spread:
        a, b = inst.country, "DE"
    else:
        a, b = inst.country, None
    g = (lambda v: col(f"{v} {a}") - col(f"{v} {b}")) if b else (lambda v: col(f"{v} {a}"))
    own = inst.country if inst.country != "DE" else "DE"

    with np.errstate(all="ignore"):
        d = {
            "policy": col(f"POLICY {'DE' if inst.ccy == 'EUR' else own}"),
            "cpi": g("CPI"), "cpi_mom": diff(g("CPI"), 6),
            "unemp": g("UNEMP"), "unemp_chg": diff(g("UNEMP"), 12), "gdp": g("GDP"),
            "debt": g("DEBT"), "deficit": g("DEFICIT"),
            "home_bias": g("HOMEBIAS") if (a in C.HOME_BIAS_COUNTRIES and (b is None or b in C.HOME_BIAS_COUNTRIES)) else nan,
            "target2": (g("TARGET2") / 1e5) if a in C.HOME_BIAS_COUNTRIES else nan,
            "epu": (np.log(col(f"EPU {a}")) - (np.log(col(f"EPU {b}")) if b else 0)),
            "vix": np.log(col("VIX")), "move": np.log(col("MOVE")),
        }
        src = (a, b) if inst.name == "FR-IT" else (inst.doom_from or (inst.country,))
        if inst.name == "FR-IT":
            d["bank_stress"] = mon["FR"]["bsi"] - mon["IT"]["bsi"]
        else:
            with _quiet():   # all-NaN months -> NaN (no warning spam)
                d["bank_stress"] = np.nanmean(np.vstack([mon[c]["bsi"] for c in src if c in mon]), 0)
        short = C.POLICY_PRICING_TENOR[inst.ccy]
        if short not in inst.legs:   # avoid building the instrument out of its own legs
            pol = P["POLICY DE"] if inst.ccy == "EUR" else P[f"POLICY {inst.ccy}"]
            d["pricing"] = 100 * (P[short] - pol)
        for k, c_ in (("bund10", "DE 10Y"), ("ust10", "US 10Y")):
            if c_ not in inst.legs:
                d[k] = col(c_)
    return {k: v for k, v in d.items() if np.isfinite(v).sum() > 24}


# ============================================================ estimators (numpy)
def lasso_cd(X, y, lam, w=None, iters=300, tol=1e-6):
    """min (1/2n)||y - Xw||^2 + lam*||w||_1 by coordinate descent on the Gram matrix.
    X standardised (columns mean 0, var 1), y centred."""
    n, p = X.shape
    G = X.T @ X / n; c = X.T @ y / n
    w = np.zeros(p) if w is None else w.copy()
    cols = range(p)
    if C.FIXES.get("lasso_zero_variance"):   # P2: an all-zero (constant) column has no effect -> 0, not 0/0
        live = np.diag(G) > 1e-12
        w[~live] = 0.0
        cols = np.flatnonzero(live)
    for _ in range(iters):
        delta = 0.0
        for j in cols:
            rho = c[j] - G[j] @ w + G[j, j] * w[j]
            new = np.sign(rho) * max(abs(rho) - lam, 0.0) / G[j, j]
            delta = max(delta, abs(new - w[j])); w[j] = new
        if delta < tol:
            break
    return w


def lasso_path(X, y, lams):
    out, w = [], None
    for lam in lams:                      # warm start from the previous (larger) lambda
        w = lasso_cd(X, y, lam, w); out.append(w.copy())
    return out


def choose_lambda(X, y) -> float:
    """Rolling-origin CV: for each of the last CV_FOLDS 12-month blocks, fit on everything
    before it (minus an H-month gap) and score on the block. Lambda is expressed relative
    to each fold's lambda_max so folds are comparable; pick the best average MSE."""
    n = len(y)
    rel = np.logspace(0, -2.5, N_LAMBDA)
    errs = np.zeros(N_LAMBDA); used = 0
    for f in range(CV_FOLDS):
        va_end = n - f * FOLD_LEN; va_start = va_end - FOLD_LEN; tr_end = va_start - H
        if tr_end < 36:
            break
        Xtr, ytr = X[:tr_end], y[:tr_end]
        mu, sd = Xtr.mean(0), Xtr.std(0); sd[sd == 0] = 1
        ym = ytr.mean(); Ztr = (Xtr - mu) / sd
        lam_max = np.max(np.abs(Ztr.T @ (ytr - ym))) / len(ytr)
        for i, w in enumerate(lasso_path(Ztr, ytr - ym, lam_max * rel)):
            pred = ym + ((X[va_start:va_end] - mu) / sd) @ w
            errs[i] += np.mean((y[va_start:va_end] - pred) ** 2)
        used += 1
    Z = (X - X.mean(0)) / np.where(X.std(0) == 0, 1, X.std(0))
    lam_max_full = np.max(np.abs(Z.T @ (y - y.mean()))) / n
    return float(lam_max_full * rel[int(np.argmin(errs))]) if used else float(lam_max_full * rel[-1])


def _ar1(e: np.ndarray) -> float:
    e = e[~np.isnan(e)]
    if len(e) < 24:
        return np.nan
    a, b = e[:-1] - e[:-1].mean(), e[1:] - e[1:].mean()
    return float(np.clip((a @ b) / (a @ a), 0.0, 0.99))


# ============================================================ walk-forward FV
def walk_forward(x: np.ndarray, D: dict, dates) -> dict:
    names = list(D)
    F = np.column_stack([D[k] for k in names]) if names else np.empty((len(x), 0))
    n = len(x)
    fv_l, fv_f = np.full(n, np.nan), np.full(n, np.nan)
    lam, last = None, None
    for t in range(n):
        if np.isnan(x[t]):
            continue
        refit = last is None or (t - last["t"]) >= REFIT
        if refit:
            lo = max(0, t - WINDOW + 1)
            rows = np.arange(lo, t + 1); rows = rows[~np.isnan(x[rows])]
            if len(rows) < MIN_OBS:
                continue
            W = F[rows]
            use = (np.isfinite(W).mean(0) >= 0.9) & np.isfinite(F[t])
            if use.sum() < 2:
                continue
            Wu = W[:, use]
            mu = np.nanmean(Wu, 0); Wu = np.where(np.isnan(Wu), mu, Wu)
            sd = Wu.std(0); keep = sd > 1e-9
            if keep.sum() < 2:
                continue
            idx = np.flatnonzero(use)[keep]; Wu, mu, sd = Wu[:, keep], mu[keep], sd[keep]
            Z = (Wu - mu) / sd; y = x[rows]; ym = y.mean()
            if lam is None or (t - last.get("t_cv", -999)) >= CV_EVERY:
                lam = choose_lambda(Wu, y); t_cv = t
            else:
                t_cv = last["t_cv"]
            w = lasso_cd(Z, y - ym, lam)
            # factor model: PCA on the standardised drivers
            U, S, Vt = np.linalg.svd(Z, full_matrices=False)
            ev = S ** 2 / (S ** 2).sum()
            k = int(min(MAX_K, np.searchsorted(np.cumsum(ev), VAR_TARGET) + 1))
            Vk = Vt[:k].T
            scores = Z @ Vk
            beta, *_ = np.linalg.lstsq(np.column_stack([np.ones(len(y)), scores]), y, rcond=None)
            res_l = y - (ym + Z @ w)
            res_f = y - np.column_stack([np.ones(len(y)), scores]) @ beta
            sst = ((y - ym) ** 2).sum()
            last = dict(t=t, t_cv=t_cv, idx=idx, mu=mu, sd=sd, w=w, ym=ym, lam=lam, Vk=Vk, beta=beta,
                        k=k, ev=ev[:k], phi_l=_ar1(res_l), phi_f=_ar1(res_f),
                        r2_l=1 - (res_l @ res_l) / sst, r2_f=1 - (res_f @ res_f) / sst,
                        window=(str(dates[rows[0]])[:7], str(dates[rows[-1]])[:7]))
        if last is None:
            continue
        z = F[t, last["idx"]]
        z = np.where(np.isnan(z), last["mu"], z)
        z = (z - last["mu"]) / last["sd"]
        fv_l[t] = last["ym"] + z @ last["w"]
        fv_f[t] = np.concatenate([[1.0], z @ last["Vk"]]) @ last["beta"]
    return {"names": names, "fv_lasso": fv_l, "fv_factor": fv_f,
            "gap_lasso": x - fv_l, "gap_factor": x - fv_f, "last": last, "F": F}


def summary(x: np.ndarray, wf: dict, dates) -> dict | None:
    """Today's FV readings, convergence EV, drivers and 12m attribution (lasso)."""
    L = wf["last"]
    t = int(np.flatnonzero(~np.isnan(x) & ~np.isnan(wf["fv_lasso"]))[-1]) if np.isfinite(wf["fv_lasso"]).any() else None
    if L is None or t is None:
        return None
    names = [wf["names"][i] for i in L["idx"]]
    zt = lambda tt: (np.where(np.isnan(wf["F"][tt, L["idx"]]), L["mu"], wf["F"][tt, L["idx"]]) - L["mu"]) / L["sd"]
    z_now, z_12 = zt(t), zt(max(t - 12, 0))
    drivers_ = sorted([{"key": k, "label": DRIVER_LABELS.get(k, k), "coef_bp_per_sd": float(w),
                        "z_now": float(z), "contrib_bp": float(w * z), "chg12_bp": float(w * (z - z12))}
                       for k, w, z, z12 in zip(names, L["w"], z_now, z_12) if abs(w) > 1e-9],
                      key=lambda d: -abs(d["contrib_bp"]))
    loads = []
    for j in range(L["k"]):
        v = L["Vk"][:, j]; top = np.argsort(-np.abs(v))[:3]
        loads.append({"factor": j + 1, "var_share": float(L["ev"][j]),
                      "top": [f"{DRIVER_LABELS.get(names[i], names[i])} ({v[i]:+.2f})" for i in top]})
    out = {"asof": str(dates[t])[:7], "level": float(x[t]), "window": L["window"], "refit": str(dates[L["t"]])[:7],
           "n_candidates": len(wf["names"]), "n_used": len(names), "n_selected": len(drivers_),
           "lambda": L["lam"], "drivers": drivers_, "factors": loads,
           "fv_12m_change_lasso": float(wf["fv_lasso"][t] - wf["fv_lasso"][max(t - 12, 0)])
           if not np.isnan(wf["fv_lasso"][max(t - 12, 0)]) else None}
    for m, key, phi, r2 in (("lasso", "fv_lasso", L["phi_l"], L["r2_l"]), ("factor", "fv_factor", L["phi_f"], L["r2_f"])):
        fv = float(wf[key][t]); gap = float(x[t] - fv)
        hl = math.log(0.5) / math.log(phi) if phi and 0 < phi < 1 else None
        out[m] = {"fv": fv, "gap": gap, "phi": phi, "half_life_m": hl, "r2_window": float(r2),
                  "conv_3m_bp": -gap * (1 - phi ** H) if phi == phi else None}
    return out


def evidence(store: dict, dates, holdout_start: str) -> dict:
    """Pooled out-of-sample test: does a gap (vol-scaled) predict the next h-month move?
    Negative IC = gaps close toward FV (as FV theory says); positive = they keep widening."""
    from .analytics import rolling
    from .ev import forward_change, spearman
    ho = dates >= np.datetime64(holdout_start + "-01", "D")
    out = {}
    for m in ("lasso", "factor"):
        out[m] = {}
        for h in (1, 3, 6, 12):
            P, F, Hm = [], [], []
            for x, wf in store.values():
                sig = rolling(diff(x), 12, "std", 8) * np.sqrt(h)
                with np.errstate(all="ignore"):
                    P.append(wf["gap_" + m] / sig); F.append(forward_change(x, h) / sig)
                Hm.append(ho)
            P, F, Hm = np.concatenate(P), np.concatenate(F), np.concatenate(Hm)
            out[m][h] = {"all": spearman(P, F), "pre": spearman(P[~Hm], F[~Hm]), "holdout": spearman(P[Hm], F[Hm])}
    return out
