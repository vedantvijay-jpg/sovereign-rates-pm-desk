"""Shock-transmission models.

1. VAR(1) on [d sovereign stress, d bank stress] with Cholesky impulse responses,
   estimated on the 2008-13 Eurozone-crisis window vs the full sample. The
   off-diagonal coefficients ARE the doom loop: sovereign -> bank and bank -> sovereign.
2. Macro stress-test regression: 12-month change in the sovereign metric on changes
   in vital economic data (policy rate, inflation, unemployment, debt/GDP, growth).
   Per-country OLS shrunk toward a pooled estimate (ridge), Newey-West standard errors.
3. Bank balance-sheet transmission: yield shock -> mark-to-market loss on the
   domestic sovereign book -> CET1 depletion, with VAR-based feedback amplification.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from . import config as C
from .analytics import bank_stress_index, diff, sov_metric
from .data import Panel


# ============================================================ VAR(1)
@dataclass
class VAR1:
    c: np.ndarray        # intercept (k,)
    A: np.ndarray        # (k,k): Y_t = c + A Y_{t-1} + e
    sigma: np.ndarray    # residual covariance
    resid: np.ndarray
    n: int
    labels: tuple

    @classmethod
    def fit(cls, Y: np.ndarray, labels=("sov", "bank")) -> "VAR1":
        Y = Y[~np.isnan(Y).any(1)]
        X = np.column_stack([np.ones(len(Y) - 1), Y[:-1]])
        B, *_ = np.linalg.lstsq(X, Y[1:], rcond=None)
        E = Y[1:] - X @ B
        S = E.T @ E / (len(E) - X.shape[1])
        return cls(B[0], B[1:].T, S, E, len(E), labels)

    def irf(self, h: int = 12, cumulative: bool = True, A: np.ndarray | None = None) -> np.ndarray:
        """Orthogonalised IRF: out[t, response, shock] (Cholesky, sov ordered first)."""
        A = self.A if A is None else A
        P = np.linalg.cholesky(self.sigma)
        out = np.empty((h + 1, len(A), len(A)))
        M = np.eye(len(A))
        for t in range(h + 1):
            out[t] = M @ P
            M = A @ M
        return np.cumsum(out, 0) if cumulative else out

    def irf_bands(self, Y, h=12, reps=300, q=(0.16, 0.84), seed=0):
        """Residual-bootstrap confidence bands for the cumulative IRF."""
        rng = np.random.default_rng(seed)
        Y = Y[~np.isnan(Y).any(1)]
        draws = np.empty((reps, h + 1, 2, 2))
        for r in range(reps):
            E = self.resid[rng.integers(0, self.n, self.n)]
            Ys = np.empty_like(Y); Ys[0] = Y[0]
            for t in range(1, len(Y)):
                Ys[t] = self.c + self.A @ Ys[t - 1] + E[t - 1]
            draws[r] = VAR1.fit(Ys).irf(h)
        return np.quantile(draws, q, axis=0)

    def amplification(self, h: int = 24) -> float:
        """Long-run sovereign response to its own shock WITH vs WITHOUT the
        bank-feedback channel (cross terms zeroed). >1 = doom-loop amplification."""
        full = self.irf(h)[-1, 0, 0]
        A0 = np.diag(np.diag(self.A))
        no_fb = self.irf(h, A=A0)[-1, 0, 0]
        return float(full / no_fb) if no_fb else np.nan


def var_data(M: Panel, c: str) -> np.ndarray:
    bsi, _ = bank_stress_index(M, c, "M")
    return np.column_stack([diff(sov_metric(M, c)), diff(bsi)])


def fit_transmission(M: Panel, c: str, h: int = 12, bands: bool = True) -> dict:
    Y = var_data(M, c)  # computed on the full history (rolling z-scores need it)
    out = {}
    for regime, (a, b) in {"crisis": C.CRISIS, "full": (None, None)}.items():
        m = np.ones(len(M.dates), bool)
        if a:
            m = (M.dates >= np.datetime64(a, "D")) & (M.dates <= np.datetime64(b, "D"))
        Yw = Y[m]
        if (~np.isnan(Yw).any(1)).sum() < 30:
            continue
        v = VAR1.fit(Yw)
        irf = v.irf(h)
        out[regime] = dict(model=v, irf=irf, amp=v.amplification(),
                           bands=v.irf_bands(Yw, h) if bands else None,
                           # 12m cumulative responses, rescaled to intuitive shock sizes:
                           sov_to_bank=irf[-1, 1, 0] / irf[0, 0, 0] * 100,  # z per 100bp sov shock
                           bank_to_sov=irf[-1, 0, 1] / irf[0, 1, 1])        # bp per 1z bank shock
    return out


# ============================================================ macro stress regression
FACTORS = ["POLICY", "CPI", "UNEMP", "DEBT", "GDP"]
FACTOR_LABEL = {"POLICY": "3M rate (pp)", "CPI": "Inflation (pp)", "UNEMP": "Unemployment (pp)",
                "DEBT": "Debt/GDP (pp)", "GDP": "Real GDP growth (pp)"}


def _design(M: Panel, c: str, k: int = 12, start="1999-01"):
    W = M.window(start)
    y = diff(sov_metric(W, c), k)
    X = np.column_stack([diff(W[f"{f} {c}"], k) for f in FACTORS])
    ok = ~(np.isnan(y) | np.isnan(X).any(1))
    return X[ok], y[ok], W.dates[ok]


def newey_west(X, e, lags=12):
    n = len(e)
    Xe = X * e[:, None]
    S = Xe.T @ Xe
    for l in range(1, lags + 1):
        w = 1 - l / (lags + 1)
        G = Xe[l:].T @ Xe[:-l]
        S += w * (G + G.T)
    XtXi = np.linalg.inv(X.T @ X)
    return np.sqrt(np.diag(XtXi @ S @ XtXi))


SIGNS = {"POLICY": 1, "CPI": 1, "UNEMP": 1, "DEBT": 1, "GDP": -1}
# Literature prior for the fiscal channel (bp per pp of debt/GDP). Time-series data
# get this sign wrong because debt jumps in recessions when central banks ease.
# Euro members (no own central bank) are priced more steeply than own-currency issuers.
DEBT_PRIOR = {"IT": 4.0, "FR": 3.0, "UK": 1.5, "US": 1.0, "JP": 0.5}


@dataclass
class StressModel:
    beta: dict          # country -> coefficients (with intercept first)
    se: dict
    r2: dict
    pooled: np.ndarray
    n: dict
    restricted: dict

    @classmethod
    def fit(cls, M: Panel, shrink: float = 0.5) -> "StressModel":
        data = {c: _design(M, c) for c in C.COUNTRIES}
        add1 = lambda X: np.column_stack([np.ones(len(X)), X])
        Xp = np.vstack([add1(d[0]) for d in data.values()])
        yp = np.concatenate([d[1] for d in data.values()])
        pooled, *_ = np.linalg.lstsq(Xp, yp, rcond=None)
        beta, se, r2, n, restricted = {}, {}, {}, {}, {}
        for c, (X, y, _) in data.items():
            X1 = add1(X)
            prior = pooled.copy()
            prior[1 + FACTORS.index("DEBT")] = DEBT_PRIOR[c]
            fixed: dict[int, float] = {}
            for _ in range(len(FACTORS)):  # sign-restricted ridge toward the prior
                free = [j for j in range(X1.shape[1]) if j not in fixed]
                yf = y - sum(X1[:, j] * v for j, v in fixed.items()) if fixed else y
                Xf = X1[:, free]
                XtX = Xf.T @ Xf
                lam = shrink * np.trace(XtX) / XtX.shape[0]
                L = lam * np.eye(len(free)); L[0, 0] = 0  # don't shrink intercept
                bf = np.linalg.solve(XtX + L, Xf.T @ yf + L @ prior[free])
                b = np.empty(X1.shape[1]); b[free] = bf
                for j, v in fixed.items(): b[j] = v
                bad = [j for j in free[1:] if np.sign(b[j]) == -SIGNS[FACTORS[j - 1]] and b[j] != 0]
                if not bad: break
                for j in bad:  # wrong sign -> pin to the prior if it has the right sign, else 0
                    pv = prior[j]
                    fixed[j] = pv if np.sign(pv) == SIGNS[FACTORS[j - 1]] else 0.0
            e = y - X1 @ b
            beta[c], se[c], n[c] = b, newey_west(X1, e), len(y)
            r2[c] = 1 - (e @ e) / ((y - y.mean()) @ (y - y.mean()))
            restricted[c] = {FACTORS[j - 1] for j in fixed}
        return cls(beta, se, r2, pooled, n, restricted)

    def predict(self, c: str, shock: dict) -> float:
        """Change in sovereign metric (bp) for a 12m macro shock {factor: pp}."""
        x = np.array([shock.get(f, 0.0) for f in FACTORS])
        return float(self.beta[c][1:] @ x)  # intercept = drift, excluded from shock


# ============================================================ balance sheet
def calibrate_bank_book(M: Panel) -> dict:
    """Replace the assumed sovereign share of bank assets with ECB BSI data where available
    (domestic government debt held by domestic MFIs excl. NCB / total MFI assets)."""
    used = {}
    for c in C.BANK_BOOK:
        k = f"HOMEBIAS {c}"
        if k in M:
            d, v = M.last_valid(k)
            if not np.isnan(v):
                C.BANK_BOOK[c]["sov_share"] = float(v) / 100
                C.BANK_BOOK[c]["sov_share_source"] = f"ECB BSI {str(d)[:7]}"
                used[c] = float(v)
    return used


def cet1_hit(c: str, dy_bp: float) -> float:
    """CET1 ratio depletion (pp) from a parallel yield move on the domestic sovereign book."""
    b = C.BANK_BOOK[c]
    loss_over_assets = b["sov_share"] * b["duration"] * dy_bp / 1e4 * b["fv_share"]
    return 100 * loss_over_assets / b["rwa_density"]


def breakeven_shock(c: str) -> float:
    """Yield shock (bp) that pushes CET1 down to the regulatory floor."""
    return (C.BANK_BOOK[c]["cet1"] - C.CET1_FLOOR) / cet1_hit(c, 1.0)


# ============================================================ scenarios
MACRO_SCENARIOS = {
    "Fiscal slippage": {"DEBT": 8.0, "GDP": -1.0, "UNEMP": 0.5},
    "Stagflation": {"CPI": 3.0, "POLICY": 1.5, "GDP": -2.0, "UNEMP": 1.5},
    "Recession + cuts": {"GDP": -3.0, "UNEMP": 2.5, "POLICY": -2.0, "CPI": -1.5, "DEBT": 6.0},
    "Inflation re-acceleration": {"CPI": 2.0, "POLICY": 1.0},
}
HISTORICAL_SCENARIOS = {  # replay each country's own move over the window
    "2011 Eurozone crisis": C.EZ_CRISIS_EPISODE,
    "2022 Gilt / LDI": ("2022-07", "2022-10"),
    "2022-23 global rates shock": ("2021-12", "2023-10"),
}


def historical_move(M: Panel, c: str, a: str, b: str) -> float:
    s = sov_metric(M, c)
    ia = np.searchsorted(M.dates, np.datetime64(a, "D"))
    ib = np.searchsorted(M.dates, np.datetime64(b, "D"))
    return float(s[ib] - s[ia])


def run_stress(M: Panel, sm: StressModel, trans: dict, scenarios: dict | None = None,
               feedback: bool = True) -> list[dict]:
    """Run every scenario through: macro -> sovereign metric -> doom-loop
    feedback -> bank CET1."""
    rows = []
    macro = MACRO_SCENARIOS if scenarios is None else scenarios
    allsc = [(n, "macro", s) for n, s in macro.items()]
    if scenarios is None:
        allsc += [(n, "historical", w) for n, w in HISTORICAL_SCENARIOS.items()]
    for name, kind, spec in allsc:
        for c in C.COUNTRIES:
            d0 = sm.predict(c, spec) if kind == "macro" else historical_move(M, c, *spec)
            amp = trans.get(c, {}).get("crisis", {}).get("amp", 1.0)
            # historical moves already contain the feedback that happened
            amp = float(np.clip(amp, 1.0, 2.0)) if (feedback and kind == "macro") else 1.0
            d = d0 * amp
            # bank losses come from the yield on the bonds held: for euro members,
            # assume Bund unchanged so dyield = dspread
            hit = cet1_hit(c, max(d, 0.0))
            cet1 = C.BANK_BOOK[c]["cet1"] - hit
            rows.append(dict(scenario=name, kind=kind, country=c, d_sov_direct=d0,
                             amplifier=amp, d_sov=d, cet1_hit=hit, cet1_after=cet1,
                             breach=cet1 < C.CET1_FLOOR))
    return rows
