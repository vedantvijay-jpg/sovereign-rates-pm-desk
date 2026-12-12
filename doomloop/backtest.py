"""Paper-trading layer: spread-widening / spread-tightening signals on sovereign debt.

Instrument: a DV01-neutral 10Y spread trade, e.g. long BTP / short Bund.
    position +1  = TIGHTENER (long the high-yield leg)  -> profits when spread falls
    position -1  = WIDENER   (short the high-yield leg) -> profits when spread rises

Signal logic (all inputs causal, executed on the NEXT bar - no look-ahead):
  * Mean reversion: spread z-score > +z_entry -> tightener; < -z_entry -> widener.
    Exit when |z| < z_exit; stop out when the move extends past z_stop (regime break).
  * Doom-loop override: bank stress high AND sovereign/bank co-movement high AND
    spread momentum positive -> widener (ride the loop instead of fading it).

P&L per bar = pos[t-1] * (-d spread) * DV01  +  pos[t-1] * carry  -  costs
"""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np

from .analytics import diff, rolling_corr, zscore


@dataclass
class Params:
    lookback: int = 36          # bars for the spread z-score
    z_entry: float = 1.5
    z_exit: float = 0.25
    z_stop: float = 3.0
    doom_filter: bool = True
    stress_z: float = 1.0       # bank-stress index threshold
    corr_min: float = 0.3       # sovereign/bank co-movement threshold
    corr_window: int = 24
    mom_window: int = 3
    notional: float = 10e6      # of the high-yield leg
    duration: float = 8.0       # modified duration of the 10Y leg
    cost_bp: float = 0.5        # round-trip-half cost, bp of spread per unit traded
    ppy: int = 12               # periods per year (12 monthly, 252 daily)

    @property
    def dv01(self) -> float:
        return self.notional * self.duration * 1e-4


@dataclass
class Trade:
    date: str
    action: str     # OPEN / CLOSE / FLIP / STOP
    side: str       # TIGHTENER / WIDENER / FLAT
    spread_bp: float
    z: float
    reason: str
    pnl_closed: float = 0.0


@dataclass
class Result:
    name: str
    dates: np.ndarray
    spread: np.ndarray
    z: np.ndarray
    pos: np.ndarray
    pnl: np.ndarray
    equity: np.ndarray
    bench_equity: np.ndarray
    trades: list = field(default_factory=list)
    metrics: dict = field(default_factory=dict)
    params: Params = field(default_factory=Params)


SIDE = {1: "TIGHTENER", -1: "WIDENER", 0: "FLAT"}


def run(name: str, dates, spread, bsi, p: Params = Params()) -> Result:
    s = np.asarray(spread, float)
    z = zscore(s, p.lookback, max(p.lookback // 2, 10))
    corr = rolling_corr(diff(s), diff(bsi), p.corr_window, p.corr_window // 2)
    mom = diff(s, p.mom_window)
    n = len(s)
    target = np.zeros(n)  # decided at close of t, held over t+1
    trades: list[Trade] = []
    pos, entry_px, entry_why, stopped_side = 0, np.nan, "", 0

    for t in range(n):
        if np.isnan(z[t]) or np.isnan(s[t]):
            target[t] = pos; continue
        doom = (p.doom_filter and bsi[t] > p.stress_z and corr[t] > p.corr_min and mom[t] > 0)
        new, why = pos, ""
        if doom:
            new, why = -1, f"doom loop: bank stress {bsi[t]:.1f}z, corr {corr[t]:.2f}"
        elif pos == -1 and entry_why.startswith("doom"):
            new, why = 0, "doom-loop conditions faded"
        elif pos == 0:
            if z[t] > p.z_entry and stopped_side != 1:
                new, why = 1, f"spread rich vs {p.lookback}-bar mean (z={z[t]:.2f})"
            elif z[t] < -p.z_entry and stopped_side != -1:
                new, why = -1, f"spread tight vs {p.lookback}-bar mean (z={z[t]:.2f})"
        elif pos == 1:
            if z[t] < p.z_exit: new, why = 0, "mean reversion complete"
            elif z[t] > p.z_stop: new, why = 0, "STOP: spread blow-out beyond z_stop"
        elif pos == -1:
            if z[t] > -p.z_exit: new, why = 0, "mean reversion complete"
            elif z[t] < -p.z_stop: new, why = 0, "STOP: spread collapse beyond z_stop"
        # after a stop, wait until z re-crosses zero before re-entering that side
        if why.startswith("STOP"): stopped_side = pos
        if stopped_side and abs(z[t]) < p.z_exit: stopped_side = 0

        if new != pos:
            closed = 0.0
            if pos != 0:
                closed = pos * (entry_px - s[t]) * p.dv01
            action = ("STOP" if why.startswith("STOP") else
                      "CLOSE" if new == 0 else "OPEN" if pos == 0 else "FLIP")
            trades.append(Trade(str(dates[t]), action, SIDE[new], round(float(s[t]), 1),
                                round(float(z[t]), 2), why, round(closed, 0)))
            pos, entry_px, entry_why = new, s[t], why
        target[t] = pos

    held = np.concatenate([[0], target[:-1]])          # executed next bar
    ds = np.nan_to_num(diff(s))
    carry = np.nan_to_num(np.concatenate([[np.nan], s[:-1]])) / 1e4 * p.notional / p.ppy
    cost = np.abs(np.diff(np.concatenate([[0], held]))) * p.cost_bp * p.dv01
    pnl = held * (-ds) * p.dv01 + held * carry - cost
    bench = (-ds) * p.dv01 + carry                     # always-long tightener (carry trade)
    bench[: np.argmax(~np.isnan(z))] = 0
    res = Result(name, dates, s, z, held, pnl, np.cumsum(pnl), np.cumsum(bench), trades, params=p)
    res.metrics = metrics(res)
    return res


def metrics(r: Result) -> dict:
    p = r.params
    live = np.flatnonzero(~np.isnan(r.z))
    pnl = r.pnl[live[0]:] if len(live) else r.pnl
    eq = np.cumsum(pnl)
    dd = eq - np.maximum.accumulate(np.concatenate([[0], eq]))[1:]
    sd = pnl.std(ddof=1)
    closed = [t.pnl_closed for t in r.trades if t.action in ("CLOSE", "STOP", "FLIP")]
    bench = np.diff(np.concatenate([[0], r.bench_equity[live[0]:]])) if len(live) else pnl
    return {
        "Total P&L": float(eq[-1]) if len(eq) else 0.0,
        "Ann. P&L": float(pnl.mean() * p.ppy),
        "Sharpe": float(pnl.mean() / sd * np.sqrt(p.ppy)) if sd > 0 else np.nan,
        "Max drawdown": float(dd.min()) if len(dd) else 0.0,
        "Hit rate": float(np.mean(np.array(closed) > 0)) if closed else np.nan,
        "Round trips": len(closed),
        "Time in market": float(np.mean(r.pos[live[0]:] != 0)) if len(live) else 0.0,
        "Benchmark Sharpe": float(bench.mean() / bench.std(ddof=1) * np.sqrt(p.ppy))
        if bench.std() > 0 else np.nan,
    }


def sweep(name, dates, spread, bsi, base: Params, lookbacks, z_entries) -> np.ndarray:
    """Sharpe ratio over a parameter grid - a quick robustness check against overfitting."""
    out = np.full((len(lookbacks), len(z_entries)), np.nan)
    for i, lb in enumerate(lookbacks):
        for j, ze in enumerate(z_entries):
            q = Params(**{**asdict(base), "lookback": lb, "z_entry": ze})
            out[i, j] = run(name, dates, spread, bsi, q).metrics["Sharpe"]
    return out


# ============================================================ paper-trading book
class PaperBook:
    """Persistent paper-trading ledger. Each update re-runs the (deterministic)
    strategy on the latest data, appends any trades not yet booked, and marks the
    open position to market."""

    def __init__(self, path: Path):
        self.path = Path(path)
        self.state = json.loads(self.path.read_text()) if self.path.exists() else {"trades": [], "marks": []}

    def update(self, r: Result) -> dict:
        booked = {(t["date"], t["action"]) for t in self.state["trades"]}
        new = [asdict(t) for t in r.trades if (t.date, t.action) not in booked]
        self.state["trades"] += new
        last = len(r.dates) - 1
        live_pos = int(r.pos[last]) if last >= 0 else 0
        open_t = next((t for t in reversed(r.trades) if t.side != "FLAT"), None)
        mtm = (live_pos * (open_t.spread_bp - r.spread[last]) * r.params.dv01
               if open_t and live_pos else 0.0)
        mark = {"date": str(r.dates[last]), "spread_bp": round(float(r.spread[last]), 1),
                "z": round(float(r.z[last]), 2), "position": SIDE[live_pos],
                "open_mtm": round(float(mtm), 0), "cum_pnl": round(float(r.equity[last]), 0)}
        if not self.state["marks"] or self.state["marks"][-1]["date"] != mark["date"]:
            self.state["marks"].append(mark)
        self.state.update(name=r.name, params=asdict(r.params), metrics=r.metrics)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text(json.dumps(self.state, indent=2, default=float))
        return {"new_trades": new, "mark": mark}
