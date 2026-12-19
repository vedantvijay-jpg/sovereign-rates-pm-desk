#!/usr/bin/env python3
"""Sovereign Rates PM Desk: end-to-end run (data, doom-loop monitor, models, PM sheet, book, dashboard).

    python run.py                         # use cached data (<12h old) or download
    python run.py --refresh               # force re-download of all sources
    python run.py --scenario "CPI=3,POLICY=1.5,DEBT=5"   # add a custom macro stress
    python run.py --no-feedback           # stress tests without doom-loop amplification

Outputs:
    output/dashboard.html      interactive dashboard (self-contained)
    output/summary.png         static 4-panel summary
    output/stress_tests.csv    scenario results
    ledger/<instrument>.json   persistent paper-trading books
"""
from __future__ import annotations

import argparse
import csv
import logging
from dataclasses import replace
from pathlib import Path

import numpy as np

from doomloop import analytics as A
from doomloop import backtest as B
from doomloop import config as C
from doomloop import dashboard as V
from doomloop import ev as E
from doomloop import indicators as I
from doomloop import book as BK
from doomloop import logs
from doomloop import checks as CK
from doomloop import freshness as FR
from doomloop import pm_sheet as PM
from doomloop import transmission as T
from doomloop.data import load

ROOT = Path(__file__).resolve().parent


# ------------------------------------------------------------ commentary
def _last(dates, y):
    i = np.flatnonzero(~np.isnan(y))
    return (i[-1], y[i[-1]]) if len(i) else (None, np.nan)


def highest_since(dates, y):
    """Most recent date (before the latest) at which y was at least as high as now."""
    i, v = _last(dates, y)
    prev = np.flatnonzero(y[:i] >= v)
    return str(dates[prev[-1]])[:7] if len(prev) else None


def commentary(M, D, S, mon, stress) -> list[str]:
    out = []
    d = M.dates
    # France vs Italy
    i, fi = _last(d, S["FR-IT"])
    if fi > 0:
        neg = np.flatnonzero(S["FR-IT"][:i] <= 0)
        since = str(d[neg[-1] + 1])[:7] if len(neg) else "the start of the sample"
        out.append(f"<b>France trades wide of Italy.</b> The 10Y OAT yields <b>{fi:.0f} bp</b> more than the BTP. "
                   f"It has stayed above since {since}, after averaging {np.nanmean(S['FR-IT'][(d >= np.datetime64('2010-01-01')) & (d < np.datetime64('2020-01-01'))]):.0f} bp in the 2010s. "
                   f"The market now prices French fiscal and political risk above Italian.")
    else:
        out.append(f"<b>Italy still trades wide of France</b> by {-fi:.0f} bp.")
    for n in ("IT-DE", "FR-DE"):
        i, v = _last(d, S[n]); pct = np.mean(S[n][~np.isnan(S[n])] <= v) * 100
        out.append(f"<b>{n}</b> spread {v:.0f} bp ({v - S[n][i - 12]:+.0f} bp over 12m, "
                   f"{pct:.0f}th percentile since 1993).")
    # Yield levels, highest-since
    for c, lbl in (("UK", "Gilt"), ("JP", "JGB"), ("US", "Treasury")):
        k = f"{c} 10Y"
        j, v = _last(D.dates, D[k])
        yago = np.flatnonzero((D.dates <= D.dates[j] - np.timedelta64(365, "D")) & ~np.isnan(D[k]))
        y12 = D[k][yago[-1]] if len(yago) else np.nan
        yr = D[k][max(j - 252, 0): j + 1]
        hi = np.nanmax(yr); jhi = max(j - 252, 0) + int(np.nanargmax(yr))
        older = np.flatnonzero(D[k][: max(j - 252, 0)] >= v)   # before the past year
        seen = str(D.dates[older[-1]])[:4] if len(older) else "1999 (start of data)"
        out.append(f"<b>{lbl} 10Y at {v:.2f}%</b> ({100 * (v - y12):+.0f} bp y/y, "
                   f"{100 * (hi - v):.0f} bp below its 12m high of {hi:.2f}% on {str(D.dates[jhi])}). "
                   f"Outside the past year, yields this high were last seen in {seen}.")
    j, v30 = _last(D.dates, D["JP 30Y"])
    out.append(f"<b>JGB 30Y at {v30:.2f}%</b>, with the 10s30s curve at {100 * (v30 - D['JP 10Y'][j]):.0f} bp. "
               "Steepening at the long end tests Japanese bank and lifer JGB books as BoJ buying recedes.")
    # doom loop regimes
    regs = {c: A.regime(_last(d, mon[c]["score"])[1]) for c in C.COUNTRIES}
    hot = [f"{C.NAMES[c]} ({r})" for c, r in regs.items() if r not in ("Calm", "n/a")]
    bs = {c: _last(d, mon[c]["bsi"])[1] for c in C.COUNTRIES}
    top = max(bs, key=lambda c: -np.inf if np.isnan(bs[c]) else bs[c])
    out.append("<b>Doom-loop monitor:</b> " + (", ".join(hot) + " above Calm." if hot else
               "no country is above Calm: sovereign and bank stress are not reinforcing each other.")
               + f" Bank stress is highest in {C.NAMES[top]} ({bs[top]:+.2f}z).")
    worst = max((r for r in stress if r["kind"] == "macro"), key=lambda r: r["cet1_hit"])
    out.append(f"<b>Worst macro stress:</b> {worst['scenario']} moves {C.NAMES[worst['country']]}'s metric by "
               f"{worst['d_sov']:+.0f} bp and costs {worst['cet1_hit']:.2f}pp of CET1 (illustrative balance sheet).")
    return out


# ------------------------------------------------------------ main
def parse_scenario(s: str) -> dict:
    out = {}
    for part in s.split(","):
        k, v = part.split("=")
        k = k.strip().upper()
        if k not in T.FACTORS:
            raise SystemExit(f"unknown factor {k}; choose from {T.FACTORS}")
        out[k] = float(v)
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--refresh", action="store_true")
    ap.add_argument("--scenario", help='custom 12m macro shock, e.g. "CPI=3,POLICY=1.5,DEBT=5,GDP=-2,UNEMP=1"')
    ap.add_argument("--no-feedback", action="store_true")
    ap.add_argument("--web", action="store_true",
                    help="also write site/ for publishing (Plotly from CDN; no private views or trades)")
    ap.add_argument("-v", "--verbose", action="store_true", help="debug logging (every download attempt)")
    ap.add_argument("-q", "--quiet", action="store_true", help="warnings and errors only")
    a = ap.parse_args()
    logs.setup(a.verbose, a.quiet)
    log = logging.getLogger("run")

    log.info("1/6 data")
    M, D = load(refresh=a.refresh)
    S = A.spreads(M)
    log.info("2/6 doom-loop monitor")
    T.calibrate_bank_book(M)
    mon = A.monitor_all(M)
    log.info("3/6 shock transmission (VAR + bootstrap)")
    trans = {c: T.fit_transmission(M, c) for c in C.COUNTRIES}
    log.info("4/6 stress tests")
    sm = T.StressModel.fit(M)
    scen = dict(T.MACRO_SCENARIOS)
    if a.scenario:
        scen["Custom: " + a.scenario] = parse_scenario(a.scenario)
    stress = T.run_stress(M, sm, trans, None, feedback=not a.no_feedback)
    if a.scenario:
        stress = T.run_stress(M, sm, trans, {"Custom: " + a.scenario: scen["Custom: " + a.scenario]},
                              feedback=not a.no_feedback) + stress

    log.info("5/6 paper trading")
    bt = []
    Pm = B.Params()
    for name, c in (("IT-DE", "IT"), ("FR-DE", "FR")):
        # euro era only (pre-1999 spreads were FX risk), up to the latest published month
        m = (M.dates >= np.datetime64("1999-01-01")) & (np.arange(len(M.dates)) <= np.flatnonzero(~np.isnan(S[name]))[-1])
        bt.append(B.run(name, M.dates[m], S[name][m], mon[c]["bsi"][m], Pm))
    Pd = replace(Pm, lookback=252, corr_window=126, mom_window=21, ppy=252, z_entry=2.0, z_exit=0.5)
    Sd = A.spreads(D)
    for name, c in (("UK-DE", "UK"), ("US-DE", "US")):
        bsi_d, _ = A.bank_stress_index(D, c, "D")
        m = (D.dates >= np.datetime64("2005-01-01")) & ~np.isnan(Sd[name])   # real closes only
        bt.append(B.run(name + " (daily)", D.dates[m], Sd[name][m], bsi_d[m], Pd))
    lbs, zs = [24, 36, 48, 60], [1.0, 1.25, 1.5, 2.0, 2.5]
    sweep = B.sweep("IT-DE", bt[0].dates, bt[0].spread, mon["IT"]["bsi"][np.isin(M.dates, bt[0].dates)], Pm, lbs, zs)
    for r in bt:
        upd = B.PaperBook(ROOT / "ledger" / f"{r.name.split()[0]}.json").update(r)
        mk = upd["mark"]
        log.info(f"   {r.name:16s} {mk['position']:9s} spread {mk['spread_bp']:7.1f}bp z {mk['z']:+.2f} "
              f"Sharpe {r.metrics['Sharpe']:+.2f}  new trades booked: {len(upd['new_trades'])}")

    log.info("6/6 PM decision sheet + dashboard")
    ind = I.build_all(M, mon)
    res, meta = E.analyse_all(ind, M.dates, stress)
    views = {} if a.web else PM.load_views()   # never publish private views
    PM.record_calls(res, views)
    print(PM.text_report(res, views, meta))
    comm = commentary(M, D, S, mon, stress)
    figs = dict(daily=V.fig_daily_yields(D), monthly=V.fig_monthly_yields(M), curves=V.fig_curves(D),
                spreads=V.fig_spreads(M, S), heat=V.fig_doom_heatmap(M, mon), doomc=V.fig_doom_country(M, mon),
                irf=V.fig_irf(trans), cet1=V.fig_cet1(), stress=V.fig_stress(stress),
                bt=V.fig_backtests(bt), sweep=V.fig_sweep(sweep, lbs, zs, "IT-DE"))
    out = ROOT / "output"; out.mkdir(exist_ok=True)
    heat = PM.ic_heatmap(res).to_html(full_html=False, include_plotlyjs=False, config={"displaylogo": False})
    fresh = FR.check()
    (log.warning if fresh["late"] else log.info)(FR.text(fresh))
    meta["freshness"] = {"built": fresh["built"], "late": fresh["late"]}
    meta["doom"] = {c: {"name": C.NAMES[c], "score": _last(M.dates, mon[c]["score"])[1],
                        "regime": A.regime(_last(M.dates, mon[c]["score"])[1]),
                        "bank_stress": _last(M.dates, mon[c]["bsi"])[1],
                        "asof": str(M.dates[_last(M.dates, mon[c]["score"])[0]])[:7]
                        if _last(M.dates, mon[c]["score"])[0] is not None else None}
                    for c in C.DOOM_COUNTRIES}
    ctx = dict(M=M, D=D, S=S, mon=mon, trans=trans, sm=sm, stress=stress, bt=bt, figs=figs, commentary=comm,
               stale_banner=FR.banner_html(fresh), fresh_table=FR.table_html(fresh),
               pm_html=PM.html_section(res, views, meta, heat))
    from doomloop.pipeline import price_paths
    bk = BK.mark(res, price_paths(M, D))        # published calls are public; private views are not
    ctx["book_html"] = BK.html_section(bk, public=a.web)
    meta["book"] = BK.to_public(bk)
    print(BK.text(bk))
    chk = CK.run_checks(M, D, res, price_paths(M, D))
    (log.error if chk["failures"] else log.warning if chk["warnings"] else log.info)(CK.text(chk))
    meta["checks"] = {"passed": chk["passed"], "failures": chk["failures"], "warnings": chk["warnings"]}
    ctx["fresh_table"] = ctx.get("fresh_table", "") + CK.html(chk)
    (out / "pm_sheet.json").write_text(PM.to_json(res, views, meta))
    rows = PM.to_rows(res)
    with open(out / "pm_sheet.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    if not a.web:
        (out / "dashboard.html").write_text(V.build_html(ctx))
    else:  # publishable bundle: small HTML (Plotly via CDN) + machine-readable readings
        if chk["failures"]:
            raise SystemExit("REFUSING TO PUBLISH: integrity checks failed -> " + "; ".join(chk["failures"])
                             + ". The previous site stays live.")
        if fresh["critical_late"]:
            raise SystemExit("REFUSING TO PUBLISH: core yield data is stale -> "
                             + ", ".join(r["series"] for r in fresh["critical_late"])
                             + ". The previous site stays live.")
        site = ROOT / "site"; site.mkdir(exist_ok=True)
        (site / "index.html").write_text(V.build_html(ctx, plotly_cdn=True))
        (site / "pm_sheet.json").write_text(PM.to_json(res, {}, meta))
    V.static_png(ctx, out / "summary.png")
    if a.web:
        import shutil
        shutil.copy(out / "summary.png", ROOT / "site" / "summary.png")
    with open(out / "stress_tests.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(stress[0])); w.writeheader(); w.writerows(stress)

    print("\nTrends today")
    import re
    for b in comm:
        print("  •", re.sub("<[^>]+>", "", b))
    print(f"\nwrote {out / 'dashboard.html'}, {out / 'summary.png'}, {out / 'stress_tests.csv'}, "
          f"{out / 'pm_sheet.json'}, {out / 'pm_sheet.csv'}")


if __name__ == "__main__":
    main()
