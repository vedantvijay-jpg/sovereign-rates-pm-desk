"""PM decision sheet: model EVs per indicator, scenarios, and the PM's own call blended in.

Your views live in `views.toml` at the project root, e.g.

    [IT-DE]
    expected_bp = -10     # your expected move in the level over 3 months (negative = tightening)
    weight      = 0.6     # weight on your view vs the model composite (0-1)
    note        = "ECB backstop; Italian primary surplus"

Each run appends model-vs-your-call snapshots to ledger/pm_calls.jsonl so the
two can be scored against what actually happened.
"""
from __future__ import annotations

import html
import json
import math
import tomllib
from datetime import date
from pathlib import Path

import numpy as np

from .ev import H, NOTIONAL, RISK_BUDGET, _phi
from .indicators import DIRECTIONAL, INDICATORS, INSTRUMENTS, LABELS, RISK

ROOT = Path(__file__).resolve().parent.parent


# ============================================================ views & blending
def load_views(path: Path = ROOT / "views.toml") -> dict:
    if not path.exists():
        return {}
    v = tomllib.loads(path.read_text())
    unknown = set(v) - set(INSTRUMENTS)
    if unknown:
        raise SystemExit(f"views.toml: unknown instruments {sorted(unknown)}; choose from {list(INSTRUMENTS)}")
    return v


def edge_pctl(edge: float, meta: dict) -> float:
    q = np.array(meta["calibration"]["edge_quantiles"])
    return float(np.interp(abs(edge), q, np.linspace(0, 100, len(q))))


def conviction_of(edge: float, meta: dict) -> dict:
    from .conviction import tier
    p = edge_pctl(edge, meta); t = tier(p)
    row = next((r for r in meta["calibration"]["table"] if r["tier"] == t), {})
    return {"pctl": p, "tier": t, "exp_hit": row.get("hit"), "exp_pnl_sigma": row.get("avg_pnl_sigma")}


def blend(r: dict, view_bp: float | None, weight: float) -> dict:
    """Blend the PM's expected move with the model composite and recompute odds/P&L/size."""
    w = float(np.clip(weight, 0, 1)) if view_bp is not None else 0.0
    ev = w * view_bp + (1 - w) * r["ev_bp"] if view_bp is not None else r["ev_bp"]
    sig, dv01 = r["sigma_bp"], r["dv01_per_10m"]
    total = -ev + r["carry_eq_bp"]
    edge = total / sig if sig > 0 else 0.0
    full = RISK_BUDGET / sig if sig > 0 else 0.0
    size = full * min(abs(edge) / 0.5, 1.0)
    return {"ev_bp": ev, "ev_total_bp": total, "ev_pnl": abs(total) * dv01,   # for the chosen side
            "p_fall": _phi(-ev / sig) * 100 if sig > 0 else np.nan, "edge": edge,
            "side": r["falls_side"] if edge > 0 else r["rises_side"], "dv01": size,
            "notional": size / (r["duration"] * 1e-4), "weight": w, "view_bp": view_bp}


def reliability(ic: float, t: float) -> str:
    """Industry-calibrated: in macro, an out-of-sample IC of 0.05-0.10 is a useful signal."""
    if ic is None or np.isnan(ic):
        return "n/a"
    if ic >= 0.10 and t is not None and abs(t) >= 2:
        return "Strong"
    if ic >= 0.05:
        return "Moderate"
    if ic >= 0.02:
        return "Weak"
    return "No edge"


def record_calls(res: dict, views: dict, path: Path = ROOT / "ledger" / "pm_calls.jsonl"):
    if not views:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a") as f:
        for n, v in views.items():
            r = res[n]; b = blend(r, v.get("expected_bp"), v.get("weight", 0.5))
            f.write(json.dumps({"run_date": str(date.today()), "asof": r["asof"], "instrument": n,
                                "level_bp": round(r["level_bp"], 1), "model_ev_bp": round(r["ev_bp"], 2),
                                "pm_view_bp": v.get("expected_bp"), "weight": b["weight"],
                                "blended_ev_bp": round(b["ev_bp"], 2), "side": b["side"],
                                "note": v.get("note", "")}) + "\n")


# ============================================================ exports
def to_rows(res: dict) -> list[dict]:
    rows = []
    for n, r in res.items():
        for d in r["indicators"]:
            rows.append({"instrument": n, "asof": r["asof"], "indicator": d["label"], "role": d["role"],
                         "reading": d["value"], "percentile": d["percentile"], "ev_bp_3m": d["ev_bp"],
                         "ic_oos": d["ic_oos"], "ic_t": d["ic_t"], "hit_oos_pct": d["hit_oos"],
                         "weight": d["weight"], "bucket_mean_bp": d["bucket_mean"],
                         "bucket_abs_move_bp": d["bucket_abs"], "bucket_p_fall_pct": d["bucket_p_fall"],
                         "bucket_n": d["bucket_n"], "reliability": reliability(d["ic_oos"], d["ic_t"])})
    return rows


def _clean(o):
    if isinstance(o, dict): return {k: _clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)): return [_clean(v) for v in o]
    if isinstance(o, (np.floating, np.integer)): return _clean(o.item())
    if isinstance(o, float) and (math.isnan(o) or math.isinf(o)): return None
    return o


def to_json(res: dict, views: dict, meta: dict) -> str:
    return json.dumps(_clean({"horizon_m": H, "notional": NOTIONAL, "risk_budget": RISK_BUDGET,
                              "instruments": res, "views": views, "meta": meta}))


def ordinal(p) -> str:
    n = int(round(p)); suf = "th" if 10 <= n % 100 <= 20 else {1: "st", 2: "nd", 3: "rd"}.get(n % 10, "th")
    return f"{n}{suf}"


def _f(x, fmt):
    return fmt.format(x) if x is not None and not (isinstance(x, float) and np.isnan(x)) else "–"


# ============================================================ text report (CLI)
def text_report(res: dict, views: dict, meta: dict, focus: str | None = None) -> str:
    L = [f"PM DECISION SHEET  ·  horizon {H}m  ·  P&L per {NOTIONAL / 1e6:.0f}m notional  ·  "
         f"risk budget {RISK_BUDGET / 1e3:.0f}k (1σ, {H}m)",
         "EV = expected move in the level (bp); negative = falls = good for tightener/receiver/flattener.",
         "σ is calibrated by the risk model (doom loop + bond vol); 'Regime ×' = vs normal conditions.\n",
         "Pooled indicator league (direction; one coefficient across all instruments, walk-forward):"]
    for l in meta["league"]:
        L.append(f"  {l['label']:42s} IC {l['pooled_ic']:+.3f}  t {l['t']:+5.1f}  "
                 f"[pre-{meta['holdout_start'][:4]} {_f(l['ic_dev'], '{:+.3f}')} | holdout {_f(l['ic_holdout'], '{:+.3f}')}]  "
                 f"weight now {l['weight_now']:4.0%}  {reliability(l['pooled_ic'], l['t'])}")
    b = meta["risk_beta"]
    L.append(f"Risk model: |3m move|/σ = {b['intercept']:.2f} + {b['doom_loop']:+.2f}·doom + {b['bond_vol']:+.2f}·bond-vol"
             f"   (walk-forward IC vs realised |move| {meta['risk_ic']:+.2f})\n")
    cal = meta["calibration"]
    L.append(f"CONVICTION = how strong today's edge (EV incl. carry / σ) is vs all {cal['n_signals']:,} past signals "
             f"(walk-forward, since {cal['since']}), and how signals that strong performed over the next 3m:")
    hs = meta["holdout_start"]
    L.append(f"  {'':7s} {'':12s} {'ALL':>30s}   {'DEVELOPMENT (pre-' + hs[:4] + ')':>30s}   {'HOLDOUT (' + hs[:4] + '+)':>26s}")
    for r, d, h_ in zip(cal["table"], cal["table_dev"], cal["table_holdout"]):
        L.append(f"  {r['tier']:7s} pctl {r['pctl_range']:>7s}   n={r['n']:5d} hit {r['hit']:3.0f}% {r['avg_pnl_sigma']:+.3f}σ   "
                 f"n={d['n']:5d} hit {_f(d['hit'], '{:3.0f}%')} {_f(d['avg_pnl_sigma'], '{:+.3f}σ')}   "
                 f"n={h_['n']:5d} hit {_f(h_['hit'], '{:3.0f}%')} {_f(h_['avg_pnl_sigma'], '{:+.3f}σ')}")
    L.append("")
    hdr = (f"{'Instrument':11s} {'Conviction':>16s} {'Level':>7s} {'EV':>6s} {'σ':>5s} {'Regime':>7s} {'Carry':>6s} {'P(fall)':>7s} "
           f"{'EV P&L':>8s} {'Edge':>5s}  {'Model call':10s} {'Comp IC':>8s}  {'Quality':9s} {'Your view':>9s} {'Blended':>16s}")
    L += [hdr, "-" * len(hdr)]
    for n, r in res.items():
        v = views.get(n, {}); bl = blend(r, v.get("expected_bp"), v.get("weight", 0.5))
        cv = r["conviction"]
        bcv = conviction_of(bl["edge"], meta) if "expected_bp" in v else None
        L.append(f"{n:11s} {cv['tier']:>7s} ({ordinal(cv['pctl']):>5s}) {r['level_bp']:7.1f} {r['ev_bp']:+6.1f} {r['sigma_bp']:5.1f} {r['regime_mult']:6.2f}× "
                 f"{r['carry_eq_bp']:+6.1f} {r['p_fall']:6.0f}% {r['ev_pnl'] / 1e3:+7.0f}k {r['edge']:+5.2f}  "
                 f"{r['model_side']:10s} {_f(r['composite_ic'], '{:+8.2f}')}  "
                 f"{reliability(r['composite_ic'], r['composite_ic_t']):9s} "
                 f"{(f'{v['expected_bp']:+.0f}bp' if 'expected_bp' in v else '–'):>9s} "
                 f"{(f'{bl['side']} {bcv['tier']}' if bcv else '–'):>16s}")
    for n in ([focus] if focus else []):
        r = res[n]
        pp = r["policy_pricing_bp"]
        L.append(f"\n=== {n}  ({r['kind']}, level {r['level_bp']:.1f} bp as of {r['asof']}) ===")
        if pp is not None:
            L.append(f"Market-implied policy: short yield is {pp:+.0f} bp vs the policy rate "
                     f"({'hikes' if pp > 0 else 'cuts'} priced).")
        L.append(f"σ(3m): base {r['sigma_base_bp']:.1f} bp -> calibrated {r['sigma_bp']:.1f} bp "
                 f"(risk regime {r['regime_mult']:.2f}× normal)")
        cv = r["conviction"]
        from .conviction import label as _cvlabel
        v1 = r.get("view_1m") or {}
        L.append(f"SCORES: direction {r.get('edge_direction', 0):+.3f}σ ({_f(r.get('direction_pctl'), '{:.0f}')} pctl) + carry {r.get('edge_carry', 0):+.3f}σ "
                 f"({_f(r.get('carry_pctl'), '{:.0f}')} pctl) = edge {r['edge']:+.3f}σ"
                 + (f"  ·  1-month view: {v1['side']} {v1['edge']:+.3f}σ, {v1['tier']} ({v1['pctl']:.0f} pctl)" if v1.get("available") else "  ·  1-month view: n/a (monthly data)")
                 + ("  ·  this tier is NOT validated since " + meta["holdout_start"][:4] if cv.get("validated") is False else "")
                 + (f"  ·  {r['overlap_share']:.0%} of direction from overlapping indicators (may overstate confidence)"
                    if r.get("overlap_share") is not None and r["overlap_share"] >= 0.6 and cv["tier"] != "Noise" else ""))
        L.append(f"CONVICTION: {_cvlabel(cv, reliability(r['composite_ic'], r['composite_ic_t']))} — {r['model_side']} edge {abs(r['edge']):.2f}σ is stronger than {cv['pctl']:.0f}% of all past "
                 f"signals; signals in this tier hit {cv['exp_hit']:.0f}% with avg {cv['exp_pnl_sigma']:+.2f}σ. "
                 f"Indicator agreement {_f(cv['agreement'], '{:.0%}')} (context only)."
                 + (f" This instrument's own Medium+ calls: {cv['own_hit']:.0f}% hit (n={cv['own_n']})." if cv['own_n'] else ""))
        L.append(f"{'Indicator':42s} {'Role':9s} {'Reading':>9s} {'Pctl':>5s} {'EV bp':>7s} {'IC':>6s} {'t':>5s} "
                 f"{'Hit%':>5s} {'Wt':>5s}  Same-quintile history")
        for d in r["indicators"]:
            hist = (f"avg {d['bucket_mean']:+.1f}bp, falls {d['bucket_p_fall']:.0f}% (n={d['bucket_n']})"
                    if d["role"] == "direction" and d["bucket_n"] else
                    f"avg |move| {d['bucket_abs']:.1f}bp (n={d['bucket_n']})" if d["bucket_n"] else "–")
            L.append(f"{d['label']:42s} {d['role']:9s} {_f(d['value'], '{:9.2f}')} {_f(d['percentile'], '{:4.0f}%')} "
                     f"{_f(d['ev_bp'], '{:+7.1f}'):>7s} {_f(d['ic_oos'], '{:+6.2f}'):>6s} {_f(d['ic_t'], '{:+5.1f}'):>5s} "
                     f"{_f(d['hit_oos'], '{:4.0f}%'):>5s} {_f(d['weight'], '{:5.0%}'):>5s}  {hist}")
        L.append("  (risk rows: IC is vs the SIZE of the next 3m move, not its direction)")
        L.append(f"\nScenarios ({r['falls_side']} P&L per {NOTIONAL / 1e6:.0f}m, incl. carry):")
        for s in r["scenarios"]:
            L.append(f"  {s['name']:46s} {s['d_bp']:+7.1f} bp   {s['pnl_falls_side'] / 1e3:+8.0f}k   "
                     f"{str(s['prob']) + '%' if s['prob'] else ''}")
        fv = r.get("fair_value")
        if fv:
            L.append(f"\nFAIR VALUE (rolling 10y window {fv['window'][0]}–{fv['window'][1]}, refit {fv['refit']}; "
                     f"{fv['n_used']} of {fv['n_candidates']} drivers usable):")
            for m in ("lasso", "factor"):
                q = fv[m]
                L.append(f"  {m:7s} FV {q['fv']:7.1f} bp   gap {q['gap']:+6.1f} bp ({'cheap' if q['gap'] > 0 else 'rich'} for the "
                         f"{r['falls_side']})   window R² {q['r2_window']:.2f}   half-life {_f(q['half_life_m'], '{:.1f}m')}   "
                         f"in-sample 3m convergence {_f(q['conv_3m_bp'], '{:+.1f} bp')}")
            if fv["drivers"]:
                L.append(f"  Lasso drivers ({fv['n_selected']} selected; bp per 1σ · contribution today vs window avg · Δ over 12m):")
                for d in fv["drivers"][:8]:
                    L.append(f"    {d['label']:38s} {d['coef_bp_per_sd']:+7.1f}   {d['contrib_bp']:+7.1f}   {d['chg12_bp']:+7.1f}")
            else:
                L.append("  Lasso selected no drivers: no stable macro relationship in this window (FV = window average).")
            L.append("  Factors: " + " | ".join(f"F{f['factor']} {f['var_share']:.0%}: {', '.join(f['top'][:2])}" for f in fv["factors"]))
            ev_ = meta.get("fv_evidence")
            if ev_:
                L.append(f"  Out-of-sample check (all instruments): IC of gap vs next move — lasso 3m {ev_['lasso'][3]['all']:+.2f}, "
                         f"12m {ev_['lasso'][12]['all']:+.2f}; factor 3m {ev_['factor'][3]['all']:+.2f}, 12m {ev_['factor'][12]['all']:+.2f}. "
                         "Negative would mean gaps close; they mostly don't, so treat FV as context, not a timing signal.")
        L.append("\nClosest historical analogues (indicator profile) and what followed over 3m:")
        L.append("  " + "  ".join(f"{a['date']} ({a['fwd_bp']:+.0f}bp)" for a in r["analogues"]))
        bl = blend(r, views.get(n, {}).get("expected_bp"), views.get(n, {}).get("weight", 0.5))
        if n in views:
            bc = conviction_of(bl["edge"], meta)
            L.append(f"With your view blended in: {bl['side']}, edge {abs(bl['edge']):.2f}σ would rank {bc['tier']} "
                     f"({ordinal(bc['pctl'])} pctl of model signals). That tier's track record belongs to the model's own "
                     f"signals, not your calls; ledger/pm_calls.jsonl builds your own record.")
        L.append(f"\nSizing: full-risk DV01 {r['full_risk_dv01']:,.0f}/bp; model-scaled {r['model_dv01']:,.0f}/bp "
                 f"({r['model_side']}). With your view: {bl['side']} {bl['dv01']:,.0f}/bp "
                 f"(≈{bl['notional'] / 1e6:.0f}m notional), EV {bl['ev_pnl'] / 1e3:+.0f}k, P(fall) {bl['p_fall']:.0f}%.")
    return "\n".join(L)


# ============================================================ dashboard section
def ic_heatmap(res: dict):
    import plotly.graph_objects as go
    from . import config as C
    names = list(res)
    cols = [k for k in INDICATORS]
    idx = {d["key"]: d for n in names for d in res[n]["indicators"]}  # noqa (per-row lookup below)
    Z, txt = [], []
    for n in names:
        row = {d["key"]: d for d in res[n]["indicators"]}
        zr, tr = [], []
        for k in cols:
            ic, t = row[k]["ic_oos"], row[k]["ic_t"]
            ic = np.nan if ic is None else ic
            zr.append(ic); tr.append("–" if np.isnan(ic) else f"{ic:+.2f}{'*' if t is not None and abs(t) >= 2 else ''}")
        c = res[n]["composite_ic"]; zr.append(np.nan if c is None else c)
        tr.append("–" if c is None or np.isnan(c) else f"{c:+.2f}")
        Z.append(zr); txt.append(tr)
    xl = [LABELS[k] + (" ⓡ" if k in RISK else "") for k in cols] + ["<b>Composite</b>"]
    fig = go.Figure(go.Heatmap(
        z=Z, x=xl, y=names, zmid=0, zmin=-0.4, zmax=0.4, text=txt, texttemplate="%{text}", xgap=2, ygap=2,
        colorscale=[[0, "#dc3c3d"], [0.5, "#efefef"], [1, "#257de0"]], colorbar=dict(title="OOS IC", thickness=10),
        hovertemplate="%{y} · %{x}<br>walk-forward IC %{z:+.2f}<extra></extra>"))
    fig.update_layout(template="plotly_white", height=600, margin=dict(l=90, r=20, t=10, b=130),
                      font=dict(family='system-ui, -apple-system, "Segoe UI", sans-serif', size=12, color=C.INK))
    fig.update_yaxes(autorange="reversed")
    fig.update_xaxes(tickangle=-30)
    return fig


def _ovl(r: dict) -> str:
    from . import config as C
    sh = r.get("overlap_share")
    if sh is None or sh < C.OVERLAP_FLAG_SHARE or r["conviction"]["tier"] == "Noise":
        return ""
    return f" · <b>{sh:.0%} from overlapping indicators</b> (may overstate confidence)"


def _v1(r: dict) -> str:
    v = r.get("view_1m") or {}
    if not v.get("available"):
        return f"<span class='se'>n/a: {html.escape(v.get('reason', 'no data'))}</span>"
    flag = " · not validated" if v.get("validated") is False else ""
    return f"{html.escape(v['side'])} <span class='se'>{v['edge']:+.2f}σ · {v['tier']} ({ordinal(v['pctl'])}){flag}</span>"


def html_section(res: dict, views: dict, meta: dict, heat_html: str = "") -> str:
    from .conviction import label as _cvlabel
    rows = []
    for n, r in res.items():
        v = views.get(n, {}); b = blend(r, v.get("expected_bp"), v.get("weight", 0.5))
        rel = reliability(r["composite_ic"], r["composite_ic_t"])
        cv = r["conviction"]
        bcv = conviction_of(b["edge"], meta) if "expected_bp" in v else None
        rows.append(
            f"<tr data-inst='{html.escape(n)}' class='pick'><td><b>{html.escape(n)}</b></td>"
            f"<td><span class='cv cv-{cv['tier'].lower()}'>{cv['tier']}</span> <span class='se'>{ordinal(cv['pctl'])} pctl"
            f"{(' · ' + html.escape(_cvlabel(cv, rel).split(' · ', 1)[1])) if ' · ' in _cvlabel(cv, rel) else ''}"
            f"{' · <b>not validated since ' + meta['holdout_start'][:4] + '</b>' if cv.get('validated') is False else ''}"
            f"{_ovl(r)}</span></td>"
            f"<td>{r.get('edge_direction', 0):+.2f}σ <span class='se'>{_f(r.get('direction_pctl'), '{:.0f}')} pctl</span></td>"
            f"<td>{r.get('edge_carry', 0):+.2f}σ <span class='se'>{_f(r.get('carry_pctl'), '{:.0f}')} pctl</span></td>"
            f"<td>{_v1(r)}</td>"
            f"<td>{_f(cv['exp_hit'], '{:.0f}%')} / {_f(cv['exp_pnl_sigma'], '{:+.2f}σ')}</td><td>{r['level_bp']:.1f}</td>"
            f"<td>{(_f(r['fair_value']['lasso']['gap'], '{:+.0f}') + ' / ' + _f(r['fair_value']['factor']['gap'], '{:+.0f}')) if r.get('fair_value') else '–'}</td>"
            f"<td>{r['ev_bp']:+.1f}</td><td>{r['sigma_bp']:.1f}</td><td>{r['regime_mult']:.2f}×</td><td>{r['carry_eq_bp']:+.1f}</td>"
            f"<td>{r['p_fall']:.0f}%</td><td>{r['ev_pnl'] / 1e3:+.0f}k</td><td>{r['edge']:+.2f}</td>"
            f"<td>{r['model_side']}</td><td>{_f(r['composite_ic'], '{:+.2f}')} <span class='se'>(t {_f(r['composite_ic_t'], '{:+.1f}')})</span></td>"
            f"<td><span class='rel rel-{rel.split()[0].lower()}'>{rel}</span></td>"
            f"<td>{(f'{v['expected_bp']:+.0f} bp @ {b['weight']:.0%}' if 'expected_bp' in v else '–')}</td>"
            f"<td>{(f'<b>{b['side']}</b> {b['ev_pnl'] / 1e3:+.0f}k · <span class=\'cv cv-{bcv['tier'].lower()}\'>{bcv['tier']}</span>' if bcv else '–')}</td></tr>")
    board = ("<table class='num'><thead><tr><th>Instrument</th><th>Conviction</th><th>Direction score</th><th>Carry score</th><th>1-month view</th><th>Tier track record (hit / avg)</th><th>Level (bp)</th><th>FV gap lasso / factor (bp)</th><th>Model EV 3m (bp)</th><th>σ 3m (bp)</th>"
             "<th>Risk regime</th><th>Carry 3m (bp eq.)</th><th>P(level falls)</th><th>EV P&L / 10m</th><th>Edge (EV/σ)</th>"
             "<th>Model call</th><th>Composite OOS IC</th><th>Signal quality</th><th>Your view</th><th>Blended call</th></tr></thead>"
             f"<tbody>{''.join(rows)}</tbody></table>")
    lrows = "".join(
        f"<tr><td>{html.escape(l['label'])}</td><td>{_f(l['pooled_ic'], '{:+.3f}')}</td><td>{_f(l['t'], '{:+.1f}')}</td>"
        f"<td>{_f(l['ic_dev'], '{:+.3f}')}</td><td>{_f(l['ic_holdout'], '{:+.3f}')}</td>"
        f"<td>{l['n']:,}</td><td>{l['weight_now']:.0%}</td>"
        f"<td><span class='rel rel-{reliability(l['pooled_ic'], l['t']).split()[0].lower()}'>{reliability(l['pooled_ic'], l['t'])}</span></td></tr>"
        for l in meta["league"])
    b = meta["risk_beta"]
    league = (f"<table class='num'><thead><tr><th>Directional indicator (pooled)</th><th>OOS IC</th><th>t</th><th>IC pre-2019</th><th>IC holdout</th><th>pairs</th>"
              f"<th>Weight today</th><th>Quality</th></tr></thead><tbody>{lrows}</tbody></table>"
              f"<p class='note'><b>Risk model</b> (doom loop and bond vol scale the expected size of moves): |3m move|/σ = "
              f"{b['intercept']:.2f} {b['doom_loop']:+.2f}×doom {b['bond_vol']:+.2f}×bond-vol. VIX was tested as a third risk feature and did not improve the walk-forward fit, so it is left out. Its walk-forward IC against the "
              f"realised move size is {meta['risk_ic']:+.2f}. The intercept is above the normal-distribution 0.80 because 3-month moves are "
              f"fatter than √time scaling implies, so σ is calibrated up even in calm regimes. "
              f"The t-stats treat instruments as independent. Many are correlated (IT-DE, FR-DE, FR-IT), so they overstate significance somewhat.</p>")
    cal = meta["calibration"]
    hs = meta["holdout_start"][:4]
    crows = "".join(f"<tr><td><span class='cv cv-{r['tier'].lower()}'>{r['tier']}</span></td><td>{r['pctl_range']}</td>"
                    f"<td>{r['n']:,}</td><td>{_f(r['hit'], '{:.0f}%')}</td><td>{_f(r['avg_pnl_sigma'], '{:+.3f}σ')}</td>"
                    f"<td>{_f(d['hit'], '{:.0f}%')} · {_f(d['avg_pnl_sigma'], '{:+.3f}σ')} <span class='se'>n={d['n']:,}</span></td>"
                    f"<td><b>{_f(h_['hit'], '{:.0f}%')} · {_f(h_['avg_pnl_sigma'], '{:+.3f}σ')}</b> <span class='se'>n={h_['n']:,}</span></td></tr>"
                    for r, d, h_ in zip(cal["table"], cal["table_dev"], cal["table_holdout"]))
    calib = (f"<b class='h3'>How conviction is defined, and whether it has worked</b>"
             f"<table class='num'><thead><tr><th>Tier</th><th>Strength percentile</th><th>Past signals</th><th>Hit rate</th>"
             f"<th>Avg P&L / trade</th><th>Development (pre-{hs})</th><th>Holdout ({hs}+)</th></tr></thead><tbody>{crows}</tbody></table>"
             f"<p class='note'><b>Direction score</b> = the model's expected move ÷ σ, from the side it favours; <b>carry score</b> = carry earned over 3 months ÷ σ. "
             f"Conviction ranks their sum. Each score's percentile is against every past month's reading. A tier marked <b>not validated</b> lost money on average "
             f"in the holdout ({hs}+). The <b>1-month view</b> is a separate model fitted for 1-month moves, shown only where the data is current.</p>"
             f"<p class='note'><b>Overlapping indicators:</b> value, trend, macro fair value and the two fair-value models all react to the same move in the "
             f"level, so when most of a call's direction comes from them the summed forecast counts similar evidence several times. Such calls are flagged; "
             f"treat them as stronger readings than the model's size implies only after checking the thesis yourself. The flag does not change any signal or size.</p>"
             f"<p class='note'>The tiers are not guaranteed to be ordered: compare hit rate, average P&L and the number of signals in each. "
             f"A tier marked <i>carry-driven</i> gets its strength mostly from carry (yield earned net of funding), not from a forecast "
             f"of the spread; <i>no directional edge</i> means the instrument's own composite signal has shown no out-of-sample skill.</p>"
             f"<p class='note'>Strength = today's edge (EV incl. carry ÷ σ) ranked against the signals of the last 10 years (walk-forward; {cal['n_signals']:,} scored signals since {cal['since']}), "
             f"so each past signal was ranked only against what came before it. The hit rate and P&L are what those signals "
             f"actually earned over the next 3 months. Indicator agreement was tested and did not separate winners from losers, so it is shown for context only. "
             f"Signal-quality labels are calibrated to macro norms: an out-of-sample IC of 0.05–0.10 is a useful edge. "
             f"<b>Holdout:</b> signals from {hs} onwards are reported separately. The model was always walk-forward, but its design (indicators, tiers) "
             f"was chosen with the full history in view, so the holdout column is the fairest test of whether it works.</p>")
    data = to_json(res, views, meta).replace("</", "<\\/")
    return (SECTION.replace("{{BOARD}}", board).replace("{{LEAGUE}}", league).replace("{{CALIB}}", calib).replace("{{DATA}}", data)
            .replace("{{HEAT}}", heat_html)
            .replace("{{OPTIONS}}", "".join(f"<option>{html.escape(n)}</option>" for n in res)))


SECTION = r"""
<section id="pm"><h2>PM decision sheet</h2>
<p class="lede"><b>Direction:</b> each directional indicator gets one coefficient, estimated on all 17 instruments together and walk-forward, so no future data is used.
It turns today's reading into an expected 3-month move. The composite weights indicators by their <i>past</i> pooled IC. <b>Risk:</b> the doom loop and bond vol don't predict direction, but they do predict how big moves get.
They scale σ, which drives the odds, the scenario bands and the size. The <b>OOS IC</b> is the rank correlation between forecasts made at the time and what actually happened, and |t| ≥ 2 counts as significant. EV P&L is for the side that profits when the level falls (tightener / receiver / flattener) and includes carry. The model is evidence for your call, not the call itself. Click a row to drill down.</p>
<div class="card">{{BOARD}}</div>
<div class="card">{{CALIB}}</div>
<div class="grid2"><div class="card">{{LEAGUE}}</div><div class="card">{{HEAT}}<p class="note">Walk-forward IC by instrument and indicator. * = |t| ≥ 2. Negative values mean the historical relationship has flipped out of sample, so the composite ignores that indicator for that instrument.
ⓡ = risk indicator: its IC is measured against the size of the move, not its direction.</p></div></div>
<div class="card">
  <div style="display:flex;gap:16px;align-items:center;flex-wrap:wrap;margin-bottom:8px">
    <label class="note">Instrument <select id="pm-inst">{{OPTIONS}}</select></label>
    <span id="pm-head" style="font-size:14px"></span>
  </div>
  <div class="grid2">
    <div><b class="h3">Indicators</b><div id="pm-ind"></div></div>
    <div>
      <b class="h3">Your call vs the model</b>
      <div class="blend">
        <label>Your expected move over 3m (bp, negative = falls) <input id="pm-view" type="number" step="1" value="0"></label>
        <label>Weight on your view: <span id="pm-wv">50%</span> <input id="pm-w" type="range" min="0" max="100" value="50"></label>
      </div>
      <div id="pm-out"></div>
      <b class="h3">Scenarios</b><div id="pm-scen"></div>
      <b class="h3">Historical analogues</b><div id="pm-an" class="note"></div>
    </div>
  </div>
  <div id="pm-chart" style="height:300px"></div>
  <b class="h3">Fair value: where fundamentals say it should trade</b>
  <div class="grid2"><div id="pm-fvchart" style="height:300px"></div><div id="pm-fv"></div></div>
</div>
</section>
<script>
(function(){
const DATA = {{DATA}};
const R = DATA.instruments, V = DATA.views || {};
const $ = id => document.getElementById(id);
const fmt = (x,d=1,s=false) => (x===null||x===undefined||Number.isNaN(x)) ? "–" : (s&&x>0?"+":"")+x.toFixed(d);
const phi = z => 0.5*(1+erf(z/Math.SQRT2));
function erf(x){const t=1/(1+0.3275911*Math.abs(x));const y=1-(((((1.061405429*t-1.453152027)*t)+1.421413741)*t-0.284496736)*t+0.254829592)*t*Math.exp(-x*x);return x>=0?y:-y;}
const rel = (ic,t) => ic===null?"n/a":(ic>=0.10&&Math.abs(t)>=2?"Strong":(ic>=0.05?"Moderate":(ic>=0.02?"Weak":"No edge")));
const CAL = DATA.meta.calibration;
function conv(edge){
  const q = CAL.edge_quantiles, a = Math.abs(edge); let p = 100;
  for (let i = 1; i < q.length; i++) if (a <= q[i]) { const f = q[i]>q[i-1] ? (a-q[i-1])/(q[i]-q[i-1]) : 0; p = 100*(i-1+f)/(q.length-1); break; }
  const t = p>=90?"High":p>=80?"Medium":p>=60?"Low":"Noise";
  const row = CAL.table.find(r => r.tier === t) || {};
  return {p, t, hit: row.hit, pnl: row.avg_pnl_sigma};
}
function render(n){
  const r = R[n]; const v = V[n] || {};
  $("pm-inst").value = n;
  const pp = r.policy_pricing_bp;
  const cv = r.conviction;
  $("pm-head").innerHTML = `<span class="cv cv-${cv.tier.toLowerCase()}">${cv.tier} conviction</span>${cv.driver && cv.tier !== "Noise" ? ` <span class="se">${cv.driver === "carry and direction" ? "carry and direction" : cv.driver + "-driven"}</span>` : ""} <b>${n}</b> · ${r.model_side} · level ${fmt(r.level_bp)} bp (${r.asof}) · σ<sub>3m</sub> ${fmt(r.sigma_bp)} bp (risk regime ${fmt(r.regime_mult,2)}×) · carry ${fmt(r.carry_bp_yr,0)} bp/yr`
    + (pp===null ? "" : ` · market prices <b>${fmt(pp,0,true)} bp</b> of ${pp>0?"hikes":"cuts"} vs policy`);
  let h = "<table class='num'><thead><tr><th>Indicator</th><th>Reading</th><th>Pctl</th><th>EV (bp)</th><th>OOS IC</th><th>Hit</th><th>Wt</th><th>Same-quintile history</th><th>Quality</th></tr></thead><tbody>";
  for (const d of r.indicators){
    const q = rel(d.ic_oos, d.ic_t), risk = d.role === "risk";
    if (risk && !h.includes("risk-sep")) h += `<tr class="risk-sep"><td colspan="9" class="note"><b>Risk indicators</b>: these scale σ. IC is vs the <i>size</i> of the next 3m move.</td></tr>`;
    h += `<tr><td>${d.label}</td><td>${fmt(d.value,2)}</td><td>${fmt(d.percentile,0)}%</td><td>${risk?"σ":fmt(d.ev_bp,1,true)}</td>
      <td>${fmt(d.ic_oos,2,true)}${d.ic_t!==null&&Math.abs(d.ic_t)>=2?"*":""}</td><td>${risk?"":fmt(d.hit_oos,0)+"%"}</td><td>${risk?"":Math.round(100*(d.weight||0))+"%"}</td>
      <td>${!d.bucket_n?"–":risk?`avg |move| ${fmt(d.bucket_abs,1)} bp (n=${d.bucket_n})`:`${fmt(d.bucket_mean,1,true)} bp avg, falls ${fmt(d.bucket_p_fall,0)}% (n=${d.bucket_n})`}</td>
      <td><span class="rel rel-${q.split(" ")[0].toLowerCase()}">${q}</span></td></tr>`;
  }
  h += `<tr style="font-weight:600"><td>Composite</td><td></td><td></td><td>${fmt(r.ev_bp,1,true)}</td><td>${fmt(r.composite_ic,2,true)}</td><td>${fmt(r.composite_hit,0)}%</td><td>100%</td><td></td><td>${rel(r.composite_ic,r.composite_ic_t)}</td></tr></tbody></table>`;
  $("pm-ind").innerHTML = h;
  $("pm-view").value = v.expected_bp !== undefined ? v.expected_bp : Math.round(r.ev_bp);
  $("pm-w").value = v.weight !== undefined ? Math.round(100*v.weight) : 50;
  blend();
  let s = "<table class='num'><thead><tr><th>Scenario</th><th>Move (bp)</th><th>"+r.falls_side+" P&L / 10m</th><th>Prob.</th></tr></thead><tbody>";
  for (const x of r.scenarios) s += `<tr><td>${x.name}</td><td>${fmt(x.d_bp,1,true)}</td><td>${fmt(x.pnl_falls_side/1e3,0,true)}k</td><td>${x.prob?x.prob+"%":""}</td></tr>`;
  $("pm-scen").innerHTML = s + "</tbody></table>";
  renderFV(r);
  $("pm-an").innerHTML = r.analogues.map(a => `${a.date}: <b>${fmt(a.fwd_bp,0,true)} bp</b>`).join(" · ");
  const hd = r.history; const i0 = hd.dates.findIndex(d => d >= "2005-01");
  const xs = hd.dates.slice(i0);
  Plotly.react("pm-chart", [
    {x: xs, y: hd.fwd.slice(i0), name: "actual 3m move (bp)", type: "bar", marker: {color: "#c2c2c2"}, hovertemplate: "%{y:+.0f} bp"},
    {x: xs, y: hd.composite.slice(i0), name: "model forecast made at the time (bp)", type: "scatter", line: {color: "#257de0", width: 2}, hovertemplate: "%{y:+.1f} bp"}],
    {template: "plotly_white", margin: {l: 50, r: 20, t: 30, b: 30}, legend: {orientation: "h", y: 1.12},
     font: {family: 'system-ui, -apple-system, "Segoe UI", sans-serif', size: 12}, hovermode: "x unified",
     title: {text: "Composite forecast vs what followed (next 3 months)", x: 0, font: {size: 13}}, bargap: 0},
    {displaylogo: false, responsive: true});
}
function renderFV(r){
  const fv = r.fair_value, hd = r.history;
  if (!fv) { $("pm-fv").innerHTML = "<p class='note'>No fair-value model for this instrument.</p>"; Plotly.purge("pm-fvchart"); return; }
  const i0 = hd.dates.findIndex(d => d >= "2005-01"), xs = hd.dates.slice(i0);
  Plotly.react("pm-fvchart", [
    {x: xs, y: hd.x.slice(i0), name: "level", line: {color: "#191919", width: 2}, hovertemplate: "%{y:.1f} bp"},
    {x: xs, y: hd.fv_lasso.slice(i0), name: "FV lasso", line: {color: "#257de0", width: 2}, hovertemplate: "%{y:.1f} bp"},
    {x: xs, y: hd.fv_factor.slice(i0), name: "FV factor", line: {color: "#f47230", width: 2, dash: "dot"}, hovertemplate: "%{y:.1f} bp"}],
    {template: "plotly_white", margin: {l: 50, r: 20, t: 30, b: 30}, legend: {orientation: "h", y: 1.12}, hovermode: "x unified",
     font: {family: 'system-ui, -apple-system, "Segoe UI", sans-serif', size: 12},
     title: {text: "Level vs walk-forward fair value (bp)", x: 0, font: {size: 13}}}, {displaylogo: false, responsive: true});
  const row = (m, q) => `<tr><td>${m}</td><td>${fmt(q.fv)}</td><td><b>${fmt(q.gap,1,true)}</b> <span class="se">${q.gap>0?"cheap":"rich"} for ${r.falls_side}</span></td>
    <td>${fmt(q.r2_window,2)}</td><td>${q.half_life_m===null?"–":fmt(q.half_life_m,1)+"m"}</td><td>${q.conv_3m_bp===null?"–":fmt(q.conv_3m_bp,1,true)}</td></tr>`;
  let h = `<table class="num"><thead><tr><th>Model</th><th>FV (bp)</th><th>Gap</th><th>R² (window)</th><th>Half-life</th><th>3m convergence (in-sample)</th></tr></thead><tbody>
    ${row("Lasso", fv.lasso)}${row("Factor", fv.factor)}</tbody></table>`;
  h += fv.drivers.length ? `<table class="num"><thead><tr><th>Lasso driver (${fv.n_selected} of ${fv.n_used})</th><th>bp per 1σ</th><th>Contribution today</th><th>Δ FV over 12m</th></tr></thead><tbody>
    ${fv.drivers.slice(0,8).map(d => `<tr><td>${d.label}</td><td>${fmt(d.coef_bp_per_sd,1,true)}</td><td>${fmt(d.contrib_bp,1,true)}</td><td>${fmt(d.chg12_bp,1,true)}</td></tr>`).join("")}</tbody></table>`
    : `<p class="note">The lasso selected no drivers in this window: no stable macro relationship, so FV = the window average.</p>`;
  h += `<p class="note"><b>Factors:</b> ${fv.factors.map(f => `F${f.factor} (${Math.round(100*f.var_share)}%): ${f.top.slice(0,2).join(", ")}`).join(" · ")}</p>`;
  const ev = DATA.meta.fv_evidence;
  if (ev) h += `<p class="note"><b>Does the gap close?</b> Pooled out-of-sample IC of gap vs next move (negative = closes): lasso
    3m ${fmt(ev.lasso[3].all,2,true)}, 12m ${fmt(ev.lasso[12].all,2,true)}; factor 3m ${fmt(ev.factor[3].all,2,true)}, 12m ${fmt(ev.factor[12].all,2,true)}.
    Historically, gaps have <i>not</i> reliably closed. Use fair value to understand what is priced and why, not to time entries. As indicators, the gaps get composite weight only if they earn it.</p>`;
  $("pm-fv").innerHTML = h;
}
function blend(){
  const r = R[$("pm-inst").value]; const view = parseFloat($("pm-view").value); const w = $("pm-w").value/100;
  $("pm-wv").textContent = Math.round(100*w) + "%";
  const ev = Number.isNaN(view) ? r.ev_bp : w*view + (1-w)*r.ev_bp;
  const total = -ev + r.carry_eq_bp, edge = total / r.sigma_bp;
  const side = edge > 0 ? r.falls_side : r.rises_side;
  const full = DATA.risk_budget / r.sigma_bp, dv01 = full * Math.min(Math.abs(edge)/0.5, 1);
  const pf = 100*phi(-ev/r.sigma_bp);
  const pWin = edge > 0 ? 100*phi(total/r.sigma_bp) : 100*phi(-total/r.sigma_bp);
  $("pm-out").innerHTML = `<table class='num'><tbody>
    <tr><td>Model composite EV</td><td>${fmt(r.ev_bp,1,true)} bp → ${r.model_side}, EV ${fmt(r.ev_pnl/1e3,0,true)}k</td></tr>
    <tr><td><b>Blended EV</b></td><td><b>${fmt(ev,1,true)} bp</b> (P(level falls) ${fmt(pf,0)}%)</td></tr>
    <tr><td><b>Trade</b></td><td><b>${side}</b>, edge ${fmt(Math.abs(edge),2)}σ, P(profit) ${fmt(pWin,0)}%</td></tr>
    <tr><td><b>Conviction</b></td><td>${(c => `<span class="cv cv-${c.t.toLowerCase()}">${c.t}</span> stronger than ${fmt(c.p,0)}% of past model signals. Model signals this strong hit ${fmt(c.hit,0)}%, avg ${fmt(c.pnl,2,true)}σ${$("pm-w").value>0?" (that record is the model's, not your view's)":""}`)(conv(edge))}</td></tr>
    <tr><td>Expected P&L (3m, incl. carry)</td><td>${fmt(Math.abs(total)*r.dv01_per_10m/1e3,0)}k per 10m · ${fmt(Math.abs(total)*dv01/1e3,0)}k at suggested size</td></tr>
    <tr><td>Suggested size</td><td>DV01 ${Math.round(dv01).toLocaleString()}/bp (≈${fmt(dv01/(r.duration*1e-4)/1e6,0)}m notional); full risk budget = ${Math.round(full).toLocaleString()}/bp</td></tr>
    <tr><td>1σ / 10% tail loss</td><td>${fmt(r.sigma_bp*dv01/1e3,0)}k / ${fmt(1.2816*r.sigma_bp*dv01/1e3,0)}k</td></tr></tbody></table>`;
}
$("pm-inst").addEventListener("change", e => render(e.target.value));
$("pm-view").addEventListener("input", blend); $("pm-w").addEventListener("input", blend);
document.querySelectorAll("tr.pick").forEach(tr => tr.addEventListener("click", () => {render(tr.dataset.inst); $("pm-inst").scrollIntoView({behavior: "smooth", block: "center"});}));
render(Object.keys(R)[0]);
})();
</script>"""
