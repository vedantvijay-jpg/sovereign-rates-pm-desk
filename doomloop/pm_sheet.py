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
from .indicators import INDICATORS, INSTRUMENTS, LABELS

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


def blend(r: dict, view_bp: float | None, weight: float) -> dict:
    """Blend the PM's expected move with the model composite and recompute odds/P&L/size."""
    w = float(np.clip(weight, 0, 1)) if view_bp is not None else 0.0
    ev = w * view_bp + (1 - w) * r["ev_bp"] if view_bp is not None else r["ev_bp"]
    sig, dv01 = r["sigma_bp"], r["dv01_per_10m"]
    total = -ev + r["carry_eq_bp"]
    edge = total / sig if sig > 0 else 0.0
    full = RISK_BUDGET / sig if sig > 0 else 0.0
    size = full * min(abs(edge) / 0.5, 1.0)
    return {"ev_bp": ev, "ev_total_bp": total, "ev_pnl": total * dv01,
            "p_fall": _phi(-ev / sig) * 100 if sig > 0 else np.nan, "edge": edge,
            "side": r["falls_side"] if edge > 0 else r["rises_side"], "dv01": size,
            "notional": size / (r["duration"] * 1e-4), "weight": w, "view_bp": view_bp}


def reliability(ic: float, t: float) -> str:
    if ic is None or np.isnan(ic):
        return "n/a"
    if ic > 0 and abs(t) >= 2:
        return "Significant"
    if ic >= 0.05:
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
            rows.append({"instrument": n, "asof": r["asof"], "indicator": d["label"],
                         "reading": d["value"], "percentile": d["percentile"], "ev_bp_3m": d["ev_bp"],
                         "ic_oos": d["ic_oos"], "ic_t": d["ic_t"], "hit_oos_pct": d["hit_oos"],
                         "weight": d["weight"], "bucket_mean_bp": d["bucket_mean"],
                         "bucket_p_fall_pct": d["bucket_p_fall"], "bucket_n": d["bucket_n"],
                         "reliability": reliability(d["ic_oos"], d["ic_t"])})
    return rows


def _clean(o):
    if isinstance(o, dict): return {k: _clean(v) for k, v in o.items()}
    if isinstance(o, list): return [_clean(v) for v in o]
    if isinstance(o, float) and (math.isnan(o) or math.isinf(o)): return None
    if isinstance(o, (np.floating, np.integer)): return _clean(o.item())
    return o


def to_json(res: dict, views: dict) -> str:
    return json.dumps(_clean({"horizon_m": H, "notional": NOTIONAL, "risk_budget": RISK_BUDGET,
                              "instruments": res, "views": views}))


# ============================================================ text report (CLI)
def text_report(res: dict, views: dict, focus: str | None = None) -> str:
    L = []
    L.append(f"PM DECISION SHEET  ·  horizon {H}m  ·  P&L per {NOTIONAL / 1e6:.0f}m notional  ·  "
             f"risk budget {RISK_BUDGET / 1e3:.0f}k (1σ, {H}m)")
    L.append("Sign convention: EV is the expected move in the level (bp). Negative = falls, which is good "
             "for the tightener/receiver/flattener.\n")
    hdr = f"{'Instrument':11s} {'Level':>7s} {'EV':>6s} {'σ':>5s} {'Carry':>6s} {'P(fall)':>7s} " \
          f"{'EV P&L':>8s} {'Edge':>5s}  {'Model call':10s} {'Comp IC':>8s}  {'Quality':11s} {'Your view':>9s} {'Blended':>8s}"
    L.append(hdr); L.append("-" * len(hdr))
    for n, r in res.items():
        v = views.get(n, {})
        b = blend(r, v.get("expected_bp"), v.get("weight", 0.5))
        L.append(f"{n:11s} {r['level_bp']:7.1f} {r['ev_bp']:+6.1f} {r['sigma_bp']:5.1f} {r['carry_eq_bp']:+6.1f} "
                 f"{r['p_fall']:6.0f}% {r['ev_pnl'] / 1e3:+7.0f}k {r['edge']:+5.2f}  {r['model_side']:10s} "
                 f"{r['composite_ic']:+8.2f}  {reliability(r['composite_ic'], r['composite_ic_t']):11s} "
                 f"{(f'{v['expected_bp']:+.0f}bp' if 'expected_bp' in v else '–'):>9s} "
                 f"{(f'{b['ev_bp']:+.1f}' if 'expected_bp' in v else '–'):>8s}")
    for n in ([focus] if focus else []):
        r = res[n]
        L.append(f"\n=== {n}  ({r['kind']}, level {r['level_bp']:.1f} bp as of {r['asof']}) ===")
        L.append(f"{'Indicator':30s} {'Reading':>9s} {'Pctl':>5s} {'EV bp':>7s} {'OOS IC':>7s} {'t':>5s} "
                 f"{'Hit%':>5s} {'Wt':>5s}  {'Quintile avg':>12s} {'P(fall)':>7s} {'n':>4s}  Quality")
        for d in r["indicators"]:
            f = lambda x, fmt: (fmt.format(x) if x is not None and not np.isnan(x) else "–")
            L.append(f"{d['label']:30s} {f(d['value'], '{:9.2f}')} {f(d['percentile'], '{:4.0f}%')} "
                     f"{f(d['ev_bp'], '{:+7.1f}')} {f(d['ic_oos'], '{:+7.2f}')} {f(d['ic_t'], '{:+5.1f}')} "
                     f"{f(d['hit_oos'], '{:4.0f}%')} {d['weight']:5.0%}  {f(d['bucket_mean'], '{:+12.1f}')} "
                     f"{f(d['bucket_p_fall'], '{:6.0f}%')} {d['bucket_n']:4d}  {reliability(d['ic_oos'], d['ic_t'])}")
        L.append(f"\nScenarios ({r['falls_side']} P&L per {NOTIONAL / 1e6:.0f}m, incl. carry):")
        for s in r["scenarios"]:
            p = f"{s['prob']}%" if s["prob"] else "  "
            L.append(f"  {s['name']:44s} {s['d_bp']:+7.1f} bp   {s['pnl_falls_side'] / 1e3:+8.0f}k   {p}")
        L.append("\nClosest historical analogues (indicator profile) and what followed over 3m:")
        L.append("  " + "  ".join(f"{a['date']} ({a['fwd_bp']:+.0f}bp)" for a in r["analogues"]))
        b = blend(r, views.get(n, {}).get("expected_bp"), views.get(n, {}).get("weight", 0.5))
        L.append(f"\nSizing: full-risk DV01 {r['full_risk_dv01']:,.0f}/bp; model-scaled {r['model_dv01']:,.0f}/bp "
                 f"({r['model_side']}). With your view: {b['side']} {b['dv01']:,.0f}/bp "
                 f"(≈{b['notional'] / 1e6:.0f}m notional), EV {b['ev_pnl'] / 1e3:+.0f}k, P(fall) {b['p_fall']:.0f}%.")
    return "\n".join(L)


# ============================================================ dashboard section
def ic_heatmap(res: dict):
    import plotly.graph_objects as go
    from . import config as C
    names = list(res)
    Z = np.array([[d["ic_oos"] if d["ic_oos"] is not None else np.nan for d in res[n]["indicators"]] for n in names])
    T = np.array([[d["ic_t"] if d["ic_t"] is not None else np.nan for d in res[n]["indicators"]] for n in names])
    txt = [[("–" if np.isnan(z) else f"{z:+.2f}{'*' if abs(t) >= 2 else ''}") for z, t in zip(zr, tr)]
           for zr, tr in zip(Z, T)]
    comp = [res[n]["composite_ic"] for n in names]
    fig = go.Figure(go.Heatmap(
        z=np.column_stack([Z, comp]), x=[LABELS[k] for k in INDICATORS] + ["<b>Composite</b>"], y=names,
        zmid=0, zmin=-0.4, zmax=0.4, colorscale=[[0, "#dc3c3d"], [0.5, "#efefef"], [1, "#257de0"]],
        text=[r + [f"{c:+.2f}" if c is not None else "–"] for r, c in zip(txt, comp)],
        texttemplate="%{text}", xgap=2, ygap=2, colorbar=dict(title="OOS IC", thickness=10),
        hovertemplate="%{y} · %{x}<br>walk-forward IC %{z:+.2f}<extra></extra>"))
    fig.update_layout(template="plotly_white", height=430, margin=dict(l=90, r=20, t=10, b=90),
                      font=dict(family='system-ui, -apple-system, "Segoe UI", sans-serif', size=12, color=C.INK))
    fig.update_yaxes(autorange="reversed")
    fig.update_xaxes(tickangle=-30)
    return fig


def html_section(res: dict, views: dict, heat_html: str = "") -> str:
    rows = []
    for n, r in res.items():
        v = views.get(n, {}); b = blend(r, v.get("expected_bp"), v.get("weight", 0.5))
        rel = reliability(r["composite_ic"], r["composite_ic_t"])
        rows.append(
            f"<tr data-inst='{html.escape(n)}' class='pick'><td><b>{html.escape(n)}</b></td><td>{r['level_bp']:.1f}</td>"
            f"<td>{r['ev_bp']:+.1f}</td><td>{r['sigma_bp']:.1f}</td><td>{r['carry_eq_bp']:+.1f}</td>"
            f"<td>{r['p_fall']:.0f}%</td><td>{r['ev_pnl'] / 1e3:+.0f}k</td><td>{r['edge']:+.2f}</td>"
            f"<td>{r['model_side']}</td><td>{r['composite_ic']:+.2f} <span class='se'>(t {r['composite_ic_t']:+.1f})</span></td>"
            f"<td><span class='rel rel-{rel.split()[0].lower()}'>{rel}</span></td>"
            f"<td>{(f'{v['expected_bp']:+.0f} bp @ {b['weight']:.0%}' if 'expected_bp' in v else '–')}</td>"
            f"<td>{(f'<b>{b['side']}</b> {b['ev_pnl'] / 1e3:+.0f}k' if 'expected_bp' in v else '–')}</td></tr>")
    board = ("<table class='num'><thead><tr><th>Instrument</th><th>Level (bp)</th><th>Model EV 3m (bp)</th><th>σ 3m (bp)</th>"
             "<th>Carry 3m (bp eq.)</th><th>P(level falls)</th><th>EV P&L / 10m</th><th>Edge (EV/σ)</th><th>Model call</th>"
             "<th>Composite OOS IC</th><th>Signal quality</th><th>Your view</th><th>Blended call</th></tr></thead>"
             f"<tbody>{''.join(rows)}</tbody></table>")
    data = to_json(res, views).replace("</", "<\\/")
    return (SECTION.replace("{{BOARD}}", board).replace("{{DATA}}", data).replace("{{HEAT}}", heat_html)
            .replace("{{OPTIONS}}", "".join(f"<option>{html.escape(n)}</option>" for n in res)))


SECTION = r"""
<section id="pm"><h2>PM decision sheet</h2>
<p class="lede">Each indicator's reading is turned into an expected 3-month move in the instrument with a walk-forward regression, so no future data is used.
The <b>OOS IC</b> (out-of-sample information coefficient) is the rank correlation between those forecasts and what actually happened. Its t-stat corrects for overlapping windows, and |t| ≥ 2 counts as significant.
The composite weights indicators by their <i>past</i> positive IC only. EV P&L is for the side that profits when the level falls (tightener / receiver / flattener) and includes carry. The model is evidence for your call, not the call itself. Click a row to drill down.</p>
<div class="card">{{BOARD}}</div>
<div class="card">{{HEAT}}<p class="note">Walk-forward IC by instrument and indicator. * = |t| ≥ 2. Negative values mean the historical relationship has flipped out of sample, so the composite ignores that indicator for that instrument.
Today's composite weights (the "Wt" column in the drill-down) use only the IC that was known at the time, so they can differ from the full-period IC shown here.</p></div>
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
const rel = (ic,t) => ic===null?"n/a":(ic>0&&Math.abs(t)>=2?"Significant":(ic>=0.05?"Weak":"No edge"));
function render(n){
  const r = R[n]; const v = V[n] || {};
  $("pm-inst").value = n;
  $("pm-head").innerHTML = `<b>${n}</b> · level ${fmt(r.level_bp)} bp (${r.asof}) · σ<sub>3m</sub> ${fmt(r.sigma_bp)} bp · carry ${fmt(r.carry_bp_yr,0)} bp/yr · DV01 ${Math.round(r.dv01_per_10m).toLocaleString()} per 10m`;
  let h = "<table class='num'><thead><tr><th>Indicator</th><th>Reading</th><th>Pctl</th><th>EV (bp)</th><th>OOS IC</th><th>Hit</th><th>Wt</th><th>Same-quintile history</th><th>Quality</th></tr></thead><tbody>";
  for (const d of r.indicators){
    const q = rel(d.ic_oos, d.ic_t);
    h += `<tr><td>${d.label}</td><td>${fmt(d.value,2)}</td><td>${fmt(d.percentile,0)}%</td><td>${fmt(d.ev_bp,1,true)}</td>
      <td>${fmt(d.ic_oos,2,true)}${d.ic_t!==null&&Math.abs(d.ic_t)>=2?"*":""}</td><td>${fmt(d.hit_oos,0)}%</td><td>${Math.round(100*d.weight)}%</td>
      <td>${d.bucket_n?`${fmt(d.bucket_mean,1,true)} bp avg, falls ${fmt(d.bucket_p_fall,0)}% (n=${d.bucket_n})`:"–"}</td>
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
