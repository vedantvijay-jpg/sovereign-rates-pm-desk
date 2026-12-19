"""Interactive HTML dashboard (Plotly, single self-contained file) + static PNGs."""
from __future__ import annotations

import html
from datetime import datetime

import numpy as np
import plotly.graph_objects as go
from plotly.offline import get_plotlyjs, get_plotlyjs_version
from plotly.subplots import make_subplots

from . import config as C
from .analytics import regime
from .transmission import FACTOR_LABEL, FACTORS, breakeven_shock, cet1_hit

FONT = 'system-ui, -apple-system, "Segoe UI", sans-serif'
CRISIS_BANDS = [("2010-04", "2012-08", "EZ crisis"), ("2022-09", "2022-10", "LDI"),
                ("2023-03", "2023-05", "SVB")]


def _layout(fig, title=None, height=420, **kw):
    fig.update_layout(
        template="plotly_white", height=height, font=dict(family=FONT, size=12, color=C.INK),
        title=dict(text=title, x=0, font=dict(size=14)) if title else None,
        margin=dict(l=50, r=90, t=50 if title else 20, b=40), hovermode="x unified",
        paper_bgcolor="#ffffff", plot_bgcolor="#ffffff",
        legend=dict(orientation="h", y=1.08, x=0, font=dict(color=C.INK2)), **kw)
    fig.update_xaxes(showgrid=False, linecolor=C.AXIS, tickfont=dict(color=C.INK2))
    fig.update_yaxes(gridcolor=C.GRID, zeroline=True, zerolinecolor=C.AXIS,
                     tickfont=dict(color=C.INK2), title_font=dict(color=C.INK2))
    return fig


def _shade(fig, start="2000-01", rows=None, labels=True):
    for a, b, lbl in CRISIS_BANDS:
        if a < start: continue
        kw = dict(x0=a, x1=b, fillcolor="#efefef", opacity=0.7, line_width=0, layer="below")
        if rows:
            for r in rows: fig.add_vrect(row=r, col=1, **kw)
        else:
            ann = (dict(annotation_text=lbl, annotation_position="top left",
                        annotation_font_color=C.INK2, annotation_font_size=10)
                   if labels and lbl == "EZ crisis" else {})
            fig.add_vrect(**kw, **ann)


def _endlabel(fig, x, y, text, color, **kw):
    i = np.flatnonzero(~np.isnan(y))
    if len(i):
        fig.add_annotation(x=x[i[-1]], y=y[i[-1]], text=f"<b>{text}</b>", showarrow=False,
                           xanchor="left", xshift=6, font=dict(color=C.INK, size=11), **kw)


def _d(dates):
    return dates.astype("datetime64[D]").astype(str)


# ============================================================ figures
def fig_daily_yields(D):
    W = D.window(str(D.dates[-1] - np.timedelta64(3 * 365, "D")))
    fig = go.Figure()
    x = _d(W.dates)
    for c in ["US", "UK", "JP", "DE"]:
        y = W[f"{c} 10Y"]
        fig.add_trace(go.Scatter(x=x, y=y, name=C.NAMES[c], line=dict(color=C.COLORS[c], width=2),
                                 hovertemplate="%{y:.2f}%"))
        _endlabel(fig, x, y, c, C.COLORS[c])
    return _layout(fig, "10Y government bond yields, daily (%)", yaxis_title="%")


def fig_monthly_yields(M):
    W = M.window("2000-01")
    fig = go.Figure(); x = _d(W.dates)
    for c in ["IT", "FR", "UK", "US", "JP", "DE"]:
        y = W[f"{c} 10Y"]
        fig.add_trace(go.Scatter(x=x, y=y, name=C.NAMES[c], hovertemplate="%{y:.2f}%",
                                 line=dict(color=C.COLORS[c], width=2 if c != "DE" else 1.5,
                                           dash="dot" if c == "DE" else None)))
    _shade(fig)
    _layout(fig, "10Y yields since 2000, monthly average (%)", yaxis_title="%")
    fig.update_layout(margin=dict(t=90), legend=dict(y=1.16))
    return fig


def fig_spreads(M, S):
    names = ["IT-DE", "FR-DE", "FR-IT", "UK-DE", "US-DE", "JP-US"]
    col = {"IT-DE": "IT", "FR-DE": "FR", "FR-IT": "FR", "UK-DE": "UK", "US-DE": "US", "JP-US": "JP"}
    fig = make_subplots(rows=2, cols=3, subplot_titles=[f"{n} (bp)" for n in names],
                        shared_xaxes=True, vertical_spacing=0.12, horizontal_spacing=0.06)
    m = M.dates >= np.datetime64("2007-01-01")
    x = _d(M.dates[m])
    for k, n in enumerate(names):
        r, c = k // 3 + 1, k % 3 + 1
        y = S[n][m]
        fig.add_trace(go.Scatter(x=x, y=y, name=n, showlegend=False, hovertemplate="%{y:.0f} bp",
                                 line=dict(color=C.COLORS[col[n]], width=2)), r, c)
        i = np.flatnonzero(~np.isnan(y))[-1]
        fig.add_trace(go.Scatter(x=[x[i]], y=[y[i]], mode="markers+text", showlegend=False,
                                 marker=dict(size=8, color=C.COLORS[col[n]], line=dict(color="#fff", width=2)),
                                 text=[f"{y[i]:.0f}"], textposition="top left",
                                 textfont=dict(color=C.INK, size=11), hoverinfo="skip"), r, c)
        for a, b, _ in CRISIS_BANDS[:1]:
            fig.add_vrect(x0=a, x1=b, fillcolor="#efefef", opacity=0.7, line_width=0, layer="below", row=r, col=c)
    _layout(fig, None, height=520)
    fig.update_layout(hovermode="x")
    return fig


def fig_curves(D):
    W = D.window(str(D.dates[-1] - np.timedelta64(5 * 365, "D")))
    x = _d(W.dates)
    fig = make_subplots(rows=1, cols=2, subplot_titles=["US Treasury 10s30s curve (bp)", "JGB 10s30s curve (bp)"],
                        horizontal_spacing=0.08)
    fig.add_trace(go.Scatter(x=x, y=100 * (W["US 30Y"] - W["US 10Y"]), name="UST 10s30s",
                             line=dict(color=C.COLORS["US"], width=2), hovertemplate="%{y:.0f} bp"), 1, 1)
    fig.add_trace(go.Scatter(x=x, y=100 * (W["JP 30Y"] - W["JP 10Y"]), name="JGB 10s30s",
                             line=dict(color=C.COLORS["JP"], width=2), hovertemplate="%{y:.0f} bp"), 1, 2)
    return _layout(fig, None, height=320, showlegend=False)


def fig_doom_heatmap(M, mon):
    m = M.dates >= np.datetime64("2007-01-01")
    Z = np.vstack([mon[c]["score"][m] for c in C.COUNTRIES])
    fig = go.Figure(go.Heatmap(
        z=Z, x=_d(M.dates[m]), y=[C.NAMES[c] for c in C.COUNTRIES], zmin=0, zmax=1.5,
        colorscale=[[0, "#ffffff"], [0.17, "#cce3fd"], [0.4, "#6aabf1"], [0.67, "#1b64be"], [1, "#0e3d7e"]],
        colorbar=dict(title="score", thickness=10, tickvals=[0, 0.25, 0.6, 1.0, 1.5],
                      ticktext=["0", "0.25 Watch", "0.6 Alert", "1.0 Doom loop", "1.5"]),
        xgap=0, ygap=2, hovertemplate="%{y}<br>%{x|%b %Y}<br>score %{z:.2f}<extra></extra>"))
    _layout(fig, None, height=300)
    fig.update_layout(hovermode="closest")
    fig.update_yaxes(autorange="reversed", gridcolor="rgba(0,0,0,0)")
    return fig


def fig_doom_country(M, mon):
    """Sovereign metric over bank stress over co-movement, one country at a time."""
    m = M.dates >= np.datetime64("2005-01-01")
    x = _d(M.dates[m])
    fig = make_subplots(rows=3, cols=1, shared_xaxes=True, vertical_spacing=0.05, row_heights=[0.4, 0.35, 0.25],
                        subplot_titles=["Sovereign stress metric (bp)",
                                        "Bank-stress index (z): equity drawdown, volatility, ECB CISS",
                                        "24m correlation of monthly changes (sovereign vs bank stress)"])
    vis = []
    for k, c in enumerate(C.COUNTRIES):
        d = mon[c]; col = C.COLORS[c]; show = k == 0
        fig.add_trace(go.Scatter(x=x, y=d["sov"][m], name=C.SOV_METRIC[c], visible=show,
                                 line=dict(color=col, width=2), hovertemplate="%{y:.0f} bp"), 1, 1)
        fig.add_trace(go.Scatter(x=x, y=d["bsi"][m], name="bank stress", visible=show,
                                 line=dict(color=C.INK2, width=2), hovertemplate="%{y:.2f} z"), 2, 1)
        fig.add_trace(go.Bar(x=x, y=d["corr"][m], name="correlation", visible=show,
                             marker=dict(color=np.where(d["corr"][m] > 0.3, C.STATUS["Alert"], "#c2c2c2"), line_width=0),
                             hovertemplate="%{y:.2f}"), 3, 1)
        vis.append(c)
    n = 3
    buttons = [dict(label=C.NAMES[c], method="update",
                    args=[{"visible": [j // n == k for j in range(n * len(C.COUNTRIES))]}])
               for k, c in enumerate(C.COUNTRIES)]
    _shade(fig, "2005-01", rows=[1, 2, 3])
    fig.add_hline(y=1.0, line=dict(color=C.STATUS["Alert"], dash="dot", width=1), row=2, col=1)
    fig.add_hline(y=0.3, line=dict(color=C.STATUS["Alert"], dash="dot", width=1), row=3, col=1)
    _layout(fig, None, height=640, showlegend=False,
            updatemenus=[dict(buttons=buttons, direction="down", x=0, y=1.12, xanchor="left",
                              bgcolor="#fff", bordercolor=C.AXIS, font=dict(color=C.INK))])
    return fig


def fig_irf(trans):
    """Cumulative impulse responses, dropdown by country; crisis vs full sample."""
    titles = ["Sovereign shock → sovereign (bp)", "Sovereign shock → bank stress (z)",
              "Bank-stress shock → sovereign (bp)", "Bank-stress shock → bank stress (z)"]
    fig = make_subplots(rows=2, cols=2, subplot_titles=titles, vertical_spacing=0.14, horizontal_spacing=0.08)
    cells = [(0, 0, 1, 1), (1, 0, 1, 2), (0, 1, 2, 1), (1, 1, 2, 2)]  # (resp, shock, row, col)
    per = 0; vis_map = []
    for k, c in enumerate(C.COUNTRIES):
        cnt = 0
        for regime_, style in [("crisis", dict(color=C.COLORS[c], width=2)),
                               ("full", dict(color=C.INK2, width=2, dash="dot"))]:
            if regime_ not in trans[c]: continue
            T = trans[c][regime_]; h = np.arange(T["irf"].shape[0])
            for resp, shock, r, cc in cells:
                if T["bands"] is not None and regime_ == "crisis":
                    lo, hi = T["bands"][0][:, resp, shock], T["bands"][1][:, resp, shock]
                    fig.add_trace(go.Scatter(x=np.r_[h, h[::-1]], y=np.r_[hi, lo[::-1]], fill="toself",
                                             fillcolor="rgba(37,125,224,0.12)", line=dict(width=0),
                                             hoverinfo="skip", showlegend=False, visible=k == 0), r, cc)
                    cnt += 1
                fig.add_trace(go.Scatter(x=h, y=T["irf"][:, resp, shock], visible=k == 0,
                                         name=f"{'2008-13 crisis' if regime_ == 'crisis' else 'full sample'}",
                                         showlegend=(r, cc) == (1, 1), line=style,
                                         hovertemplate="%{y:.2f}"), r, cc)
                cnt += 1
        vis_map.append(cnt)
    tot = sum(vis_map); starts = np.cumsum([0] + vis_map)
    buttons = [dict(label=C.NAMES[c], method="update",
                    args=[{"visible": [starts[k] <= j < starts[k + 1] for j in range(tot)]}])
               for k, c in enumerate(C.COUNTRIES)]
    _layout(fig, None, height=560, updatemenus=[dict(buttons=buttons, x=0, y=1.14, xanchor="left",
                                                     bgcolor="#fff", bordercolor=C.AXIS)])
    fig.update_xaxes(title_text="months after 1 s.d. shock", row=2)
    fig.update_layout(hovermode="x", legend=dict(x=0.25, y=1.14))
    return fig


def fig_cet1():
    shocks = np.arange(0, 801, 10)
    fig = go.Figure()
    for c in C.COUNTRIES:
        y = C.BANK_BOOK[c]["cet1"] - np.array([cet1_hit(c, s) for s in shocks])
        fig.add_trace(go.Scatter(x=shocks, y=y, name=C.NAMES[c], line=dict(color=C.COLORS[c], width=2),
                                 hovertemplate="CET1 %{y:.1f}%"))
    fig.add_hline(y=C.CET1_FLOOR, line=dict(color=C.STATUS["Doom loop"], dash="dash", width=1.5),
                  annotation_text=f"CET1 floor {C.CET1_FLOOR}%", annotation_position="bottom left",
                  annotation_font_color=C.INK2)
    _layout(fig, "Bank CET1 ratio vs parallel shock to domestic sovereign yields",
            xaxis_title="yield shock (bp)", yaxis_title="CET1 ratio (%)")
    fig.update_layout(hovermode="x unified")
    return fig


def fig_stress(rows):
    scen = list(dict.fromkeys(r["scenario"] for r in rows))
    fig = go.Figure()
    for c in C.COUNTRIES:
        ys = [next(r["d_sov"] for r in rows if r["scenario"] == s and r["country"] == c) for s in scen]
        fig.add_trace(go.Bar(y=scen, x=ys, name=C.NAMES[c], orientation="h",
                             marker=dict(color=C.COLORS[c], line=dict(color="#fff", width=1)),
                             hovertemplate=f"{C.NAMES[c]}: %{{x:+.0f}} bp<extra></extra>"))
    _layout(fig, "Stressed move in sovereign stress metric (bp, incl. doom-loop feedback for macro scenarios)",
            height=480, barmode="group", bargap=0.25, bargroupgap=0.05, xaxis_title="bp")
    fig.update_layout(hovermode="y unified")
    fig.update_yaxes(autorange="reversed", gridcolor="rgba(0,0,0,0)")
    fig.update_xaxes(showgrid=True, gridcolor=C.GRID)
    return fig


def fig_backtests(results):
    n = len(results)
    fig = make_subplots(rows=2, cols=n, shared_xaxes="columns", vertical_spacing=0.08, horizontal_spacing=0.06,
                        row_heights=[0.55, 0.45], subplot_titles=[r.name for r in results] + [""] * n)
    for j, r in enumerate(results, start=1):
        x = _d(r.dates)
        col = C.COLORS[r.name[:2]] if r.name[:2] in C.COLORS else C.COLORS["IT"]
        fig.add_trace(go.Scatter(x=x, y=r.equity / 1e6, name="strategy", showlegend=j == 1,
                                 line=dict(color=col, width=2), hovertemplate="€/£/$ %{y:.2f}m"), 1, j)
        fig.add_trace(go.Scatter(x=x, y=r.bench_equity / 1e6, name="always-tightener benchmark",
                                 showlegend=j == 1, line=dict(color=C.INK2, width=1.5, dash="dot"),
                                 hovertemplate="%{y:.2f}m"), 1, j)
        fig.add_trace(go.Scatter(x=x, y=r.spread, name="spread", showlegend=False,
                                 line=dict(color=C.INK2, width=1.2), hovertemplate="%{y:.0f} bp"), 2, j)
        for side, colr, lbl in [(1, C.STATUS["Calm"], "tightener held"), (-1, C.STATUS["Doom loop"], "widener held")]:
            mk = r.pos == side
            fig.add_trace(go.Scatter(x=x[mk], y=r.spread[mk], mode="markers", name=lbl, showlegend=j == 1,
                                     marker=dict(size=4 if r.params.ppy > 12 else 6, color=colr),
                                     hovertemplate=lbl + " %{y:.0f} bp"), 2, j)
        fig.update_yaxes(title_text="P&L (m)" if j == 1 else None, row=1, col=j)
        fig.update_yaxes(title_text="spread (bp)" if j == 1 else None, row=2, col=j)
    _layout(fig, None, height=560)
    fig.update_layout(hovermode="x", legend=dict(y=1.1))
    return fig


def fig_sweep(Z, lookbacks, zs, name):
    fig = go.Figure(go.Heatmap(z=Z, x=[f"z={v}" for v in zs], y=[f"{v}" for v in lookbacks], zmid=0,
                               colorscale=[[0, "#dc3c3d"], [0.5, "#efefef"], [1, "#257de0"]],
                               text=np.round(Z, 2), texttemplate="%{text}", xgap=2, ygap=2,
                               hovertemplate="lookback %{y}, entry %{x}<br>Sharpe %{z:.2f}<extra></extra>",
                               colorbar=dict(title="Sharpe", thickness=10)))
    _layout(fig, f"{name}: Sharpe across lookback × entry threshold", height=300,
            yaxis_title="lookback (bars)")
    fig.update_layout(hovermode="closest")
    return fig


# ============================================================ HTML assembly
def _table(header, rows, cls=""):
    h = "".join(f"<th>{html.escape(str(x))}</th>" for x in header)
    b = "".join("<tr>" + "".join(f"<td>{x}</td>" for x in r) + "</tr>" for r in rows)
    return f'<table class="{cls}"><thead><tr>{h}</tr></thead><tbody>{b}</tbody></table>'


def _badge(lbl):
    icon = {"Calm": "●", "Watch": "▲", "Alert": "◆", "Doom loop": "✖"}.get(lbl, "–")
    col = C.STATUS.get(lbl, "#c2c2c2")
    return f'<span class="badge"><span style="color:{col}">{icon}</span> {lbl}</span>'


def _fmt_ccy(x):
    return f"{x / 1e6:+.2f}m"


def build_html(ctx: dict, plotly_cdn: bool = False) -> str:
    M, D, S, mon = ctx["M"], ctx["D"], ctx["S"], ctx["mon"]
    figs = {k: f.to_html(full_html=False, include_plotlyjs=False, config={"displaylogo": False})
            for k, f in ctx["figs"].items()}

    # KPI tiles
    tiles = []
    for c in C.COUNTRIES + ["DE"]:
        y = M[f"{c} 10Y"]; i = np.flatnonzero(~np.isnan(y))[-1]
        d1 = 100 * (y[i] - y[i - 1]); d12 = 100 * (y[i] - y[i - 12])
        dk = f"{c} 10Y"
        dd, dv = D.last_valid(dk) if dk in D else (M.dates[i], y[i])
        lvl = dv if dk in D else y[i]
        sub = ""
        if c in C.COUNTRIES:
            sc = mon[c]["score"]; j = np.flatnonzero(~np.isnan(sc))
            lbl = regime(sc[j[-1]]) if len(j) else "n/a"
            sub = _badge(lbl)
        tiles.append(f"""<div class="tile"><div class="tl"><span class="dot" style="background:{C.COLORS[c]}"></span>{C.NAMES[c]} 10Y</div>
<div class="tv">{lvl:.2f}%</div><div class="ts">{d1:+.0f} bp 1m · {d12:+.0f} bp 12m</div>
<div class="ts">as of {str(dd)[:10] if dk in D else str(M.dates[i])[:7]}</div>{sub}</div>""")

    # transmission table
    trows = []
    for c in C.COUNTRIES:
        t = ctx["trans"][c]
        cr, fu = t.get("crisis"), t.get("full")
        f = lambda T, k, fmt: (fmt.format(T[k]) if T else "–")
        trows.append([C.NAMES[c], f(cr, "sov_to_bank", "{:+.2f}"), f(fu, "sov_to_bank", "{:+.2f}"),
                      f(cr, "bank_to_sov", "{:+.1f}"), f(fu, "bank_to_sov", "{:+.1f}"),
                      f(cr, "amp", "{:.2f}×"), f(fu, "amp", "{:.2f}×"),
                      f"{breakeven_shock(c):.0f} bp"])
    trans_tbl = _table(["Country", "Sov→bank (crisis)", "Sov→bank (full)", "Bank→sov (crisis)",
                        "Bank→sov (full)", "Amplifier (crisis)", "Amplifier (full)", "Shock to CET1 floor"],
                       trows, "num")

    sm = ctx["sm"]
    crow = [[C.NAMES[c]] + [(f"{sm.beta[c][k + 1]:+.1f}* <span class='se'>prior</span>"
                             if FACTORS[k] in sm.restricted[c] else
                             f"{sm.beta[c][k + 1]:+.1f} <span class='se'>({sm.se[c][k + 1]:.1f})</span>")
                            for k in range(len(FACTORS))] + [f"{sm.r2[c]:.2f}", sm.n[c]] for c in C.COUNTRIES]
    coef_tbl = _table(["Country"] + [FACTOR_LABEL[f] for f in FACTORS] + ["R²", "n"], crow, "num")

    srows = []
    for r in ctx["stress"]:
        srows.append([r["scenario"], C.NAMES[r["country"]], f"{r['d_sov_direct']:+.0f}",
                      f"{r['amplifier']:.2f}×", f"{r['d_sov']:+.0f}", f"{r['cet1_hit']:.2f}",
                      f"{r['cet1_after']:.1f}%", _badge("Doom loop") if r["breach"] else _badge("Calm")
                      .replace("Calm", "OK")])
    stress_tbl = _table(["Scenario", "Country", "Direct Δ (bp)", "Feedback", "Total Δ (bp)",
                         "CET1 hit (pp)", "CET1 after", "Floor"], srows, "num scroll")

    brows = []
    for r in ctx["bt"]:
        m = r.metrics
        brows.append([r.name, _fmt_ccy(m["Total P&L"]), _fmt_ccy(m["Ann. P&L"]), f"{m['Sharpe']:.2f}",
                      _fmt_ccy(m["Max drawdown"]), f"{m['Hit rate']:.0%}" if not np.isnan(m["Hit rate"]) else "–",
                      m["Round trips"], f"{m['Time in market']:.0%}", f"{m['Benchmark Sharpe']:.2f}",
                      f"<b>{r.trades[-1].side if r.trades else 'FLAT'}</b>"])
    bt_tbl = _table(["Instrument", "Total P&L", "Ann. P&L", "Sharpe", "Max DD", "Hit rate", "Round trips",
                     "In market", "Bench Sharpe", "Current book"], brows, "num")
    trade_rows = []
    for r in ctx["bt"]:
        for t in r.trades[-4:]:
            trade_rows.append([r.name, t.date[:10], t.action, t.side, f"{t.spread_bp:.0f}", f"{t.z:+.2f}",
                               html.escape(t.reason), _fmt_ccy(t.pnl_closed) if t.pnl_closed else ""])
    trades_tbl = _table(["Instrument", "Date", "Action", "Side", "Spread", "z", "Reason", "Closed P&L"],
                        trade_rows, "num scroll")

    bullets = "".join(f"<li>{b}</li>" for b in ctx["commentary"])
    asof = datetime.now().strftime("%d %b %Y")
    return f"""<!DOCTYPE html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Sovereign Rates PM Desk</title>
{f'<script src="https://cdn.plot.ly/plotly-{get_plotlyjs_version()}.min.js" charset="utf-8"></script>' if plotly_cdn else '<script>' + get_plotlyjs() + '</script>'}
<style>
:root{{--ink:{C.INK};--ink2:{C.INK2};--grid:{C.GRID};--plane:#f9f9f9;--surface:#fff}}
*{{box-sizing:border-box}} body{{margin:0;background:var(--plane);color:var(--ink);font-family:{FONT};line-height:1.45}}
header{{padding:28px 32px 8px}} h1{{font-size:22px;margin:0 0 4px}} .sub{{color:var(--ink2);font-size:13px}}
nav{{position:sticky;top:0;z-index:50;background:var(--plane);padding:8px 32px;border-bottom:1px solid var(--grid);display:flex;gap:18px;flex-wrap:wrap}}
nav a{{color:var(--ink2);text-decoration:none;font-size:13px}} nav a:hover{{color:var(--ink)}}
main{{padding:8px 32px 48px;max-width:1500px}}
section{{margin-top:28px}} h2{{font-size:17px;margin:0 0 4px}} .lede{{color:var(--ink2);font-size:13px;margin:0 0 12px;max-width:980px}}
.card{{background:var(--surface);border:1px solid rgba(11,11,11,.10);border-radius:10px;padding:12px 14px;margin-bottom:14px}}
.grid2{{display:grid;grid-template-columns:1fr 1fr;gap:14px}} @media(max-width:1000px){{.grid2{{grid-template-columns:1fr}}}}
.tiles{{display:grid;grid-template-columns:repeat(auto-fit,minmax(170px,1fr));gap:12px}}
.tile{{background:var(--surface);border:1px solid rgba(11,11,11,.10);border-radius:10px;padding:12px 14px}}
.tl{{font-size:12px;color:var(--ink2);display:flex;align-items:center;gap:6px}} .dot{{width:9px;height:9px;border-radius:50%;display:inline-block}}
.tv{{font-size:26px;font-weight:600;margin:4px 0 2px}} .ts{{font-size:12px;color:var(--ink2);font-variant-numeric:tabular-nums}}
.badge{{white-space:nowrap;display:inline-block;margin-top:6px;font-size:12px;border:1px solid rgba(11,11,11,.12);border-radius:999px;padding:1px 8px;color:var(--ink)}}
ul.comm{{margin:0;padding-left:18px}} ul.comm li{{margin:4px 0;font-size:14px}}
table{{border-collapse:collapse;width:100%;font-size:12.5px}} th{{text-align:left;color:var(--ink2);font-weight:500;border-bottom:1px solid #c2c2c2;padding:6px 8px;background:#fff}} .scroll th{{position:sticky;top:0}}
td{{border-bottom:1px solid var(--grid);padding:5px 8px}} table.num td{{font-variant-numeric:tabular-nums}}
.scroll{{display:block;max-height:420px;overflow:auto}} .se{{color:var(--ink2);font-size:11px}}
.note{{font-size:12px;color:var(--ink2)}}
.stale{{margin:12px 32px 0;padding:10px 14px;border:1px solid #f18a59;border-radius:8px;background:#fff4ee;font-size:13px}}
.h3{{display:block;font-size:13px;margin:10px 0 4px}} tr.pick{{cursor:pointer}} tr.pick:hover td{{background:#f4f8fe}}
.rel{{white-space:nowrap;font-size:11.5px;border-radius:999px;padding:1px 8px;border:1px solid rgba(11,11,11,.12)}}
.rel-strong{{background:#cce3fd}} .rel-moderate{{background:#e8f1fc}} .rel-weak{{background:#f6f6f6}} .rel-no{{color:var(--ink2)}}
.cv{{white-space:nowrap;font-size:11.5px;font-weight:600;border-radius:4px;padding:1px 7px}} .cv-high{{background:#1b64be;color:#fff}} .cv-medium{{background:#6aabf1;color:#0b0b0b}} .cv-low{{background:#cce3fd;color:#0b0b0b}} .cv-noise{{background:#efefef;color:#666}}
.blend{{display:grid;gap:8px;margin:4px 0 8px;font-size:13px}} .blend input[type=number]{{width:90px;margin-left:6px}}
.blend input[type=range]{{width:220px;vertical-align:middle}} select{{font:inherit;padding:3px 6px}} code{{background:#f1f1f1;padding:1px 4px;border-radius:4px}}
</style></head><body>
<header><h1>Sovereign Rates PM Desk</h1>
<div class="sub" style="font-size:14px;color:var(--ink)">Model signals, discretionary calls, live P&amp;L across euro-area, UK, US and Japanese government bonds</div>
<div class="sub">Italy · France · United Kingdom · United States · Japan, benchmarked to the German Bund · data as of {asof} ·
sources: ECB, Eurostat, Bundesbank, Bank of England, US Treasury, Japan MoF, OECD, Economic Policy Uncertainty, Yahoo Finance-derived indicators</div>
<div class="sub"><b>Not investment advice.</b> Model output and paper trades for research and discussion only.</div></header>
{ctx.get('stale_banner', '')}
<nav><a href="#today">Today</a><a href="#pm">PM sheet</a>{'<a href="#book">Calls &amp; P&amp;L</a>' if ctx.get('book_html') else ''}<a href="#yields">Yields</a><a href="#spreads">Spreads</a><a href="#doom">Doom-loop monitor</a>
<a href="#transmission">Shock transmission</a><a href="#stress">Stress tests</a><a href="#trading">Paper trading</a><a href="#method">Method</a></nav>
<main>
<section id="today"><h2>Bond market trends today</h2>
<p class="lede">Generated from the latest data on each run. Badges show the doom-loop regime (sovereign and bank stress both elevated and moving together).</p>
<div class="tiles">{''.join(tiles)}</div>
<div class="card" style="margin-top:14px"><ul class="comm">{bullets}</ul></div></section>

{ctx.get('pm_html', '')}
{ctx.get('book_html', '')}

<section id="yields"><h2>Yields</h2>
<div class="grid2"><div class="card">{figs['daily']}</div><div class="card">{figs['monthly']}</div></div>
<div class="card">{figs['curves']}</div></section>

<section id="spreads"><h2>Spreads</h2>
<p class="lede">Euro-area spreads to Bunds capture credit and redenomination risk. FR-IT above zero means the market prices France as the riskier credit,
a reversal of the post-2011 pattern. UK-DE, US-DE and JP-US mix credit, inflation and policy differentials. Grey band: 2010-12 euro crisis.</p>
<div class="card">{figs['spreads']}</div></section>

<section id="doom"><h2>Doom-loop monitor</h2>
<p class="lede">Score = √(max(z<sub>sov</sub>,0)·max(z<sub>bank</sub>,0)) × max(0.5 + ρ, 0). It rises only when sovereign stress and bank stress are both above their 10-year norms
<i>and</i> their monthly changes are positively correlated. Thresholds: 0.25 Watch, 0.6 Alert, 1.0 Doom loop. Euro members use the spread to Bunds; the UK, US and Japan use the 10Y yield level (duration-loss channel).</p>
<div class="card">{figs['heat']}</div><div class="card">{figs['doomc']}</div></section>

<section id="transmission"><h2>Shock transmission to bank balance sheets</h2>
<p class="lede">VAR(1) on monthly changes in [sovereign metric, bank-stress index], Cholesky-identified, estimated on the 2008-13 crisis window (solid, 68% bootstrap band) and on the full sample (dotted).
The off-diagonal responses are the doom loop. The amplifier compares the long-run sovereign response with and without the bank-feedback terms.</p>
<div class="card">{figs['irf']}</div>
<div class="card">{trans_tbl}<p class="note">Sov→bank: cumulative 12-month bank-stress response (z) to a 100 bp sovereign shock. Bank→sov: cumulative 12-month sovereign response (bp) to a 1z bank-stress shock. Both are taken from the orthogonalised IRFs. Shock to CET1 floor: the parallel yield move that takes the system CET1 ratio to {C.CET1_FLOOR}%. For Italy and France, banks' sovereign share of assets now comes from ECB monthly balance-sheet data (domestic government debt held by domestic MFIs). The other balance-sheet parameters remain illustrative assumptions in <code>config.BANK_BOOK</code>.</p></div>
<div class="card">{figs['cet1']}</div></section>

<section id="stress"><h2>Stress tests on economic data</h2>
<p class="lede">Macro scenarios run through a regression of the 12-month change in each sovereign metric on 12-month changes in the policy rate, inflation, unemployment, debt/GDP and real GDP growth
(per-country OLS shrunk toward the pooled panel; Newey-West s.e. in brackets). The result is scaled by the crisis-regime VAR amplifier (capped at 2×), then converted into bank CET1 depletion.
Historical scenarios replay each country's actual move over the episode.</p>
<div class="card">{figs['stress']}</div>
<div class="grid2"><div class="card"><b style="font-size:13px">Sensitivities: bp move in sovereign metric per 1pp change in each driver</b>{coef_tbl}
<p class="note">* Coefficient had the wrong economic sign in the time series, so it is pinned to its prior (fiscal channel: literature prior of 0.5–4 bp per pp of debt/GDP; otherwise the pooled estimate, or 0).
Euro-area spreads are driven heavily by politics that these macro factors do not capture, which shows up as a low R².</p></div>
<div class="card">{stress_tbl}</div></div></section>

<section id="trading"><h2>Paper trading: spread-widening and tightening signals</h2>
<p class="lede">DV01-neutral 10Y spread trades on 10m notional (≈ 8k per bp). Tightener = long the high-yield leg. The strategy fades extreme z-scores and stops out on a blow-out,
but a doom-loop override flips it to a widener when bank stress is high, co-movement is high and momentum is up. Signals execute on the next bar. Costs are 0.5 bp per unit traded, and carry is included.</p>
<div class="card">{bt_tbl}</div>
<div class="card">{figs['bt']}</div>
<div class="grid2"><div class="card">{figs['sweep']}</div><div class="card"><b style="font-size:13px">Latest paper trades</b>{trades_tbl}</div></div></section>

<section id="method"><h2>Method, data and caveats</h2><div class="card note">
<p><b>Data.</b> Monthly 10Y yields for Italy, France, Spain, Portugal, Greece and Germany: ECB long-term convergence yields. There is no free daily BTP/OAT feed, so euro spreads are monthly averages.
Daily yields: the official US Treasury par yield curve, Bank of England nominal zero-coupon yields, Bundesbank, and Japan Ministry of Finance JGB yields.
Policy rates: BoE Bank Rate, the US 3-month T-bill, and the OECD 3-month interbank rate (euro area, Japan). Inflation: ECB/Eurostat HICP (euro area) and OECD CPI (UK, US, Japan).
Unemployment: OECD. Debt/GDP, deficit/GDP and real GDP: OECD Economic Outlook annual figures, each held from mid-year (the current year is a projection). Monthly macro data enter in the month they are published (unemployment and CPI one month after the reference month, ECB bank and TARGET2 data two).
Bank home bias and TARGET2 balances: ECB statistical data warehouse. Systemic stress: ECB CISS.</p>
<p><b>Attribution.</b> Economic Policy Uncertainty indices: Baker, S.R., Bloom, N. and Davis, S.J. (2016), "Measuring Economic Policy Uncertainty", <i>Quarterly Journal of Economics</i> 131(4), data from policyuncertainty.com.
Bank equity baskets, VIX and the ICE BofA MOVE index are sourced via Yahoo Finance and appear here only as derived statistics (stress z-scores and deviations from 5-year means), not as raw prices.
ECB, Eurostat, OECD, BoE, US Treasury, Bundesbank and Japan MoF data are used under their public-reuse terms with attribution.</p>
<p><b>Caveats.</b> Bank balance-sheet parameters other than the Italian and French sovereign share (ECB data) are illustrative.
Overlapping 12-month regressions show association, not causation. The VAR is reduced-form, with the Cholesky ordering placing the sovereign first. Backtests contain few monthly trades.
Indicator t-stats treat instruments as independent, so correlated spreads overstate significance. <b>Not investment advice:</b> model output and paper trades for research and discussion only.</p>
<p><b>Data freshness</b> (last real observation of each source used, before any gap-filling):</p>{ctx.get('fresh_table', '')}
</div></section>
</main></body></html>"""


# ============================================================ static PNG (matplotlib)
def static_png(ctx, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    M, S, mon = ctx["M"], ctx["S"], ctx["mon"]
    plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
                         "axes.edgecolor": C.AXIS, "axes.labelcolor": C.INK2, "xtick.color": C.INK2,
                         "ytick.color": C.INK2, "axes.grid": True, "grid.color": C.GRID, "axes.axisbelow": True})
    fig, ax = plt.subplots(2, 2, figsize=(13, 8), dpi=150)
    W = M.window("2005-01"); x = W.dates.astype("datetime64[D]")
    for c in ["IT", "FR", "UK", "US", "JP", "DE"]:
        y = W[f"{c} 10Y"]
        ax[0, 0].plot(x, y, color=C.COLORS[c], lw=1.8, ls=":" if c == "DE" else "-")
        i = np.flatnonzero(~np.isnan(y))[-1]; ax[0, 0].annotate(c, (x[i], y[i]), xytext=(4, 0),
                                                                textcoords="offset points", fontsize=8, va="center")
    ax[0, 0].set_title("10Y yields (%)", loc="left", fontsize=10)
    m = M.dates >= np.datetime64("2005-01-01")
    for n, col in [("IT-DE", C.COLORS["IT"]), ("FR-DE", C.COLORS["FR"]), ("FR-IT", C.INK2)]:
        y = S[n][m]
        ax[0, 1].plot(x, y, color=col, lw=1.8, label=n)
    ax[0, 1].axhline(0, color=C.AXIS, lw=1); ax[0, 1].legend(frameon=False)
    ax[0, 1].set_title("Euro-area spreads (bp)", loc="left", fontsize=10)
    Z = np.vstack([mon[c]["score"][m] for c in C.COUNTRIES])
    im = ax[1, 0].imshow(Z, aspect="auto", cmap="Blues", vmin=0, vmax=1.5, interpolation="nearest",
                         extent=[0, Z.shape[1], len(C.COUNTRIES), 0])
    yrs = np.flatnonzero((M.dates[m].astype("datetime64[M]").astype(int) % 12 == 0)
                         & (M.dates[m].astype("datetime64[Y]").astype(int) % 3 == 0))
    ax[1, 0].set_xticks(yrs, [str(M.dates[m][i])[:4] for i in yrs])
    ax[1, 0].set_yticks(np.arange(len(C.COUNTRIES)) + 0.5, C.COUNTRIES); ax[1, 0].grid(False)
    fig.colorbar(im, ax=ax[1, 0], fraction=0.03, label="doom-loop score")
    ax[1, 0].set_title("Doom-loop score", loc="left", fontsize=10)
    for r in ctx["bt"]:
        c = r.name[:2]
        ax[1, 1].plot(r.dates.astype("datetime64[D]"), r.equity / 1e6, lw=1.6,
                      color=C.COLORS.get(c, C.INK2), label=f"{r.name} (Sharpe {r.metrics['Sharpe']:.2f})")
    ax[1, 1].legend(frameon=False, fontsize=8); ax[1, 1].set_title("Paper-trading P&L (m)", loc="left", fontsize=10)
    fig.tight_layout(); fig.savefig(path); plt.close(fig)
