"""Trade blotter: your executed (or paper-executed) calls, marked to market each run.

ledger/trades.csv holds one row per trade. Each trade stores the model's read at entry
(side, edge, conviction tier), so your calls can be scored against the model over time:
did you do better when you agreed with it or when you overrode it?

P&L convention: DV01 is the risk per bp. The falls-side (tightener / receiver /
flattener) earns (entry - current) * DV01 plus carry; the rises-side the opposite.
"""
from __future__ import annotations

import csv
import html
from datetime import date
from pathlib import Path

import numpy as np

from .indicators import INSTRUMENTS

ROOT = Path(__file__).resolve().parent.parent
BLOTTER = ROOT / "ledger" / "trades.csv"
FIELDS = ["id", "instrument", "side", "dv01", "entry_date", "entry_level_bp", "thesis",
          "target_bp", "stop_bp", "expires",
          "model_side_at_entry", "model_edge_at_entry", "conviction_at_entry",
          "exit_date", "exit_level_bp", "realised_pnl", "exit_reason", "status"]


def load() -> list[dict]:
    if not BLOTTER.exists():
        return []
    with open(BLOTTER, newline="") as f:
        return [{k: r.get(k, "") or "" for k in FIELDS} for r in csv.DictReader(f)]


def save(rows: list[dict]):
    BLOTTER.parent.mkdir(parents=True, exist_ok=True)
    with open(BLOTTER, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS); w.writeheader(); w.writerows(rows)


def _sign(inst_name: str, side: str) -> int:
    inst = INSTRUMENTS[inst_name]
    if side == inst.falls_side: return 1
    if side == inst.rises_side: return -1
    raise SystemExit(f"{inst_name}: side must be '{inst.falls_side}' or '{inst.rises_side}', not '{side}'")


def _carry(r: dict, row: dict, until: str) -> float:
    """Carry accrued since entry (falls-side earns it), at today's carry rate."""
    days = (np.datetime64(until[:10]) - np.datetime64(row["entry_date"][:10])).astype(int)
    notional = float(row["dv01"]) / (r["duration"] * 1e-4)
    return _sign(row["instrument"], row["side"]) * r["carry_bp_yr"] / 1e4 * notional * max(days, 0) / 365


def _resolve_levels(r: dict, sgn: int, entry: float, target, stop):
    """'auto' = 1 sigma (3m, risk-calibrated) in your favour / against you. Checks direction."""
    sig = r["sigma_bp"]
    t = entry - sgn * sig if target == "auto" else (float(target) if target not in (None, "") else None)
    s_ = entry + sgn * sig if stop == "auto" else (float(stop) if stop not in (None, "") else None)
    good = "below" if sgn > 0 else "above"
    if t is not None and sgn * (entry - t) <= 0:
        raise SystemExit(f"target {t:.1f} must be {good} the entry level {entry:.1f} for this side")
    if s_ is not None and sgn * (entry - s_) >= 0:
        raise SystemExit(f"stop {s_:.1f} must be {'above' if sgn > 0 else 'below'} the entry level {entry:.1f} for this side")
    return t, s_


def open_trade(res: dict, instrument: str, side: str, dv01: float, thesis: str = "",
               level: float | None = None, on: str | None = None,
               target=None, stop=None, expires: str | None = None) -> dict:
    r = res[instrument]; sgn = _sign(instrument, side)
    entry = level if level is not None else r["level_bp"]
    tgt, stp = _resolve_levels(r, sgn, entry, target, stop)
    rows = load()
    row = {"id": str(1 + max([int(x["id"]) for x in rows], default=0)), "instrument": instrument, "side": side,
           "dv01": f"{dv01:.0f}", "entry_date": on or str(date.today()),
           "entry_level_bp": f"{entry:.2f}", "thesis": thesis,
           "target_bp": "" if tgt is None else f"{tgt:.2f}", "stop_bp": "" if stp is None else f"{stp:.2f}",
           "expires": expires or "",
           "model_side_at_entry": r["model_side"], "model_edge_at_entry": f"{r['edge']:+.3f}",
           "conviction_at_entry": r["conviction"]["tier"], "exit_date": "", "exit_level_bp": "",
           "realised_pnl": "", "exit_reason": "", "status": "open"}
    rows.append(row); save(rows)
    return row


def close_trade(res: dict, trade_id: str, level: float | None = None, on: str | None = None,
                reason: str = "manual", rows: list | None = None) -> dict:
    own = rows is None
    rows = load() if own else rows
    row = next((x for x in rows if x["id"] == str(trade_id) and x["status"] == "open"), None)
    if row is None:
        raise SystemExit(f"no open trade with id {trade_id}")
    r = res[row["instrument"]]
    lvl = level if level is not None else r["level_bp"]
    on = on or str(date.today())
    pnl = _sign(row["instrument"], row["side"]) * (float(row["entry_level_bp"]) - lvl) * float(row["dv01"]) \
        + _carry(r, row, on)
    row.update(exit_date=on, exit_level_bp=f"{lvl:.2f}", realised_pnl=f"{pnl:.0f}", exit_reason=reason,
               status="closed")
    if own:
        save(rows)
    return row


def check_exits(res: dict, paths: dict) -> list[dict]:
    """Auto-close open trades whose target, stop or expiry was hit since entry.

    paths: instrument -> (dates datetime64[D], levels bp), daily where available.
    Walks the path from the day after entry; the first trigger wins. Fills: target at the
    target level (a resting limit order), stop at the observed level on that day (gaps
    hurt), expiry at that day's level."""
    rows, closed = load(), []
    for row in rows:
        if row["status"] != "open" or row["instrument"] not in paths:
            continue
        d, x = paths[row["instrument"]]
        sgn = _sign(row["instrument"], row["side"])
        tgt = float(row["target_bp"]) if row["target_bp"] else None
        stp = float(row["stop_bp"]) if row["stop_bp"] else None
        exp = np.datetime64(row["expires"][:10]) if row["expires"] else None
        m = (d > np.datetime64(row["entry_date"][:10])) & ~np.isnan(x)
        for di, xi in zip(d[m], x[m]):
            hit = None
            if tgt is not None and sgn * (tgt - xi) >= 0:      # level moved through the target
                hit = ("target", tgt)
            elif stp is not None and sgn * (xi - stp) >= 0:     # level moved through the stop
                hit = ("stop", xi)
            elif exp is not None and di >= exp:
                hit = ("expiry", xi)
            if hit:
                closed.append(close_trade(res, row["id"], hit[1], str(di)[:10], hit[0], rows)); break
    if closed:
        save(rows)
    return closed


def mark(res: dict, paths: dict | None = None) -> dict:
    """Auto-exit (target/stop/expiry), mark open trades to market, summarise the book."""
    auto = check_exits(res, paths) if paths else []
    rows, today = load(), str(date.today())
    open_, closed = [], []
    for row in rows:
        r = res.get(row["instrument"])
        if row["status"] == "open" and r:
            sgn = _sign(row["instrument"], row["side"])
            px = sgn * (float(row["entry_level_bp"]) - r["level_bp"]) * float(row["dv01"])
            cy = _carry(r, row, today)
            open_.append({**row, "level_now": r["level_bp"], "asof": r["asof"], "mtm": px + cy, "carry": cy,
                          "model_side_now": r["model_side"], "conviction_now": r["conviction"]["tier"],
                          "agrees_now": r["model_side"] == row["side"],
                          "risk_1sigma": r["sigma_bp"] * float(row["dv01"])})
        elif row["status"] == "closed":
            closed.append({**row, "pnl": float(row["realised_pnl"] or 0),
                           "agreed": row["model_side_at_entry"] == row["side"]})
    def stats(xs):
        p = np.array([x["pnl"] for x in xs])
        return {"n": len(p), "hit": float((p > 0).mean() * 100) if len(p) else None,
                "total": float(p.sum()) if len(p) else 0.0}
    return {"auto_closed": auto, "open": open_, "closed": closed, "open_mtm": float(sum(x["mtm"] for x in open_)),
            "open_risk": float(np.sqrt(sum(x["risk_1sigma"] ** 2 for x in open_))),
            "closed_all": stats(closed), "closed_agreed": stats([x for x in closed if x["agreed"]]),
            "closed_overrode": stats([x for x in closed if not x["agreed"]])}


def text(b: dict) -> str:
    L = ["MY BOOK"]
    for x in b.get("auto_closed", []):
        L.append(f"  >> AUTO-CLOSED #{x['id']} {x['instrument']} {x['side']}: {x['exit_reason']} hit on {x['exit_date']} "
                 f"at {float(x['exit_level_bp']):.1f} bp, P&L {float(x['realised_pnl']) / 1e3:+.1f}k")
    if not b["open"] and not b["closed"]:
        return "MY BOOK: no trades yet. Record one with: python trade.py open IT-DE tightener --dv01 5000 --thesis \"...\""
    for x in b["open"]:
        L.append(f"  #{x['id']:>3s} {x['instrument']:11s} {x['side']:10s} DV01 {float(x['dv01']):>7,.0f}  "
                 f"entry {float(x['entry_level_bp']):7.1f} ({x['entry_date']})  now {x['level_now']:7.1f} ({x['asof']})  "
                 f"MTM {x['mtm'] / 1e3:+7.1f}k  target {x['target_bp'] or '–'} / stop {x['stop_bp'] or '–'}"
                 f"{(' / expires ' + x['expires']) if x['expires'] else ''}  model now: {x['model_side_now']} [{x['conviction_now']}]"
                 f"{'' if x['agrees_now'] else '  <- model disagrees'}")
    L.append(f"  open MTM {b['open_mtm'] / 1e3:+.1f}k · 1σ 3m risk ≈ {b['open_risk'] / 1e3:.0f}k (uncorrelated approx.)")
    for lbl, k in (("all closed", "closed_all"), ("agreed with model", "closed_agreed"), ("overrode model", "closed_overrode")):
        s = b[k]
        if s["n"]:
            L.append(f"  {lbl:18s} n={s['n']:3d} hit {s['hit']:.0f}% total {s['total'] / 1e3:+.1f}k")
    return "\n".join(L)


def html_section(b: dict) -> str:
    if not b["open"] and not b["closed"]:
        return ""
    def tr(cells): return "<tr>" + "".join(f"<td>{c}</td>" for c in cells) + "</tr>"
    o = "".join(tr([f"#{x['id']}", f"<b>{html.escape(x['instrument'])}</b>", x["side"], f"{float(x['dv01']):,.0f}",
                    f"{float(x['entry_level_bp']):.1f} <span class='se'>{x['entry_date']}</span>",
                    f"{x['level_now']:.1f} <span class='se'>{x['asof']}</span>", f"<b>{x['mtm'] / 1e3:+.1f}k</b>",
                    f"{x['target_bp'] or '–'} / {x['stop_bp'] or '–'}" + (f" <span class='se'>exp {x['expires']}</span>" if x['expires'] else ""),
                    f"{x['model_side_at_entry']} <span class='se'>[{x['conviction_at_entry']}]</span>",
                    f"{x['model_side_now']} <span class='se'>[{x['conviction_now']}]</span>"
                    + ("" if x["agrees_now"] else " <b>⚠ disagrees</b>"),
                    html.escape(x["thesis"])]) for x in b["open"])
    c = "".join(tr([f"#{x['id']}", html.escape(x["instrument"]), x["side"], f"{x['entry_date']} → {x['exit_date']}",
                    f"{float(x['entry_level_bp']):.1f} → {float(x['exit_level_bp']):.1f} <span class='se'>{x['exit_reason']}</span>",
                    f"<b>{x['pnl'] / 1e3:+.1f}k</b>",
                    "agreed" if x["agreed"] else "overrode", html.escape(x["thesis"])]) for x in b["closed"])
    summ = " · ".join(f"{lbl}: n={b[k]['n']}, hit {b[k]['hit']:.0f}%, {b[k]['total'] / 1e3:+.1f}k"
                      for lbl, k in (("All closed", "closed_all"), ("Agreed with model", "closed_agreed"),
                                     ("Overrode model", "closed_overrode")) if b[k]["n"])
    return f"""<section id="book"><h2>My book</h2>
<p class="lede">Trades recorded with <code>python trade.py</code>, marked to the latest level with carry accrued. Each trade stores the model's call at entry,
so you can see whether your overrides add value. Open MTM {b['open_mtm'] / 1e3:+.1f}k · 1σ 3-month risk ≈ {b['open_risk'] / 1e3:.0f}k.</p>
<div class="card"><table class="num"><thead><tr><th>ID</th><th>Instrument</th><th>Side</th><th>DV01</th><th>Entry</th><th>Now</th>
<th>MTM</th><th>Target / stop</th><th>Model at entry</th><th>Model now</th><th>Thesis</th></tr></thead><tbody>{o or '<tr><td colspan=11>No open trades</td></tr>'}</tbody></table></div>
{f'<div class="card"><table class="num"><thead><tr><th>ID</th><th>Instrument</th><th>Side</th><th>Dates</th><th>Levels</th><th>P&L</th><th>vs model</th><th>Thesis</th></tr></thead><tbody>{c}</tbody></table><p class="note">{summ}</p></div>' if b['closed'] else ''}
</section>"""


def marketpad_html(res: dict) -> str:
    """Call log as an HTML table in Marketpad's format: Opened / Call / Thesis / Wrong if… / Status."""
    def call_cell(x):
        bits = [f"Entry {float(x['entry_level_bp']):+.0f}bp"]
        if x["target_bp"]: bits.append(f"Target {float(x['target_bp']):+.0f}bp")
        if x["stop_bp"]: bits.append(f"Stop {float(x['stop_bp']):+.0f}bp")
        if x["expires"]: bits.append(f"until {x['expires']}")
        return f"<b>{html.escape(x['instrument'])} {html.escape(x['side'])}</b><br><small>{' · '.join(bits)}</small>"

    def wrong_if(x):
        inst = INSTRUMENTS[x["instrument"]]
        if x["stop_bp"]:
            direction = "above" if _sign(x["instrument"], x["side"]) > 0 else "below"
            return f"{html.escape(x['instrument'])} goes {direction} {float(x['stop_bp']):+.0f}bp"
        return "–"

    def status(x):
        if x["status"] == "open":
            r = res.get(x["instrument"])
            now = f" · now {r['level_bp']:+.0f}bp ({r['asof']})" if r else ""
            return f"Open{now}"
        moved = _sign(x["instrument"], x["side"]) * (float(x["entry_level_bp"]) - float(x["exit_level_bp"]))
        why = {"target": "target hit", "stop": "stopped out", "expiry": "expired", "manual": "closed"}.get(x["exit_reason"], "closed")
        return f"Closed {x['exit_date']}: {why}, {moved:+.0f}bp {'✓' if moved > 0 else '✗'}"

    rows = sorted(load(), key=lambda x: x["entry_date"], reverse=True)
    body = "".join(f"<tr><td>{x['entry_date']}</td><td>{call_cell(x)}</td><td>{html.escape(x['thesis'])}</td>"
                   f"<td>{wrong_if(x)}</td><td>{status(x)}</td></tr>" for x in rows)
    return ("<table>\n<thead><tr><th>Opened</th><th>Call</th><th>Thesis</th><th>Wrong if…</th><th>Status</th></tr></thead>\n"
            f"<tbody>{body}</tbody>\n</table>")
