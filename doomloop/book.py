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
          "model_side_at_entry", "model_edge_at_entry", "conviction_at_entry",
          "exit_date", "exit_level_bp", "realised_pnl", "status"]


def load() -> list[dict]:
    if not BLOTTER.exists():
        return []
    with open(BLOTTER, newline="") as f:
        return list(csv.DictReader(f))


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


def open_trade(res: dict, instrument: str, side: str, dv01: float, thesis: str = "",
               level: float | None = None, on: str | None = None) -> dict:
    r = res[instrument]; _sign(instrument, side)
    rows = load()
    row = {"id": str(1 + max([int(x["id"]) for x in rows], default=0)), "instrument": instrument, "side": side,
           "dv01": f"{dv01:.0f}", "entry_date": on or str(date.today()),
           "entry_level_bp": f"{level if level is not None else r['level_bp']:.2f}", "thesis": thesis,
           "model_side_at_entry": r["model_side"], "model_edge_at_entry": f"{r['edge']:+.3f}",
           "conviction_at_entry": r["conviction"]["tier"], "exit_date": "", "exit_level_bp": "",
           "realised_pnl": "", "status": "open"}
    rows.append(row); save(rows)
    return row


def close_trade(res: dict, trade_id: str, level: float | None = None, on: str | None = None) -> dict:
    rows = load()
    row = next((x for x in rows if x["id"] == str(trade_id) and x["status"] == "open"), None)
    if row is None:
        raise SystemExit(f"no open trade with id {trade_id}")
    r = res[row["instrument"]]
    lvl = level if level is not None else r["level_bp"]
    on = on or str(date.today())
    pnl = _sign(row["instrument"], row["side"]) * (float(row["entry_level_bp"]) - lvl) * float(row["dv01"]) \
        + _carry(r, row, on)
    row.update(exit_date=on, exit_level_bp=f"{lvl:.2f}", realised_pnl=f"{pnl:.0f}", status="closed")
    save(rows)
    return row


def mark(res: dict) -> dict:
    """Mark open trades to market and summarise the book, incl. agreement with the model."""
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
    return {"open": open_, "closed": closed, "open_mtm": float(sum(x["mtm"] for x in open_)),
            "open_risk": float(np.sqrt(sum(x["risk_1sigma"] ** 2 for x in open_))),
            "closed_all": stats(closed), "closed_agreed": stats([x for x in closed if x["agreed"]]),
            "closed_overrode": stats([x for x in closed if not x["agreed"]])}


def text(b: dict) -> str:
    L = ["MY BOOK"]
    if not b["open"] and not b["closed"]:
        return "MY BOOK: no trades yet. Record one with: python trade.py open IT-DE tightener --dv01 5000 --thesis \"...\""
    for x in b["open"]:
        L.append(f"  #{x['id']:>3s} {x['instrument']:11s} {x['side']:10s} DV01 {float(x['dv01']):>7,.0f}  "
                 f"entry {float(x['entry_level_bp']):7.1f} ({x['entry_date']})  now {x['level_now']:7.1f} ({x['asof']})  "
                 f"MTM {x['mtm'] / 1e3:+7.1f}k  model now: {x['model_side_now']} [{x['conviction_now']}]"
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
                    f"{x['model_side_at_entry']} <span class='se'>[{x['conviction_at_entry']}]</span>",
                    f"{x['model_side_now']} <span class='se'>[{x['conviction_now']}]</span>"
                    + ("" if x["agrees_now"] else " <b>⚠ disagrees</b>"),
                    html.escape(x["thesis"])]) for x in b["open"])
    c = "".join(tr([f"#{x['id']}", html.escape(x["instrument"]), x["side"], f"{x['entry_date']} → {x['exit_date']}",
                    f"{float(x['entry_level_bp']):.1f} → {float(x['exit_level_bp']):.1f}", f"<b>{x['pnl'] / 1e3:+.1f}k</b>",
                    "agreed" if x["agreed"] else "overrode", html.escape(x["thesis"])]) for x in b["closed"])
    summ = " · ".join(f"{lbl}: n={b[k]['n']}, hit {b[k]['hit']:.0f}%, {b[k]['total'] / 1e3:+.1f}k"
                      for lbl, k in (("All closed", "closed_all"), ("Agreed with model", "closed_agreed"),
                                     ("Overrode model", "closed_overrode")) if b[k]["n"])
    return f"""<section id="book"><h2>My book</h2>
<p class="lede">Trades recorded with <code>python trade.py</code>, marked to the latest level with carry accrued. Each trade stores the model's call at entry,
so you can see whether your overrides add value. Open MTM {b['open_mtm'] / 1e3:+.1f}k · 1σ 3-month risk ≈ {b['open_risk'] / 1e3:.0f}k.</p>
<div class="card"><table class="num"><thead><tr><th>ID</th><th>Instrument</th><th>Side</th><th>DV01</th><th>Entry</th><th>Now</th>
<th>MTM</th><th>Model at entry</th><th>Model now</th><th>Thesis</th></tr></thead><tbody>{o or '<tr><td colspan=10>No open trades</td></tr>'}</tbody></table></div>
{f'<div class="card"><table class="num"><thead><tr><th>ID</th><th>Instrument</th><th>Side</th><th>Dates</th><th>Levels</th><th>P&L</th><th>vs model</th><th>Thesis</th></tr></thead><tbody>{c}</tbody></table><p class="note">{summ}</p></div>' if b['closed'] else ''}
</section>"""
