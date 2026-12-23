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
import subprocess
from datetime import date
from pathlib import Path

import numpy as np

from .indicators import INSTRUMENTS

ROOT = Path(__file__).resolve().parent.parent
BLOTTER = ROOT / "ledger" / "trades.csv"
MARKS = ROOT / "ledger" / "marks.csv"     # quotes: id,date,level_bp,source,auto
MARK_FIELDS = ["id", "date", "level_bp", "source", "auto"]
CORRECTIONS = ROOT / "ledger" / "corrections.csv"   # id,field,old,new,date,type,reason
FIELDS = ["id", "instrument", "side", "dv01", "entry_date", "entry_level_bp", "thesis",
          "target_bp", "stop_bp", "expires", "basis_bp",
          "model_reason", "my_view", "wrong_if", "entry_rule",
          "model_side_at_entry", "model_edge_at_entry", "conviction_at_entry",
          "exit_date", "exit_level_bp", "realised_pnl", "exit_reason", "status",
          "exit_carry_bp_yr", "links", "notes"]
# Calls recorded for the record only: not model instruments (no marking, no auto-exits), so they
# can't change the model's pooled estimates. name -> (falls_side, rises_side)
RECORD_ONLY = {"US 2s30s": ("flattener", "steepener")}
STALE_MARK_DAYS = 20      # a model mark older than this is labelled as not a current quote


def load() -> list[dict]:
    if not BLOTTER.exists():
        return []
    with open(BLOTTER, newline="") as f:
        return [{k: r.get(k, "") or "" for k in FIELDS} for r in csv.DictReader(f)]


def save(rows: list[dict]):
    BLOTTER.parent.mkdir(parents=True, exist_ok=True)
    with open(BLOTTER, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS); w.writeheader(); w.writerows(rows)


def load_marks() -> dict:
    """Quotes on the entry's basis, by trade id, oldest first: (date, level, auto, source).
    auto=True marks come from the scheduled source fetch; they move the mark but never close a call."""
    out = {}
    if MARKS.exists():
        with open(MARKS, newline="") as f:
            for r in csv.DictReader(f):
                out.setdefault(r["id"], []).append((np.datetime64(r["date"][:10]), float(r["level_bp"]),
                                                    (r.get("auto") or "").strip().lower() in ("1", "true", "yes"),
                                                    r.get("source") or ""))
    return {k: sorted(v, key=lambda m: m[0]) for k, v in out.items()}


def load_corrections() -> dict:
    """Dated corrections and updates to the call record, by trade id (oldest first)."""
    out = {}
    if CORRECTIONS.exists():
        with open(CORRECTIONS, newline="") as f:
            for r in csv.DictReader(f):
                out.setdefault(r["id"], []).append(r)
    return {k: sorted(v, key=lambda r: r["date"]) for k, v in out.items()}


def _links(row: dict) -> list[str]:
    """`links` field: ';'-separated URLs (http/https only)."""
    return [u.strip() for u in (row.get("links") or "").split(";") if u.strip().startswith(("http://", "https://"))]


def uncommitted_changes(rows: list | None = None) -> list[str]:
    """Calls whose entry or exit differs from the committed ledger (git HEAD): fills and automatic
    closes made by a build that nobody has recorded yet. Empty if git or the file is unavailable."""
    if BLOTTER != ROOT / "ledger" / "trades.csv":   # a test or scratch ledger: nothing to compare with
        return []
    try:
        head = subprocess.run(["git", "show", "HEAD:ledger/trades.csv"], cwd=ROOT, capture_output=True,
                              text=True, timeout=10)
        if head.returncode != 0:
            return []
        committed = {r["id"]: r for r in csv.DictReader(head.stdout.splitlines())}
    except Exception:
        return []
    msgs = []
    for r in rows if rows is not None else load():
        c = committed.get(r["id"])
        if c is None:
            msgs.append(f"call #{r['id']} {r['instrument']} is not in the committed call record")
            continue
        if (c.get("entry_level_bp") or "") != (r.get("entry_level_bp") or ""):
            msgs.append(f"call #{r['id']} {r['instrument']}: entry filled at {r['entry_level_bp']} by this build "
                        f"but not yet recorded (commit ledger/trades.csv)")
        if (c.get("status") or "") != (r.get("status") or ""):
            msgs.append(f"call #{r['id']} {r['instrument']}: {r['exit_reason'] or 'closed'} on {r['exit_date']} at "
                        f"{r['exit_level_bp']} by rule, not yet confirmed in the call record (commit ledger/trades.csv)")
    return msgs


def add_mark(trade_id: str, level: float, on: str | None = None, source: str = "", auto: bool = False):
    """Append a mark. Existing rows are never changed; an old 3-column file gets the new
    (empty) source/auto columns added to its header and rows, values untouched."""
    MARKS.parent.mkdir(parents=True, exist_ok=True)
    rows = []
    if MARKS.exists():
        with open(MARKS, newline="") as f:
            rows = [{k: r.get(k, "") or "" for k in MARK_FIELDS} for r in csv.DictReader(f)]
    on = on or str(date.today())
    if any(r["id"] == str(trade_id) and r["date"][:10] == on[:10] for r in rows):
        raise SystemExit(f"call #{trade_id} already has a mark on {on[:10]}: replacing it needs a dated correction")
    rows.append({"id": str(trade_id), "date": on[:10], "level_bp": f"{level:.2f}", "source": source,
                 "auto": "1" if auto else ""})
    with open(MARKS, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=MARK_FIELDS); w.writeheader(); w.writerows(rows)


def model_point_at(paths: dict, inst: str, on: str):
    """(date, level) of the model on or before a date: daily where available. Monthly series are
    monthly AVERAGES, so each is treated as the mid-month level and interpolated between months
    (no extrapolation past the latest month) - comparing a late-month date with the plain
    monthly average misstates the level whenever the spread is trending."""
    if not paths or inst not in paths: return None, None
    d, x = paths[inst]; ok = ~np.isnan(x); d, x = d[ok], x[ok]
    t = np.datetime64(on[:10])
    if len(d) > 1 and (d[-1] - d[-2]) > np.timedelta64(20, "D"):      # monthly averages
        mids = d + np.timedelta64(14, "D")
        m = mids <= t
        if not m.any(): return None, None
        i = int(np.flatnonzero(m)[-1])
        if i + 1 < len(mids):
            w = (t - mids[i]) / (mids[i + 1] - mids[i])
            return t, float(x[i] + w * (x[i + 1] - x[i]))
        return d[i], float(x[i])
    m = d <= t
    return (d[m][-1], float(x[m][-1])) if m.any() else (None, None)


def model_level_at(paths: dict, inst: str, on: str) -> float | None:
    return model_point_at(paths, inst, on)[1]


def _is_monthly(d: np.ndarray) -> bool:
    return len(d) > 1 and (d[-1] - d[-2]) > np.timedelta64(20, "D")


def _month_end(d: np.ndarray) -> np.ndarray:
    m = d.astype("datetime64[M]")
    return ((m + 1).astype("datetime64[D]") - np.timedelta64(1, "D"))


def quoted_path(row: dict, paths: dict, marks: dict):
    """Price path on YOUR quote basis: model path + basis, merged with your manual marks.
    Monthly averages are dated at the END of their month (when the averaging window closed), so a
    trigger is never dated before the data behind it existed."""
    basis = float(row.get("basis_bp") or 0)
    pts = []
    if paths and row["instrument"] in paths:
        d, x = paths[row["instrument"]]; ok = ~np.isnan(x)
        d, x = d[ok], x[ok]
        if _is_monthly(d):
            d = _month_end(d)
        pts += list(zip(d, x + basis))
    pts += [(m[0], m[1]) for m in marks.get(row["id"], []) if not m[2]]   # automatic marks never trigger an exit
    pts.sort(key=lambda p: p[0])
    return pts


def is_pending(row: dict) -> bool:
    return not row.get("entry_level_bp")


def resolve_entries(rows: list, paths: dict | None) -> bool:
    """Fill 'entry = that day's close' trades once a real close exists for the entry date
    (every leg observed that day). Returns True if any row changed."""
    changed = False
    for r in rows:
        if r["status"] != "open" or not is_pending(r) or r.get("entry_rule") != "close":
            continue
        if not paths or r["instrument"] not in paths:
            continue
        d, x = paths[r["instrument"]]
        m = (d == np.datetime64(r["entry_date"][:10])) & ~np.isnan(x)
        if m.any():
            r["entry_level_bp"] = f"{float(x[m][0]):.2f}"; r["basis_bp"] = "0.00"; changed = True
    return changed


def _sides(inst_name: str) -> tuple[str, str]:
    if inst_name in INSTRUMENTS:
        i = INSTRUMENTS[inst_name]; return i.falls_side, i.rises_side
    if inst_name in RECORD_ONLY:
        return RECORD_ONLY[inst_name]
    raise SystemExit(f"unknown instrument {inst_name!r}: not a model instrument or in book.RECORD_ONLY")


def _sign(inst_name: str, side: str) -> int:
    falls, rises = _sides(inst_name)
    if side == falls: return 1
    if side == rises: return -1
    raise SystemExit(f"{inst_name}: side must be '{falls}' or '{rises}', not '{side}'")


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


MODEL_BLINDSPOTS = "The model has no data on issuance, debt maturity, ratings or politics."


def model_reason(r: dict) -> str:
    """The model's own case at entry, generated from its snapshot (not written by hand)."""
    cv = r["conviction"]
    sgn = 1 if r["model_side"] == r["falls_side"] else -1          # describe from the favoured side
    carry, ev = sgn * r["carry_eq_bp"], sgn * -r["ev_bp"]
    driver = ("mostly carry" if abs(carry) > 2 * abs(ev) else "mostly direction" if abs(ev) > 2 * abs(carry)
              else "carry and direction")
    return (f"{cv['tier']} conviction ({cv['pctl']:.0f}th pctl) for a {r['model_side']}: edge {abs(r['edge']):.2f}σ over 3m, "
            f"{driver} (carry {carry:+.1f}bp, directional {ev:+.1f}bp). {MODEL_BLINDSPOTS}")


def open_trade(res: dict, instrument: str, side: str, dv01: float, thesis: str = "",
               level: float | None = None, on: str | None = None,
               target=None, stop=None, expires: str | None = None, paths: dict | None = None,
               my_view: str = "", wrong_if: str = "", at_close: bool = False) -> dict:
    r = res[instrument]; sgn = _sign(instrument, side)
    if at_close and level is not None:
        raise SystemExit("use either --level (your fill) or --at-close (that day's close), not both")
    ref = model_level_at(paths, instrument, on or str(date.today()))
    entry = level if level is not None else (ref if ref is not None else r["level_bp"])
    basis = (entry - ref) if ref is not None else 0.0   # your quote vs the model's series at entry
    tgt, stp = _resolve_levels(r, sgn, entry, target, stop)   # checked against the latest close
    rows = load()
    row = {"id": str(1 + max([int(x["id"]) for x in rows], default=0)), "instrument": instrument, "side": side,
           "dv01": f"{dv01:.0f}", "entry_date": on or str(date.today()),
           "entry_level_bp": "" if at_close else f"{entry:.2f}", "thesis": thesis,
           "target_bp": "" if tgt is None else f"{tgt:.2f}", "stop_bp": "" if stp is None else f"{stp:.2f}",
           "expires": expires or "", "basis_bp": f"{basis:.2f}",
           "model_reason": model_reason(r), "my_view": my_view, "wrong_if": wrong_if,
           "entry_rule": "close" if at_close else "",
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
    if is_pending(row):
        raise SystemExit(f"trade #{trade_id}'s entry ({row['entry_date']} close) isn't published yet; close it once it is")
    r = res[row["instrument"]]
    lvl = level if level is not None else r["level_bp"] + float(row.get("basis_bp") or 0)
    on = on or str(date.today())
    pnl = _sign(row["instrument"], row["side"]) * (float(row["entry_level_bp"]) - lvl) * float(row["dv01"]) \
        + _carry(r, row, on)
    row.update(exit_date=on, exit_level_bp=f"{lvl:.2f}", realised_pnl=f"{pnl:.0f}", exit_reason=reason,
               status="closed", exit_carry_bp_yr=f"{r['carry_bp_yr']:.2f}")   # carry rate used, frozen with the row
    if own:
        save(rows)
    return row


def check_exits(res: dict, paths: dict) -> list[dict]:
    """Auto-close open trades whose target, stop or expiry was hit since entry, checked on
    YOUR quote basis (model path + basis, plus your manual marks). The first trigger wins.
    Fills: target at the target level (resting order), stop at the observed level (gaps
    hurt), expiry at that day's level."""
    rows, closed, marks = load(), [], load_marks()
    if resolve_entries(rows, paths):
        save(rows)
    for row in rows:
        if row["status"] != "open" or row["instrument"] not in INSTRUMENTS or is_pending(row):
            continue
        sgn = _sign(row["instrument"], row["side"])
        tgt = float(row["target_bp"]) if row["target_bp"] else None
        stp = float(row["stop_bp"]) if row["stop_bp"] else None
        exp = np.datetime64(row["expires"][:10]) if row["expires"] else None
        pts = quoted_path(row, paths, marks)
        done = False
        for di, xi in pts:
            if di <= np.datetime64(row["entry_date"][:10]):
                continue
            if exp is not None and di > exp:
                break                                    # anything after expiry is irrelevant
            hit = None
            if tgt is not None and sgn * (tgt - xi) >= 0:
                hit = ("target", tgt)
            elif stp is not None and sgn * (xi - stp) >= 0:
                hit = ("stop", xi)
            if hit:
                closed.append(close_trade(res, row["id"], hit[1], str(di)[:10], hit[0], rows)); done = True; break
        if not done and exp is not None and np.datetime64(str(date.today())) >= exp:
            lvl = _level_at_expiry(row, paths, marks, exp)
            if lvl is not None:   # expiry: close ON the expiry date at the level known for that date
                closed.append(close_trade(res, row["id"], lvl, str(exp)[:10], "expiry", rows))
    if closed:
        save(rows)
    return closed


def _level_at_expiry(row: dict, paths: dict, marks: dict, exp) -> float | None:
    """Quote-basis level for the expiry date: the model point for that date (daily close on/before it,
    or interpolated monthly averages, never extrapolated), unless a manual mark on/before expiry is newer."""
    pd_, px = model_point_at(paths, row["instrument"], str(exp)[:10])
    basis = float(row.get("basis_bp") or 0)
    mk = [m for m in marks.get(row["id"], []) if m[0] <= exp]
    if mk and (pd_ is None or mk[-1][0] >= np.datetime64(str(pd_)[:10])):
        return mk[-1][1]
    return px + basis if px is not None else None


def mark(res: dict, paths: dict | None = None) -> dict:
    paths = paths or {}
    """Auto-exit (target/stop/expiry), mark open trades to market, summarise the book."""
    auto = check_exits(res, paths) if paths else []
    rows, today, marks = load(), str(date.today()), load_marks()
    open_, closed, alerts = [], [], []
    for row in rows:
        r = res.get(row["instrument"])
        if row["status"] == "open" and r and is_pending(row):
            pd_, px_ = model_point_at(paths, row["instrument"], today) if row["instrument"] in paths else (None, None)
            open_.append({**row, "pending": True, "level_now": px_ if px_ is not None else r["level_bp"],
                          "asof": str(pd_)[:10] if pd_ is not None else r["asof"],
                          "mark_source": f"awaiting the {row['entry_date']} close", "pnl_bp": 0.0, "move_bp": 0.0,
                          "carry_bp": 0.0, "mtm": 0.0, "carry": 0.0, "model_side_now": r["model_side"],
                          "conviction_now": r["conviction"]["tier"], "agrees_now": r["model_side"] == row["side"],
                          "risk_1sigma": r["sigma_bp"] * float(row["dv01"])})
        elif row["status"] == "open" and r:
            sgn = _sign(row["instrument"], row["side"])
            basis = float(row.get("basis_bp") or 0)
            pd_, px_ = model_point_at(paths, row["instrument"], today) if row["instrument"] in paths else (None, None)
            now, asof, src = ((px_ + basis, str(pd_)[:10] if (paths[row["instrument"]][0][1] - paths[row["instrument"]][0][0])
                               < np.timedelta64(20, "D") else str(pd_)[:7], "model") if px_ is not None
                              else (r["level_bp"] + basis, r["asof"], "model"))
            mk = [m for m in marks.get(row["id"], []) if str(m[0])[:10] >= asof[:10]]
            if mk:   # a quote at least as recent as the model's data
                now, asof, src = mk[-1][1], str(mk[-1][0])[:10], ("auto mark" if mk[-1][2] else "your mark")
                if mk[-1][2]:
                    tg = float(row["target_bp"]) if row["target_bp"] else None
                    st = float(row["stop_bp"]) if row["stop_bp"] else None
                    if st is not None and sgn * (now - st) >= 0:
                        alerts.append(f"call #{row['id']} {row['instrument']}: automatic mark {now:.1f} on {asof} is at or "
                                      f"through the stop {st:g}. Not closed automatically: decide whether to close.")
                    elif tg is not None and sgn * (tg - now) >= 0:
                        alerts.append(f"call #{row['id']} {row['instrument']}: automatic mark {now:.1f} on {asof} reached "
                                      f"the target {tg:g}. Not closed automatically: decide whether to close.")
            pending = asof[:7] < row["entry_date"][:7]   # no data since entry yet
            if pending:
                now = float(row["entry_level_bp"])
            stale = False
            if src == "model" and not pending:
                data_end = (np.datetime64(asof[:7], "M") + 1).astype("datetime64[D]") - np.timedelta64(1, "D") \
                    if len(asof) == 7 else np.datetime64(asof[:10])
                age = int((np.datetime64(today) - data_end).astype(int))
                if age > STALE_MARK_DAYS:
                    stale = True
                    last_mk = marks.get(row["id"], [])
                    src = (f"{asof} average, not a current quote"
                           + (f" (last manual mark {last_mk[-1][1]:.1f} on {str(last_mk[-1][0])[:10]})" if last_mk else
                              " (no manual mark recorded)"))
            move_bp = sgn * (float(row["entry_level_bp"]) - now)
            cy = _carry(r, row, today)
            cy_bp = cy / float(row["dv01"])
            open_.append({**row, "level_now": now, "asof": asof, "mark_source": "awaiting data" if pending else src,
                          "stale": stale,
                          "pnl_bp": move_bp + cy_bp, "move_bp": move_bp, "carry_bp": cy_bp,
                          "mtm": move_bp * float(row["dv01"]) + cy, "carry": cy,
                          "model_side_now": r["model_side"], "conviction_now": r["conviction"]["tier"],
                          "agrees_now": r["model_side"] == row["side"],
                          "risk_1sigma": r["sigma_bp"] * float(row["dv01"])})
        elif row["status"] == "closed":
            closed.append({**row, "pnl": float(row["realised_pnl"] or 0),
                           "pnl_bp": float(row["realised_pnl"] or 0) / float(row["dv01"]),
                           "agreed": row["model_side_at_entry"] == row["side"]})
    def stats(xs):
        p = np.array([x["pnl"] for x in xs])
        return {"n": len(p), "hit": float((p > 0).mean() * 100) if len(p) else None,
                "total": float(p.sum()) if len(p) else 0.0}
    return {"auto_closed": auto, "uncommitted": uncommitted_changes(rows), "alerts": alerts, "open": open_, "closed": closed, "open_mtm": float(sum(x["mtm"] for x in open_)),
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
                 f"entry {(format(float(x['entry_level_bp']), '7.1f') if x['entry_level_bp'] else 'pending'):>7s} ({x['entry_date']})  now {x['level_now']:7.1f} ({x['asof']})  "
                 f"MTM {x['mtm'] / 1e3:+7.1f}k  target {x['target_bp'] or '–'} / stop {x['stop_bp'] or '–'}"
                 f"{(' / expires ' + x['expires']) if x['expires'] else ''}  model now: {x['model_side_now']} [{x['conviction_now']}]"
                 f"{'' if x['agrees_now'] else '  <- model disagrees'}")
    L.append(f"  open MTM {b['open_mtm'] / 1e3:+.1f}k · 1σ 3m risk ≈ {b['open_risk'] / 1e3:.0f}k (uncorrelated approx.)")
    for lbl, k in (("all closed", "closed_all"), ("agreed with model", "closed_agreed"), ("overrode model", "closed_overrode")):
        s = b[k]
        if s["n"]:
            L.append(f"  {lbl:18s} n={s['n']:3d} hit {s['hit']:.0f}% total {s['total'] / 1e3:+.1f}k")
    return "\n".join(L)


def html_section(b: dict, public: bool = False) -> str:
    if not b["open"] and not b["closed"]:
        return ""
    def tr(cells): return "<tr>" + "".join(f"<td>{c}</td>" for c in cells) + "</tr>"
    def tgt(x):
        lv = lambda k: f"{float(x[k]):.0f}" if x[k] else "–"
        t = f"{lv('target_bp')} / {lv('stop_bp')}"
        return t + (f" <span class='se'>until {x['expires']}</span>" if x["expires"] else "")
    o = "".join(tr([f"<b>{html.escape(x['instrument'])}</b> {x['side']}",
                    f"{x['entry_date']}", (f"{float(x['entry_level_bp']):.1f}" if x['entry_level_bp']
                                           else f"<span class='se'>{x['entry_date']} close (pending)</span>"),
                    f"{x['level_now']:.1f} <span class='se'>{x['asof']} · {x['mark_source']}</span>",
                    tgt(x), f"<b>{x['pnl_bp']:+.1f} bp</b>",
                    f"{x['mtm'] / 1e3:+.1f}k <span class='se'>@ {float(x['dv01']):,.0f}/bp</span>",
                    f"<span class='se'>MODEL:</span> {html.escape(x.get('model_reason') or (x['model_side_at_entry'] + ' [' + x['conviction_at_entry'] + ']'))}",
                    f"<span class='se'>MINE:</span> {html.escape(x.get('my_view') or x['thesis'])}",
                    html.escape(x.get("wrong_if") or "–")]) for x in b["open"])
    c = "".join(tr([f"{html.escape(x['instrument'])} {x['side']}", f"{x['entry_date']} → {x['exit_date']}",
                    f"{float(x['entry_level_bp']):.1f} → {float(x['exit_level_bp']):.1f} <span class='se'>{x['exit_reason']}</span>",
                    f"<b>{x['pnl_bp']:+.1f} bp</b>", f"{x['pnl'] / 1e3:+.1f}k",
                    "agreed" if x["agreed"] else "overrode", html.escape(x["thesis"])]) for x in b["closed"])
    tot_bp = sum(x["pnl_bp"] for x in b["open"]) + sum(x["pnl_bp"] for x in b["closed"])
    summ = " · ".join(f"{lbl}: n={b[k]['n']}, hit {b[k]['hit']:.0f}%, {b[k]['total'] / 1e3:+.1f}k"
                      for lbl, k in (("All closed", "closed_all"), ("Agreed with model", "closed_agreed"),
                                     ("Overrode model", "closed_overrode")) if b[k]["n"])
    title = "Calls and P&L" if public else "My book"
    lede = ("Live paper P&L on the calls published on Marketpad. Euro-area spreads are marked on the quoted basis at entry: "
            "the ECB's monthly series moves the mark, plus any manual quotes I record. Carry is accrued. Paper trades, not investment advice.")
    return f"""<section id="book"><h2>{title}</h2>
<p class="lede">{lede} Total P&L {tot_bp:+.1f} bp (open {b['open_mtm'] / 1e3:+.1f}k at paper size).</p>
<div class="card"><table class="num"><thead><tr><th>Call</th><th>Opened</th><th>Entry (bp)</th><th>Now</th><th>Target / stop</th>
<th>P&L (bp, incl. carry)</th><th>P&L at paper size</th><th>Model's reason (at entry, automatic)</th><th>My discretionary reasons</th><th>Wrong if…</th></tr></thead>
<tbody>{o or '<tr><td colspan=10>No open calls</td></tr>'}</tbody></table>
<p class="note">The model's reason is generated from its own readings at entry. My reasons cover things the model cannot see (issuance, debt maturity, politics), so they are shown separately.</p></div>
{f'<div class="card"><table class="num"><thead><tr><th>Call</th><th>Dates</th><th>Levels</th><th>P&L (bp)</th><th>P&L</th><th>vs model</th><th>Thesis</th></tr></thead><tbody>{c}</tbody></table><p class="note">{summ}</p></div>' if b['closed'] else ''}
</section>"""


def model_short(reason: str) -> str:
    import re
    m = re.match(r"^(\w+) conviction \((\d+)th pctl\).*?(mostly carry|mostly direction|carry and direction)", reason or "")
    return f"{m.group(1)} ({m.group(2)}th), {m.group(3)}" if m else ""


def to_public(b: dict) -> dict:
    """Book summary for the public JSON / Marketpad widget."""
    keep = ("instrument", "side", "entry_date", "entry_level_bp", "target_bp", "stop_bp", "expires", "thesis",
            "conviction_at_entry", "model_side_at_entry", "model_reason", "my_view", "wrong_if", "notes")
    corr = load_corrections()
    extra = lambda x: {"model_short": model_short(x.get("model_reason")), "links": _links(x),
                       "corrections": [{k: c[k] for k in ("field", "old", "new", "date", "type", "reason")}
                                       for c in corr.get(x["id"], [])]}
    return {"open": [{**{k: x[k] for k in keep}, **extra(x),
                      "level_now": x["level_now"], "asof": x["asof"], "stale": x.get("stale", False),
                      "mark_detail": _latest_mark_source(x),
                      "mark_source": x["mark_source"], "pnl_bp": x["pnl_bp"]} for x in b["open"]],
            "closed": [{**{k: x[k] for k in keep}, **extra(x), **_closed_parts(x),
                        "exit_date": x["exit_date"], "exit_level_bp": x["exit_level_bp"],
                        "exit_reason": x["exit_reason"], "pnl_bp": x["pnl_bp"]} for x in b["closed"]],
            "uncommitted": b.get("uncommitted", []), "alerts": b.get("alerts", [])}


def _latest_mark_source(x: dict) -> str:
    """Source text of the quote behind the current mark (empty for model marks)."""
    if x.get("mark_source") not in ("your mark", "auto mark"):
        return ""
    mk = [m for m in load_marks().get(x["id"], []) if str(m[0])[:10] == x["asof"][:10]]
    return mk[-1][3] if mk else ""


def _closed_parts(x: dict) -> dict:
    """Realised P&L in bp split into spread move and carry (carry = total - move)."""
    move = _sign(x["instrument"], x["side"]) * (float(x["entry_level_bp"]) - float(x["exit_level_bp"]))
    total = float(x.get("realised_pnl") or 0) / float(x["dv01"])
    return {"move_bp": move, "carry_bp": total - move, "pnl_bp": total}


def marketpad_html(res: dict, paths: dict | None = None) -> str:
    """Call log as an HTML table in Marketpad's format: Opened / Call / Thesis / Wrong if… / Status."""
    def call_cell(x):
        bits = [f"Entry {float(x['entry_level_bp']):+.0f}bp" if x["entry_level_bp"] else f"Entry at the {x['entry_date']} close"]
        if x["target_bp"]: bits.append(f"Target {float(x['target_bp']):+.0f}bp")
        if x["stop_bp"]: bits.append(f"Stop {float(x['stop_bp']):+.0f}bp")
        if x["expires"]: bits.append(f"until {x['expires']}")
        return f"<b>{html.escape(x['instrument'])} {html.escape(x['side'])}</b><br><small>{' · '.join(bits)}</small>"

    def wrong_if(x):
        if x.get("wrong_if"):
            return html.escape(x["wrong_if"])
        if x["stop_bp"]:
            direction = "above" if _sign(x["instrument"], x["side"]) > 0 else "below"
            return f"{html.escape(x['instrument'])} goes {direction} {float(x['stop_bp']):+.0f}bp"
        return "–"

    live = {o["id"]: o for o in mark(res, paths)["open"]}
    def status(x):
        if x["status"] == "open":
            o = live.get(x["id"])
            if o and o.get("pending"):
                return f"Open · entry pending ({x['entry_date']} close)"
            return (f"Open · now {o['level_now']:+.0f}bp ({o['asof']}) · P&L {o['pnl_bp']:+.1f}bp" if o else "Open")
        p = _closed_parts(x)
        why = {"target": "target hit", "stop": "stopped out", "expiry": "expired", "manual": "closed"}.get(x["exit_reason"], "closed")
        return (f"Closed {x['exit_date']}: {why}, {p['pnl_bp']:+.1f}bp incl. carry "
                f"(spread {p['move_bp']:+.1f}, carry {p['carry_bp']:+.1f}) {'✓' if p['pnl_bp'] > 0 else '✗'}")

    rows = sorted(load(), key=lambda x: x["entry_date"], reverse=True)
    corr = load_corrections()
    def extras(x):
        out = ""
        if x.get("notes"):
            out += f"<br><small>{html.escape(x['notes'])}</small>"
        for c in corr.get(x["id"], []):
            out += (f"<br><small>{html.escape(c['type'].capitalize())} {html.escape(c['date'])}: {html.escape(c['field'])} "
                    f"{html.escape(c['old'])} → {html.escape(c['new'])} ({html.escape(c['reason'])})</small>")
        if _links(x):
            out += "<br><small>" + " · ".join(f'<a href="{html.escape(u, quote=True)}">{html.escape(u.split("//", 1)[1].split("/", 1)[0])}</a>'
                                               for u in _links(x)) + "</small>"
        return out
    def thesis_cell(x):
        if not (x.get("model_reason") or x.get("my_view")):
            return html.escape(x["thesis"]) + extras(x)
        return (f"<b>Model:</b> {html.escape(x.get('model_reason', ''))}<br>"
                f"<b>My view:</b> {html.escape(x.get('my_view') or x['thesis'])}" + extras(x))

    body = "".join(f"<tr><td>{x['entry_date']}</td><td>{call_cell(x)}</td><td>{thesis_cell(x)}</td>"
                   f"<td>{wrong_if(x)}</td><td>{status(x)}</td></tr>" for x in rows)
    out = ("<table>\n<thead><tr><th>Opened</th><th>Call</th><th>Thesis</th><th>Wrong if…</th><th>Status</th></tr></thead>\n"
           f"<tbody>{body}</tbody>\n</table>")
    return out.encode("ascii", "xmlcharrefreplace").decode()   # safe on pages without a UTF-8 declaration
