"""Build-time integrity checks. Any FAILURE blocks the public build (the previous site stays
live and GitHub flags the failed run); warnings are reported but don't block.

They target the classes of error found so far: legs from different dates, monthly averages
treated as point prices, joins between differently-measured sources, stale values repeated,
implausible jumps, and call P&L that doesn't reconcile."""
from __future__ import annotations

import json
from datetime import date
from pathlib import Path

import numpy as np

from . import book as BK
from . import config as C
from .indicators import INSTRUMENTS

ROOT = Path(__file__).resolve().parent.parent


def run_checks(M, D, res, paths) -> dict:
    fail, warn, passed = [], [], 0
    def check(ok, msg, hard=True):
        nonlocal passed
        if ok: passed += 1
        else: (fail if hard else warn).append(msg)

    # 1. no stale repeats at the end of a daily yield (a sign of carried-forward values)
    for k in [f"{c} 10Y" for c in C.DAILY_YIELDS] + list(C.EXTRA_DAILY):
        v = D.df[k].dropna().tail(4).round(6)
        check(not (len(v) == 4 and v.nunique() == 1), f"{k}: last 4 closes identical ({v.iloc[-1]}), possibly stale")

    # 2. daily instruments: latest level uses both legs on the same real date, and its last move is plausible
    for n, inst in INSTRUMENTS.items():
        if not all(leg in D for leg in inst.legs):
            continue
        x = inst.level(D); ok = np.flatnonzero(~np.isnan(x))
        if len(ok) < 300:
            continue
        t = ok[-1]
        check(all(not np.isnan(D[leg][t]) for leg in inst.legs), f"{n}: legs not both real on {D.dates[t]}")
        d = np.diff(x[ok][-261:]); sd = np.std(d[:-1])
        check(abs(d[-1]) <= max(8 * sd, 40), f"{n}: last daily move {d[-1]:+.1f}bp is implausible (daily sd {sd:.1f}bp)")

    # 3. monthly instruments: last monthly move plausible
    for n, inst in INSTRUMENTS.items():
        x = inst.level(M); ok = np.flatnonzero(~np.isnan(x))
        d = np.diff(x[ok][-121:])
        if len(d) > 24:
            check(abs(d[-1]) <= max(6 * np.std(d[:-1]), 60), f"{n}: last monthly move {d[-1]:+.1f}bp is implausible", hard=False)

    # 4. source joins: gap between differently-measured sources must be modest
    fr = json.loads((ROOT / "data" / "freshness.json").read_text()) if (ROOT / "data" / "freshness.json").exists() else {}
    for k, g in (fr.get("splice_gap_pct") or {}).items():
        check(abs(g) < 0.25, f"{k}: splice gap {100 * g:.1f}bp between sources is too large")

    # 5. model outputs are well-formed
    for n, r in res.items():
        check(np.isfinite(r["sigma_bp"]) and r["sigma_bp"] > 0, f"{n}: sigma not positive")
        check(np.isfinite(r["edge"]), f"{n}: edge not finite")
        check(0 <= r["conviction"]["pctl"] <= 100, f"{n}: conviction percentile out of range")

    # 6. calls: entries, levels and P&L reconcile
    b = BK.mark(res, paths)
    for o in b["open"]:
        tag = f"call #{o['id']} {o['instrument']}"
        if o.get("pending"):
            age = (date.today() - date.fromisoformat(o["entry_date"][:10])).days
            check(age <= 7, f"{tag}: entry close for {o['entry_date']} still not published after {age} days")
            continue
        e = float(o["entry_level_bp"]); sgn = BK._sign(o["instrument"], o["side"])
        check(np.isfinite(e) and abs(float(o["basis_bp"] or 0)) < 50, f"{tag}: entry/basis not sane")
        check(o["asof"][:7] >= o["entry_date"][:7] or o["mark_source"] in ("your mark", "auto mark"),
              f"{tag}: marked with data older than its entry")
        pnl = sgn * (e - o["level_now"]) + o["carry_bp"]
        check(abs(pnl - o["pnl_bp"]) < 1e-6, f"{tag}: P&L doesn't reconcile ({pnl:.3f} vs {o['pnl_bp']:.3f})")
        if o["target_bp"]:
            check(sgn * (e - float(o["target_bp"])) > 0, f"{tag}: target on the wrong side of entry")
        if o["stop_bp"]:
            check(sgn * (e - float(o["stop_bp"])) < 0, f"{tag}: stop on the wrong side of entry")
    # 7. fills / automatic closes made by this build but not in the committed call record
    for m in b.get("uncommitted", []):
        check(False, m, hard=False)
    # 8. automatic marks at a stop or target: never closed automatically, so flag them loudly
    for m in b.get("alerts", []):
        check(False, m, hard=False)
    return {"failures": fail, "warnings": warn, "passed": passed}


def text(c: dict) -> str:
    s = f"INTEGRITY CHECKS: {c['passed']} passed, {len(c['failures'])} failed, {len(c['warnings'])} warnings"
    for m in c["failures"]: s += f"\n  FAIL: {m}"
    for m in c["warnings"]: s += f"\n  warn: {m}"
    return s


def html(c: dict) -> str:
    items = "".join(f"<li><b>FAIL</b> {m}</li>" for m in c["failures"]) + "".join(f"<li>warning: {m}</li>" for m in c["warnings"])
    return (f"<p><b>Integrity checks</b> (run on every build; a failure blocks publishing): {c['passed']} passed, "
            f"{len(c['failures'])} failed, {len(c['warnings'])} warnings.</p>" + (f"<ul>{items}</ul>" if items else ""))
