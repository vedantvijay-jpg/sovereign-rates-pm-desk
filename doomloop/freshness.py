"""Data-freshness check: is every source still updating?

Three series silently stopped updating while this project was built (ECB HICP, OECD UK 3M,
OECD Japan CPI). Forward-fills would hide that, so data.build() records each raw series'
last real observation and this module compares it with how stale it is allowed to be.
"""
from __future__ import annotations

import json
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
# allowed age in days by category (publication lags included)
MAX_AGE = {"daily": 7, "monthly_yield": 75, "monthly_ecb": 100, "monthly_macro": 150}
# known, documented gaps where a fallback is in use: shown as "fallback", not as a warning
KNOWN = {"monthly_macro:CPI JP": "OECD monthly series ended 2021; extended with OECD Economic Outlook annual CPI"}
# the dashboard is meaningless without these: a stale one fails the public build
CRITICAL = {"daily:US 10Y", "daily:UK 10Y", "daily:JP 10Y", "daily:DE 10Y",
            "monthly_yield:IT 10Y", "monthly_yield:FR 10Y"}
# The Bank of England pauses its yield-curve estimates over Christmas (Dec 2026: no data after
# 17 Dec). Between 20 Dec and 10 Jan the UK curve may be up to 14 days old without blocking the
# public build. It is still listed as late, so the dashboard's data warning stays visible.
HOLIDAY_GRACE = {"daily:UK 10Y", "daily:UK 5Y"}
HOLIDAY_MAX_AGE = 14


def _in_holiday_window(d: date) -> bool:
    return (d.month == 12 and d.day >= 20) or (d.month == 1 and d.day <= 10)


def check(path: Path = ROOT / "data" / "freshness.json") -> dict:
    if not path.exists():
        return {"rows": [], "late": [], "critical_late": [], "built": None}
    d = json.loads(path.read_text())
    today = date.fromisoformat(d["built"])
    rows = []
    for key, last in sorted(d["last_obs"].items()):
        cat, name = key.split(":", 1)
        age = (today - date.fromisoformat(last)).days if last else None
        ok = (age is not None and age <= MAX_AGE[cat]) or key in KNOWN
        grace = (key in HOLIDAY_GRACE and _in_holiday_window(today)
                 and age is not None and age <= HOLIDAY_MAX_AGE)
        rows.append({"series": name, "category": cat, "last_obs": last, "age_days": age,
                     "max_age": MAX_AGE[cat], "ok": ok, "critical": key in CRITICAL, "note": KNOWN.get(key, ""),
                     "holiday_grace": grace})
    late = [r for r in rows if not r["ok"]]
    return {"rows": rows, "late": late, "built": d["built"],
            "critical_late": [r for r in late if r["critical"] and not r["holiday_grace"]]}


def text(f: dict) -> str:
    if not f["late"]:
        return f"DATA FRESHNESS: all {len(f['rows'])} sources current."
    return "DATA FRESHNESS: LATE -> " + ", ".join(
        f"{r['series']} (last {r['last_obs']}, {r['age_days']}d old, limit {r['max_age']}d)" for r in f["late"])


def banner_html(f: dict) -> str:
    if not f["late"]:
        return ""
    items = ", ".join(f"{r['series']} (last obs {r['last_obs']})" for r in f["late"][:8])
    more = f" and {len(f['late']) - 8} more" if len(f["late"]) > 8 else ""
    return (f'<div class="stale"><b>⚠ Data warning:</b> {len(f["late"])} source(s) have not updated within their '
            f'normal publication window: {items}{more}. Readings that depend on them may be stale.</div>')


def table_html(f: dict) -> str:
    rows = "".join(f"<tr><td>{r['series']}</td><td>{r['category'].replace('_', ' ')}</td><td>{r['last_obs'] or '–'}</td>"
                   f"<td>{r['age_days'] if r['age_days'] is not None else '–'}d / {r['max_age']}d</td>"
                   f"<td>{('fallback: ' + r['note']) if r['note'] else ('✓ current' if r['ok'] else '<b>⚠ late</b>')}</td></tr>" for r in f["rows"])
    return (f"<table class='num scroll'><thead><tr><th>Series</th><th>Type</th><th>Last real observation</th>"
            f"<th>Age / allowed</th><th>Status</th></tr></thead><tbody>{rows}</tbody></table>")
