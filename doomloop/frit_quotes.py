"""Daily quotes for marking the FR-IT call until Bloomberg data is available.

  Italy:  Il Sole 24 Ore Radiocor closing report ("BTp: spread chiude ..."), 10Y benchmark BTP close.
  France: Agence France Tresor / Banque de France TEC 10 (constant-maturity 10Y rate).

The parser is strict: it refuses anything that is not a closing report, or that does not name
the benchmark bond and its yield, rather than guessing. A mark is only made when both legs
are for the same date.

    python -m doomloop.frit_quotes radiocor <url>     # print the parsed Italy close as JSON
    python -m doomloop.frit_quotes tec10 2026-12-22   # France TEC 10 for a date
    python -m doomloop.frit_quotes mark <url>         # both legs for the report's date + the trade.py command
    python -m doomloop.frit_quotes spread 4.61 4.28   # FR-IT in bp
    python -m doomloop.frit_quotes record-it <url>    # append the Italy close to marketdata/radiocor_it10y.csv

The Radiocor closes are COLLECTED only, not used by the model: the ECB's Italian 10Y sits 7-16bp
above the Radiocor benchmark BTP (different bonds), and that gap has to be measured over several
months before the two can be joined.

TEC 10 comes from the Banque de France Webstat API (series FM.D.FR.EUR.FR2.BB.FRMOYTEC10.HSTA,
the daily TEC 10 that AFT also publishes). The API needs a key; in the cloud environment the
network proxy adds it to requests to webstat.banque-france.fr, so no key lives in code or config.
"""
from __future__ import annotations

import html
import json
import re
import sys
from datetime import date
from pathlib import Path

import requests

from . import config as C

MONTHS_IT = {"gennaio": 1, "febbraio": 2, "marzo": 3, "aprile": 4, "maggio": 5, "giugno": 6, "luglio": 7,
             "agosto": 8, "settembre": 9, "ottobre": 10, "novembre": 11, "dicembre": 12}


class QuoteError(RuntimeError):
    """A source could not be read unambiguously: no mark is made."""


def _text(page: str) -> str:
    page = re.sub(r"<script.*?</script>|<style.*?</style>", " ", page, flags=re.S)
    return re.sub(r"\s+", " ", html.unescape(re.sub(r"<[^>]+>", " ", page))).strip()


def parse_radiocor(page: str, url: str) -> dict:
    """Italy 10Y close from a Radiocor closing report. Returns date, yield (%), bond, url."""
    m = re.search(r"nRC_(\d{2})\.(\d{2})\.(\d{4})_(\d{2})\.(\d{2})_", url)
    if not m:
        raise QuoteError(f"not a Radiocor article URL: {url}")
    day = date(int(m.group(3)), int(m.group(2)), int(m.group(1)))
    t = _text(page)
    if not re.search(r"BTp:?\s*spread\s+(chiude|a\s+\d+\s+punti\s+in\s+chiusura|[^.]{0,40}in\s+chiusura)", t, flags=re.I):
        raise QuoteError("not a closing report (title has no 'spread chiude' / 'in chiusura')")
    bond = re.search(r"BTp\s+decennale[^.]{0,120}?scadenza\s+(\d{1,2})\s+(" + "|".join(MONTHS_IT) + r")\s+(\d{4})", t, flags=re.I)
    if not bond:
        raise QuoteError("the report does not name the benchmark bond's maturity")
    after = t[bond.end():bond.end() + 160]
    y = re.search(r"\b(?:al|a|allo)\s+(\d{1,2},\d{1,3})\s*%", after)
    if not y:
        raise QuoteError("could not read the benchmark yield next to the bond")
    mat = date(int(bond.group(3)), MONTHS_IT[bond.group(2).lower()], int(bond.group(1)))
    return {"date": str(day), "yield_pct": float(y.group(1).replace(",", ".")), "bond": f"BTP {mat:%d %b %Y}",
            "source": f"Il Sole 24 Ore Radiocor close, BTP {mat:%b %Y}, {day:%d %b %Y}", "url": url,
            "published": f"{m.group(4)}:{m.group(5)}"}


def fetch_radiocor(url: str) -> dict:
    r = requests.get(url, headers={"User-Agent": C.USER_AGENT}, timeout=C.HTTP_TIMEOUT)
    r.raise_for_status()
    return parse_radiocor(r.text, url)


TEC10_SERIES = "FM.D.FR.EUR.FR2.BB.FRMOYTEC10.HSTA"
WEBSTAT_OBS = "https://webstat.banque-france.fr/api/explore/v2.1/catalog/datasets/observations/records/"


def tec10(day: str) -> dict:
    """France TEC 10 (%) for exactly this date, or QuoteError (no fallback to another day)."""
    params = {"refine": f'series_key:"{TEC10_SERIES}"', "where": f'time_period_end = date\'{day}\' AND obs_value IS NOT NULL',
              "select": "obs_value,time_period_end", "limit": "5"}
    r = requests.get(WEBSTAT_OBS, params=params, headers={"User-Agent": C.USER_AGENT}, timeout=C.HTTP_TIMEOUT)
    if r.status_code in (401, 403):
        raise QuoteError(f"Webstat refused the request ({r.status_code}): API key missing or invalid")
    r.raise_for_status()
    rows = [x for x in r.json().get("results", []) if str(x.get("time_period_end"))[:10] == day]
    if len(rows) != 1:
        raise QuoteError(f"TEC 10 for {day}: expected one observation, got {len(rows)} (not published yet?)")
    return {"date": day, "yield_pct": float(rows[0]["obs_value"]),
            "source": f"Banque de France Webstat TEC 10 ({TEC10_SERIES}), {date.fromisoformat(day):%d %b %Y}"}


ITALY_FILE = Path(__file__).resolve().parent.parent / "marketdata" / "radiocor_it10y.csv"
ITALY_FIELDS = ["date", "yield_pct", "bond", "published", "url"]


def record_italy(q: dict, path: Path | None = None) -> bool:
    """Append one parsed Radiocor close. Never changes or duplicates an existing date: returns False
    if that date is already recorded (with the same yield) and raises if it differs."""
    import csv
    path = path or ITALY_FILE
    path.parent.mkdir(parents=True, exist_ok=True)
    rows = list(csv.DictReader(open(path, newline=""))) if path.exists() else []
    for r in rows:
        if r["date"] == q["date"]:
            if abs(float(r["yield_pct"]) - q["yield_pct"]) > 1e-9:
                raise QuoteError(f"{q['date']} already recorded at {r['yield_pct']}%, not {q['yield_pct']}%: needs a correction")
            return False
    rows.append({"date": q["date"], "yield_pct": f"{q['yield_pct']:.2f}", "bond": q["bond"],
                 "published": q["published"], "url": q["url"]})
    rows.sort(key=lambda r: r["date"])
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=ITALY_FIELDS); w.writeheader(); w.writerows(rows)
    return True


def spread_bp(fr_pct: float, it_pct: float) -> float:
    """FR-IT in bp (France minus Italy), rounded to 0.1bp as the quotes have 2 decimals."""
    return round(100 * (fr_pct - it_pct), 1)


def frit_mark(radiocor_url: str, trade_id: str = "1") -> dict:
    """Both legs for the Radiocor report's own date. Raises if either is missing."""
    it = fetch_radiocor(radiocor_url)
    fr = tec10(it["date"])
    lvl = spread_bp(fr["yield_pct"], it["yield_pct"])
    src = (f"France {fr['yield_pct']:.3f}%: {fr['source']}; Italy {it['yield_pct']:.2f}%: {it['source']} ({it['url']}). "
           "TEC 10 is a constant-maturity rate and the BTP figure is a single bond; timing match not confirmed.")
    return {"date": it["date"], "level_bp": lvl, "france": fr, "italy": it, "source": src,
            "command": ["python", "trade.py", "mark", trade_id, f"{lvl:.1f}", "--date", it["date"], "--auto", "--source", src]}


def main(argv=None):
    a = argv if argv is not None else sys.argv[1:]
    if a[:1] == ["radiocor"] and len(a) == 2:
        print(json.dumps(fetch_radiocor(a[1]), indent=1))
    elif a[:1] == ["tec10"] and len(a) == 2:
        print(json.dumps(tec10(a[1]), indent=1))
    elif a[:1] == ["mark"] and len(a) == 2:
        print(json.dumps(frit_mark(a[1]), indent=1))
    elif a[:1] == ["record-it"] and len(a) == 2:
        q = fetch_radiocor(a[1]); added = record_italy(q)
        print(f"{'recorded' if added else 'already recorded'}: Italy {q['yield_pct']:.2f}% {q['bond']} {q['date']}")
    elif a[:1] == ["spread"] and len(a) == 3:
        print(spread_bp(float(a[1]), float(a[2])))
    else:
        raise SystemExit(__doc__)


if __name__ == "__main__":
    main()
