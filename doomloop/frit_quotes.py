"""Daily quotes for marking the FR-IT call until Bloomberg data is available.

  Italy:  Il Sole 24 Ore Radiocor closing report ("BTp: spread chiude ..."), 10Y benchmark BTP close.
  France: Agence France Tresor / Banque de France TEC 10 (constant-maturity 10Y rate).

The parser is strict: it refuses anything that is not a closing report, or that does not name
the benchmark bond and its yield, rather than guessing. A mark is only made when both legs
are for the same date.

    python -m doomloop.frit_quotes radiocor <url>     # print the parsed Italy close as JSON
    python -m doomloop.frit_quotes spread 4.61 4.28   # FR-IT in bp

TEC 10: the AFT site refuses automated requests, and the Banque de France Webstat API needs a
(free) developer key. tec10() raises until that access is configured.
"""
from __future__ import annotations

import html
import json
import re
import sys
from datetime import date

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


def tec10(day: str) -> dict:
    """France TEC 10 for a date. Not available until Webstat API access is configured."""
    raise QuoteError("TEC 10 access is not configured: the AFT site refuses automated requests and the "
                     "Banque de France Webstat API needs a developer key")


def spread_bp(fr_pct: float, it_pct: float) -> float:
    """FR-IT in bp (France minus Italy), rounded to 0.1bp as the quotes have 2 decimals."""
    return round(100 * (fr_pct - it_pct), 1)


def main(argv=None):
    a = argv if argv is not None else sys.argv[1:]
    if a[:1] == ["radiocor"] and len(a) == 2:
        print(json.dumps(fetch_radiocor(a[1]), indent=1))
    elif a[:1] == ["spread"] and len(a) == 3:
        print(spread_bp(float(a[1]), float(a[2])))
    else:
        raise SystemExit(__doc__)


if __name__ == "__main__":
    main()
