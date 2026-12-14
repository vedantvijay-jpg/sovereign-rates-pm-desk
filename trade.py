#!/usr/bin/env python3
"""Record your calls as trades and track them against the model.

    python trade.py open IT-DE tightener --dv01 5000 --thesis "ECB backstop; carry"
    python trade.py open "JP 10Y" payer --dv01 3000 --level 270.5 --date 2026-12-14
    python trade.py close 1                      # at the latest level (or --level / --date)
    python trade.py list                         # open trades, MTM, and model agreement

The entry level defaults to the latest level in the model (monthly for euro spreads, so pass
--level for your actual fill). Trades live in ledger/trades.csv (editable in any spreadsheet).
"""
import argparse

from doomloop import book as BK
from doomloop.indicators import INSTRUMENTS
from doomloop.pipeline import pm_results


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    o = sub.add_parser("open"); o.add_argument("instrument"); o.add_argument("side")
    o.add_argument("--dv01", type=float, required=True, help="risk per bp, in currency")
    o.add_argument("--thesis", default=""); o.add_argument("--level", type=float); o.add_argument("--date")
    c = sub.add_parser("close"); c.add_argument("id"); c.add_argument("--level", type=float); c.add_argument("--date")
    sub.add_parser("list")
    a = ap.parse_args()
    if a.cmd == "open" and a.instrument not in INSTRUMENTS:
        raise SystemExit(f"unknown instrument {a.instrument!r}; choose from {list(INSTRUMENTS)}")

    res, _ = pm_results()
    if a.cmd == "open":
        row = BK.open_trade(res, a.instrument, a.side, a.dv01, a.thesis, a.level, a.date)
        r = res[a.instrument]
        print(f"opened #{row['id']}: {row['side']} {row['instrument']} DV01 {float(row['dv01']):,.0f} at "
              f"{row['entry_level_bp']} bp. Model: {r['model_side']} [{r['conviction']['tier']}, edge {r['edge']:+.2f}σ]"
              + ("" if r["model_side"] == a.side else "  <- you are overriding the model"))
        print(f"1σ 3m risk on this trade ≈ {r['sigma_bp'] * a.dv01 / 1e3:.0f}k")
    elif a.cmd == "close":
        row = BK.close_trade(res, a.id, a.level, a.date)
        print(f"closed #{row['id']} {row['instrument']} at {row['exit_level_bp']} bp: P&L {float(row['realised_pnl']) / 1e3:+.1f}k")
    print(BK.text(BK.mark(res)))


if __name__ == "__main__":
    main()
