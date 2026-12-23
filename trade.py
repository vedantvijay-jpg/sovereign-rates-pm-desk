#!/usr/bin/env python3
"""Record your calls as trades and track them against the model.

    python trade.py open IT-DE tightener --dv01 5000 --target 105 --stop 135 --thesis "ECB backstop; carry"
    python trade.py open UK-DE tightener --dv01 4000 --target auto --stop auto --expires 2027-03-31
    python trade.py open "JP 10Y" payer --dv01 3000 --level 270.5 --date 2026-12-14
    python trade.py close 1                      # at the latest level (or --level / --date)
    python trade.py list                         # open trades, MTM, and model agreement
    python trade.py export                       # call log as HTML for Marketpad (output/calls_marketpad.html)
    python trade.py mark 2 52.5                  # record your own quote (euro spreads only update monthly in the model)

--target / --stop are levels in bp (or "auto" = 1σ of 3m risk in your favour / against you);
--expires closes the trade on that date. Every run (run.py, trade.py, pm.py) checks the price
path since entry and closes trades automatically when a target, stop or expiry is hit.

The entry level defaults to the latest level in the model (monthly for euro spreads, so pass
--level for your actual fill). Trades live in ledger/trades.csv (editable in any spreadsheet).
"""
import argparse

from doomloop import book as BK
from doomloop import logs
from doomloop.indicators import INSTRUMENTS
from doomloop.pipeline import pm_results


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    logs.setup(quiet=True)   # only warnings/errors (stale or failed sources) on stderr
    o = sub.add_parser("open"); o.add_argument("instrument"); o.add_argument("side")
    o.add_argument("--dv01", type=float, required=True, help="risk per bp, in currency")
    o.add_argument("--thesis", default=""); o.add_argument("--level", type=float); o.add_argument("--date")
    o.add_argument("--target", help="take-profit level in bp, or 'auto'")
    o.add_argument("--stop", help="stop-loss level in bp, or 'auto'")
    o.add_argument("--expires", help="close automatically on this date (YYYY-MM-DD)")
    o.add_argument("--at-close", action="store_true",
                   help="entry = that day's real close, filled in automatically once published")
    o.add_argument("--my-view", default="", help="your discretionary reasons (shown separately from the model's)")
    o.add_argument("--wrong-if", default="", help="what would prove the call wrong")
    c = sub.add_parser("close"); c.add_argument("id"); c.add_argument("--level", type=float); c.add_argument("--date")
    sub.add_parser("list"); sub.add_parser("export")
    mk = sub.add_parser("mark"); mk.add_argument("id"); mk.add_argument("level", type=float); mk.add_argument("--date")
    mk.add_argument("--source", default="", help="where the quote came from (stored with the mark)")
    mk.add_argument("--auto", action="store_true", help="automatic mark: moves the mark but never closes the call")
    a = ap.parse_args()
    if a.cmd == "open" and a.instrument not in INSTRUMENTS:
        raise SystemExit(f"unknown instrument {a.instrument!r}; choose from {list(INSTRUMENTS)}")

    res, _, paths = pm_results(with_paths=True)
    if a.cmd == "open":
        row = BK.open_trade(res, a.instrument, a.side, a.dv01, a.thesis, a.level, a.date, a.target, a.stop, a.expires, paths,
                            my_view=a.my_view, wrong_if=a.wrong_if, at_close=a.at_close)
        r = res[a.instrument]
        print(f"opened #{row['id']}: {row['side']} {row['instrument']} DV01 {float(row['dv01']):,.0f} at "
              f"{(row['entry_level_bp'] + ' bp') if row['entry_level_bp'] else 'the ' + row['entry_date'] + ' close (pending)'}. Model: {r['model_side']} [{r['conviction']['tier']}, edge {r['edge']:+.2f}σ]"
              + ("" if r["model_side"] == a.side else "  <- you are overriding the model"))
        print(f"1σ 3m risk on this trade ≈ {r['sigma_bp'] * a.dv01 / 1e3:.0f}k"
              + (f" · target {row['target_bp']} bp" + (f" (+{abs(float(row['entry_level_bp']) - float(row['target_bp'])) * a.dv01 / 1e3:.0f}k)" if row["entry_level_bp"] else "")
                 if row["target_bp"] else "")
              + (f" · stop {row['stop_bp']} bp" + (f" (-{abs(float(row['entry_level_bp']) - float(row['stop_bp'])) * a.dv01 / 1e3:.0f}k)" if row["entry_level_bp"] else "")
                 if row["stop_bp"] else "")
              + (f" · expires {row['expires']}" if row["expires"] else ""))
    elif a.cmd == "mark":
        BK.add_mark(a.id, a.level, a.date, a.source, a.auto)
        print(f"recorded {'an automatic' if a.auto else 'your'} mark for #{a.id}: {a.level:.1f} bp on {a.date or 'today'}")
    elif a.cmd == "close":
        row = BK.close_trade(res, a.id, a.level, a.date)
        print(f"closed #{row['id']} {row['instrument']} at {row['exit_level_bp']} bp: P&L {float(row['realised_pnl']) / 1e3:+.1f}k")
    print(BK.text(BK.mark(res, paths)))
    if a.cmd == "export":
        from pathlib import Path
        out = Path(__file__).resolve().parent / "output" / "calls_marketpad.html"
        out.parent.mkdir(exist_ok=True); out.write_text(BK.marketpad_html(res, paths))
        print(f"\nwrote {out}: paste its table into the Calls section of Marketpad")


if __name__ == "__main__":
    main()
