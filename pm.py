#!/usr/bin/env python3
"""PM decision sheet from the command line.

    python pm.py                               # scoreboard for all instruments
    python pm.py IT-DE                         # drill-down: indicators, scenarios, analogues, sizing
    python pm.py IT-DE --view -15 --weight 0.7 # blend your own call (bp over 3m) with the model
    python pm.py --list                        # instrument names

Your standing views live in views.toml (see views.example.toml); --view/--weight override them.
"""
import argparse
import warnings

warnings.filterwarnings("ignore", category=RuntimeWarning)

from doomloop import analytics as A
from doomloop import config as C
from doomloop import ev as E
from doomloop import indicators as I
from doomloop import pm_sheet as PM
from doomloop import transmission as T
from doomloop.data import load


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("instrument", nargs="?")
    ap.add_argument("--view", type=float, help="your expected move in the level over 3m, bp (negative = falls)")
    ap.add_argument("--weight", type=float, default=None, help="weight on your view, 0-1 (default 0.5)")
    ap.add_argument("--refresh", action="store_true")
    ap.add_argument("--list", action="store_true")
    a = ap.parse_args()
    if a.list:
        print("\n".join(I.INSTRUMENTS)); return
    if a.instrument and a.instrument not in I.INSTRUMENTS:
        raise SystemExit(f"unknown instrument {a.instrument!r}; choose from {list(I.INSTRUMENTS)}")

    M, _ = load(refresh=a.refresh)
    T.calibrate_bank_book(M)
    mon = A.monitor_all(M)
    trans = {c: T.fit_transmission(M, c, bands=False) for c in C.COUNTRIES}
    stress = T.run_stress(M, T.StressModel.fit(M), trans)
    res, meta = E.analyse_all(I.build_all(M, mon), M.dates, stress)
    views = PM.load_views()
    if a.instrument and a.view is not None:
        views[a.instrument] = {**views.get(a.instrument, {}), "expected_bp": a.view}
    if a.instrument and a.weight is not None:
        views.setdefault(a.instrument, {})["weight"] = a.weight
    print(PM.text_report(res, views, meta, a.instrument))


if __name__ == "__main__":
    main()
