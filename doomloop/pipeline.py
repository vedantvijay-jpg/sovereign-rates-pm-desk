"""Shared: load data and compute the PM sheet (used by pm.py and trade.py)."""
import warnings

from . import analytics as A
from . import config as C
from . import ev as E
from . import indicators as I
from . import transmission as T
from .data import load


def price_paths(M, D) -> dict:
    """Level history per instrument for auto-exits: daily if every leg has daily data."""
    out = {}
    for n, inst in I.INSTRUMENTS.items():
        P = D if all(leg in D for leg in inst.legs) else M
        out[n] = (P.dates, inst.level(P))
    return out


def pm_results(refresh: bool = False, with_paths: bool = False):
    with warnings.catch_warnings():   # numpy all-NaN-window warnings, scoped to this call only
        warnings.simplefilter("ignore", category=RuntimeWarning)
        return _pm_results(refresh, with_paths)


def _pm_results(refresh: bool, with_paths: bool):
    M, D = load(refresh=refresh)
    T.calibrate_bank_book(M)
    mon = A.monitor_all(M)
    trans = {c: T.fit_transmission(M, c, bands=False) for c in C.COUNTRIES}
    stress = T.run_stress(M, T.StressModel.fit(M), trans)
    res, meta = E.analyse_all(I.build_all(M, mon), M.dates, stress)
    return (res, meta, price_paths(M, D)) if with_paths else (res, meta)
