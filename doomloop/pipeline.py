"""Shared: load data and compute the PM sheet (used by pm.py and trade.py)."""
import warnings

from . import analytics as A
from . import config as C
from . import ev as E
from . import indicators as I
from . import transmission as T
from .data import load


def pm_results(refresh: bool = False):
    warnings.filterwarnings("ignore", category=RuntimeWarning)
    M, _ = load(refresh=refresh)
    T.calibrate_bank_book(M)
    mon = A.monitor_all(M)
    trans = {c: T.fit_transmission(M, c, bands=False) for c in C.COUNTRIES}
    stress = T.run_stress(M, T.StressModel.fit(M), trans)
    return E.analyse_all(I.build_all(M, mon), M.dates, stress)
