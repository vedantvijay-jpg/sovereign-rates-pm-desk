"""Shared fixtures: a synthetic monthly panel with every column the models read.

Tests never touch the network or the cached real data, so they run the same in CI.
"""
import numpy as np
import pandas as pd
import pytest

from doomloop import data as DT

COLUMNS = None  # filled lazily from data._monthly_expected() + EPU


def _columns():
    from doomloop import config as C
    cols = DT._monthly_expected() + [f"EPU {c}" for c in C.EPU]
    return list(dict.fromkeys(cols))


def synthetic_monthly(start="1990-01-01", end="2026-12-01", seed=7) -> pd.DataFrame:
    """Random-walk panel with plausible scales (yields in %, positive indices, EUR mn stocks)."""
    rng = np.random.default_rng(seed)
    idx = pd.date_range(start, end, freq="MS")
    n = len(idx)
    rw = lambda s0, sd: s0 + np.cumsum(rng.normal(0, sd, n))
    pos = lambda s0, sd: s0 * np.exp(np.cumsum(rng.normal(0, sd, n)))
    out = {}
    for c in _columns():
        kind = c.split()[0]
        if kind in {"IT", "FR", "DE", "ES", "PT", "GR", "US", "UK", "JP"}:   # yields
            out[c] = rw(4.0, 0.15)
        elif kind in {"POLICY", "CPI", "UNEMP", "GDP", "DEFICIT"}:
            out[c] = rw(3.0, 0.2)
        elif kind == "DEBT":
            out[c] = rw(90.0, 0.5)
        elif kind == "CISS":
            out[c] = np.clip(0.2 + np.cumsum(rng.normal(0, 0.02, n)), 0.01, 0.95)
        elif kind == "TARGET2":
            out[c] = rw(0.0, 10_000)
        elif kind == "BANKVOL":
            out[c] = pos(0.25, 0.1)
        else:   # BANKS, VIX, MOVE, SOVHOLD, BANKASSETS, HOMEBIAS, EPU
            out[c] = pos(100.0, 0.05)
    df = pd.DataFrame(out, index=idx)
    df["HOMEBIAS IT"] = 100 * df["SOVHOLD IT"] / df["BANKASSETS IT"]
    return df


@pytest.fixture(scope="session")
def synth_full():
    return synthetic_monthly()
