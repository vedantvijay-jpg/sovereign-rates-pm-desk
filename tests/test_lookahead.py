"""Look-ahead tests: compute on data up to a cut-off, then again with later data appended.
Values on or before the cut-off must not change; if they do, the calculation used the future.

Two layers are tested:
  * the models on a built panel (every indicator, the doom-loop monitor, fair value, the pooled
    EV composite, risk multiplier and edge)
  * the panel-construction helpers in data.py (forward-fill, interpolation, resampling, basket)
"""
import numpy as np
import pandas as pd
import pytest

from doomloop import analytics as A
from doomloop import data as DT
from doomloop import ev as E
from doomloop import fairvalue as FV
from doomloop import indicators as I
from doomloop.data import Panel

CUT = "2012-12-01"


def _same_until(a, b, n, label):
    """a = computed on truncated data (length n); b = computed on full data."""
    a, b = np.asarray(a, float), np.asarray(b, float)[:n]
    both_nan = np.isnan(a) & np.isnan(b)
    diff = ~both_nan & ~np.isclose(a, b, rtol=1e-9, atol=1e-9)
    assert not diff.any(), f"{label}: {diff.sum()} value(s) on/before the cut-off changed when later data was added " \
                           f"(first at row {np.flatnonzero(diff)[0]})"


@pytest.fixture(scope="module")
def panels(synth_full):
    full = Panel(synth_full)
    cut = Panel(synth_full.loc[:CUT])
    return cut, full, len(cut.dates)


@pytest.fixture(scope="module")
def built(panels):
    cut, full, n = panels
    mc, mf = A.monitor_all(cut), A.monitor_all(full)
    ic = {k: I.build(cut, inst, mc) for k, inst in I.INSTRUMENTS.items()}
    iff = {k: I.build(full, inst, mf) for k, inst in I.INSTRUMENTS.items()}
    return mc, mf, ic, iff, n


@pytest.mark.parametrize("key", ["sov", "z_sov", "bsi", "corr", "beta", "score"])
def test_doom_monitor_no_lookahead(built, key):
    mc, mf, _, _, n = built
    for c in mc:
        _same_until(mc[c][key], mf[c][key], n, f"doom monitor {c} {key}")


@pytest.mark.parametrize("key", ["x", "vol"] + I.RISK + [k for k in I.DIRECTIONAL if not k.startswith("fv_")])
def test_indicator_no_lookahead(built, key):
    _, _, ic, iff, n = built
    for name in ic:
        _same_until(ic[name][key], iff[name][key], n, f"{name} {key}")


@pytest.mark.parametrize("name", ["IT-DE", "US 10Y", "JGB 2s10s"])
def test_fair_value_no_lookahead(panels, built, name):
    """fv_lasso / fv_factor: walk-forward fits must only use data before each date."""
    cut, full, n = panels
    mc, mf, *_ = built
    inst = I.INSTRUMENTS[name]
    xc, xf = inst.level(cut), inst.level(full)
    wc = FV.walk_forward(xc, FV.drivers(cut, inst, mc), cut.dates)
    wf = FV.walk_forward(xf, FV.drivers(full, inst, mf), full.dates)
    for k in ("gap_lasso", "gap_factor"):
        _same_until(wc[k], wf[k], n, f"{name} {k}")


def _with_fv(ind):
    # stand-in fair-value gaps (causal by construction) so the pooled model can run quickly
    return {k: {**d, "fv_lasso": d["value"], "fv_factor": d["macro_fv"]} for k, d in ind.items()}


def test_pooled_ev_and_edge_no_lookahead(built):
    """Composite EV, risk multiplier and edge at t use only pairs whose outcome was known by t."""
    from doomloop import conviction as CV
    _, _, ic, iff, n = built
    ic, iff = _with_fv(ic), _with_fv(iff)
    pc, pf = E.PooledModel.fit(ic), E.PooledModel.fit(iff)
    sc, sf = CV.signal_series(pc, ic, E.H), CV.signal_series(pf, iff, E.H)
    for name in ic:
        _same_until(pc.comp[name], pf.comp[name], n, f"{name} composite EV")
        _same_until(pc.risk_mult[name], pf.risk_mult[name], n, f"{name} risk multiplier")
        _same_until(sc[name]["edge"], sf[name]["edge"], n, f"{name} edge")
        for k in E.DIRECTIONAL:
            _same_until(pc.pred[name][k], pf.pred[name][k], n, f"{name} EV from {k}")


# ---------------------------------------------------------------- panel construction helpers
def test_on_grid_and_no_tail_causal():
    idx = pd.bdate_range("2026-01-05", periods=20)
    s = pd.Series(np.arange(10.0), index=idx[[0, 1, 2, 4, 6, 8, 10, 12, 14, 16]])
    for f in (lambda q: DT.on_grid(q, idx, 3), lambda q: DT.on_grid_no_tail(q, idx, 0)):
        early = f(s.iloc[:5]); late = f(s)
        cutoff = s.index[4]
        pd.testing.assert_series_equal(early[:cutoff], late[:cutoff], check_names=False)


def test_basket_index_causal():
    idx = pd.bdate_range("2020-01-01", periods=300)
    rng = np.random.default_rng(3)
    px = [pd.Series(100 * np.exp(np.cumsum(rng.normal(0, 0.02, 300))), index=idx) for _ in range(3)]
    early = DT.basket_index([p.iloc[:200] for p in px], idx[:200])
    late = DT.basket_index(px, idx)
    pd.testing.assert_series_equal(early, late.iloc[:200], check_names=False)


def test_monthly_resample_causal_for_complete_months():
    idx = pd.bdate_range("2026-01-01", "2026-03-31")
    s = pd.Series(np.arange(len(idx), dtype=float), index=idx)
    early = DT.monthly(s[:"2026-02-28"]); late = DT.monthly(s)
    pd.testing.assert_series_equal(early, late[:"2026-02-01"])


def test_annual_values_causal():
    """Stage 2 V3: annual OECD EO values used to be interpolated toward next year's figure."""
    s = pd.Series([100.0, 112.0], index=pd.to_datetime(["2020-07-01", "2021-07-01"]))
    g = pd.date_range("2020-07-01", "2021-07-01", freq="MS")
    early = DT.step_on_grid(s.iloc[:1], g); late = DT.step_on_grid(s, g)
    pd.testing.assert_series_equal(early[:"2021-06-01"], late[:"2021-06-01"])


def test_release_lags_causal():
    """Stage 2 V1: a reference month's value appears only from its publication month."""
    idx = pd.date_range("2020-01-01", "2021-12-01", freq="MS")
    s = pd.Series(np.arange(24.0), index=idx)
    lag = DT.release_lag("TARGET2", "IT")
    early, late = DT.released(s[:"2020-12-01"], idx, lag, 2), DT.released(s, idx, lag, 2)
    pd.testing.assert_series_equal(early[:"2021-02-01"], late[:"2021-02-01"])
