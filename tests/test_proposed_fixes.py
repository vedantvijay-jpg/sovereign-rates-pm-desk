"""Tests for the output-changing fixes that are switched OFF in config.FIXES until approved.
Each test switches its fix on for the duration of the test only."""
import numpy as np
import pandas as pd
import pytest

from doomloop import config as C
from doomloop import data as DT
from doomloop import fairvalue as FV


@pytest.fixture
def fix(monkeypatch):
    def on(name):
        monkeypatch.setitem(C.FIXES, name, True)
    return on


def _basket(a_vals, b_vals=None):
    idx = pd.bdate_range("2026-01-05", periods=len(a_vals))
    a = pd.Series(a_vals, index=idx)
    b = pd.Series(b_vals if b_vals is not None else [50.0] * len(a_vals), index=idx)
    return DT.basket_index([a, b], idx)


# ---------------------------------------------------------------- P1 bank bad-print filter
def test_p1_spike_and_reversal_removed(fix):
    fix("bank_reversal_filter")
    out = _basket([100.0, 100.0, 154.0, 101.0, 101.0])           # ETE-style holiday print
    assert out.iloc[-1] / out.iloc[1] == pytest.approx(1.0)       # the whole round trip is dropped


def test_p1_multi_day_round_trip_removed(fix):
    fix("bank_reversal_filter")
    out = _basket([10.6, 10.6, 158.4, 158.4, 158.4, 10.6, 10.7])  # ETE Nov 2015 unadjusted reverse split
    assert out.iloc[-1] / out.iloc[1] == pytest.approx(1 + 0.5 * (10.7 / 10.6 - 1))


def test_p1_genuine_crash_kept(fix):
    fix("bank_reversal_filter")
    out = _basket([100.0, 100.0, 33.0, 34.0, 35.0])              # RBS 19 Jan 2009: -67%, not reversed
    assert out.iloc[2] / out.iloc[1] == pytest.approx(1 + 0.5 * (0.33 - 1))


def test_p1_non_positive_price_dropped(fix):
    fix("bank_reversal_filter")
    out = _basket([100.0, 100.0, -2.0, 100.0, 101.0])            # UCG.MI 2000: price below zero
    assert np.isfinite(out.iloc[-1]) and out.min() / out.iloc[1] > 0.95


def test_p1_off_by_default_keeps_old_behaviour():
    out = _basket([100.0, 100.0, 33.0, 34.0, 35.0])              # old mask drops the genuine -67%
    assert out.iloc[2] / out.iloc[1] == pytest.approx(1.0)


# ---------------------------------------------------------------- P2 lasso with a constant column
def test_p2_constant_column_gets_zero_not_nan(fix):
    rng = np.random.default_rng(0)
    X = np.column_stack([rng.normal(size=100), np.zeros(100)])   # second driver constant -> all-zero column
    X[:, 0] = (X[:, 0] - X[:, 0].mean()) / X[:, 0].std()
    y = 2 * X[:, 0]
    with np.errstate(invalid="ignore"):
        assert np.isnan(FV.lasso_cd(X, y, 0.1)).all()            # today: 0/0 -> NaN poisons every coefficient
    fix("lasso_zero_variance")
    w = FV.lasso_cd(X, y, 0.1)
    assert w[1] == 0.0 and w[0] == pytest.approx(1.9)            # soft threshold: 2 - 0.1


# ---------------------------------------------------------------- P3 annual values held flat
def test_p3_step_is_causal():
    s = pd.Series([100.0, 112.0], index=pd.to_datetime(["2020-07-01", "2021-07-01"]))
    g = pd.date_range("2020-05-01", "2021-09-01", freq="MS")
    early, late = DT.step_on_grid(s.iloc[:1], g), DT.step_on_grid(s, g)
    assert np.isnan(late.loc["2020-05-01"])
    assert late.loc["2021-01-01"] == early.loc["2021-01-01"] == 100.0   # 2021 figure not used before Jul 2021
    assert late.loc["2021-07-01"] == 112.0


# ---------------------------------------------------------------- P4 publication lags
def test_p4_released_shifts_and_keeps_total_reach(fix):
    fix("release_lags")
    idx = pd.date_range("2026-01-01", "2026-12-01", freq="MS")
    s = pd.Series([1.0, 2.0], index=pd.to_datetime(["2026-09-01", "2026-10-01"]))   # TARGET2 Sep, Oct
    lag = DT.release_lag("TARGET2", "IT")
    assert lag == 2
    out = DT.released(s, idx, lag, 2)
    assert np.isnan(out.loc["2026-10-01"])          # September's value is not usable in September's row
    assert out.loc["2026-11-01"] == 1.0 and out.loc["2026-12-01"] == 2.0   # published ~7 weeks later


def test_p4_off_by_default():
    assert DT.release_lag("UNEMP", "UK") == 0
