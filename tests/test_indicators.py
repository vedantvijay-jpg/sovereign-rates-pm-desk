"""Indicator and helper values checked against small hand-calculated examples.

Each expected number is worked out in the comment next to it, so you can redo it on paper.
"""
import math

import numpy as np
import pandas as pd
import pytest

from doomloop import analytics as A
from doomloop import conviction as CV
from doomloop import data as DT
from doomloop import ev as E
from doomloop import fairvalue as FV
from doomloop import indicators as I
from doomloop.data import Panel

nan = np.nan


# ---------------------------------------------------------------- rolling building blocks
def test_rolling_mean_std_trailing_only():
    x = np.array([1.0, 2, 3, 4, 5])
    # window 3: means of (1,2,3)=2, (2,3,4)=3, (3,4,5)=4; first two rows have < 3 points
    np.testing.assert_allclose(A.rolling(x, 3, "mean"), [nan, nan, 2, 3, 4])
    # sample std (ddof=1) of three consecutive integers = sqrt(((-1)^2+0+1^2)/2) = 1
    np.testing.assert_allclose(A.rolling(x, 3, "std"), [nan, nan, 1, 1, 1])


def test_rolling_min_periods_and_nan():
    x = np.array([1.0, nan, 3, 5])
    # w=3, min 2: row1 has only {1} -> NaN; row2 {1,3} -> 2; row3 {3,5} (nan skipped) -> 4
    np.testing.assert_allclose(A.rolling(x, 3, "mean", 2), [nan, nan, 2, 4])


def test_zscore_hand_example():
    x = np.array([100.0, 104, 98, 110, 120, 115])
    # t=2: window (100,104,98): mean 100.667, sd = sqrt((0.444+11.111+7.111)/2) = 3.055
    #      z = (98 - 100.667)/3.055 = -0.873
    # t=3: window (100,104,98,110): mean 103, sd = sqrt((9+1+25+49)/3) = 5.292, z = 7/5.292 = 1.323
    z = A.zscore(x, 4, 3)
    np.testing.assert_allclose(z, [nan, nan, -0.8729, 1.3229, 1.2792, 0.4508], atol=1e-4)


def test_diff():
    np.testing.assert_allclose(A.diff(np.array([1.0, 4, 9, 16]), 2), [nan, nan, 8, 12])


def test_rolling_corr_perfect():
    x = np.arange(10.0); y = 3 * x + 1
    r = A.rolling_corr(x, y, 5)
    assert np.isnan(r[:4]).all() and np.allclose(r[4:], 1.0)
    np.testing.assert_allclose(A.rolling_beta(y, x, 5)[4:], 3.0)


def test_expanding_z_population_sd():
    v = np.array([1.0, 2, 3, 4])
    # t=3: mean 2.5, population sd sqrt(((1.5)^2+(0.5)^2)*2/4) = 1.118 -> z = 1.5/1.118 = 1.342
    z = E.expanding_z(v, min_obs=4)
    assert np.isnan(z[:3]).all()
    assert z[3] == pytest.approx(1.5 / math.sqrt(1.25), abs=1e-9)


def test_forward_change():
    np.testing.assert_allclose(E.forward_change(np.array([10.0, 12, 11, 15, 20]), 3), [5, 8, nan, nan, nan])


# ---------------------------------------------------------------- indicator formulas
def _panel(**cols):
    n = len(next(iter(cols.values())))
    idx = pd.date_range("2000-01-01", periods=n, freq="MS")
    return Panel(pd.DataFrame(cols, index=idx))


def test_carry_spread_and_outright():
    P = _panel(**{"IT 10Y": [4.0, 4.5], "DE 10Y": [2.5, 2.6], "UK 10Y": [4.5, 4.4], "POLICY UK": [4.0, 4.25]})
    # spread carry = the spread itself: (4.0-2.5)*100 = 150bp, (4.5-2.6)*100 = 190bp
    np.testing.assert_allclose(I.INSTRUMENTS["IT-DE"].carry_bp(P), [150, 190])
    # outright carry = 10Y minus policy: (4.5-4.0)*100 = 50bp, (4.4-4.25)*100 = 15bp
    np.testing.assert_allclose(I.INSTRUMENTS["UK 10Y"].carry_bp(P), [50, 15])


def test_log_vs_mean():
    v = np.full(30, 100.0); v[-1] = 110.0
    # trailing mean of log over 30 points (min 24): 29*ln100 + ln110, over 30
    # value = ln110 - that = (29/30) * ln(1.1) = 0.09213
    assert I._log_vs_mean(v)[-1] == pytest.approx(29 / 30 * math.log(1.1), abs=1e-12)
    assert np.isnan(I._log_vs_mean(v)[22])   # fewer than 24 points


def test_trend_value_policy_mom_on_build(synth_full):
    P = Panel(synth_full)
    mon = A.monitor_all(P)
    d = I.build(P, I.INSTRUMENTS["UK 10Y"], mon)
    x = 100 * P["UK 10Y"]
    t = 200
    vol = np.std(np.diff(x)[t - 12:t], ddof=1)           # 12 monthly changes ending at t
    assert d["vol"][t] == pytest.approx(vol)
    assert d["trend"][t] == pytest.approx((x[t] - x[t - 6]) / (vol * math.sqrt(6)))
    w = x[t - 35:t + 1]
    assert d["value"][t] == pytest.approx((x[t] - w.mean()) / w.std(ddof=1))
    pol = P["POLICY UK"]
    assert d["policy_mom"][t] == pytest.approx(100 * (pol[t] - pol[t - 6]))


def test_target2_sign_and_units(synth_full):
    P = Panel(synth_full)
    mon = A.monitor_all(P)
    t2 = P["TARGET2 IT"]
    d = I.build(P, I.INSTRUMENTS["IT-DE"], mon)
    # IT liabilities rising (TARGET2 balance falling) = capital flight = positive signal; EUR mn -> EUR bn
    assert d["target2"][300] == pytest.approx(-(t2[300] - t2[288]) / 1e3)


def test_doom_score_formula():
    # joint = sqrt(max(z_sov,0)*max(bsi,0)); score = joint * max(0.5 + rho, 0)
    z_sov, bsi, rho = 1.44, 1.0, 0.3
    assert math.sqrt(z_sov * bsi) * (0.5 + rho) == pytest.approx(0.96)
    assert A.regime(0.96) == "Alert" and A.regime(0.2) == "Calm" and A.regime(1.0) == "Doom loop"
    assert A.regime(nan) == "n/a"


def test_conviction_tiers():
    assert [CV.tier(p) for p in (95, 85, 65, 10, nan)] == ["High", "Medium", "Low", "Noise", "n/a"]


# ---------------------------------------------------------------- data helpers
def test_monthly_resample_labels_month_start():
    d = pd.Series([1.0, 2.0, 3.0, 10.0], index=pd.to_datetime(["2026-01-05", "2026-01-20", "2026-01-30", "2026-02-02"]))
    m = DT.monthly(d)
    assert list(m.index) == [pd.Timestamp("2026-01-01"), pd.Timestamp("2026-02-01")]
    assert m.iloc[0] == pytest.approx(2.0)            # (1+2+3)/3, stamped 1 Jan (see Stage 2 V1)
    assert DT.monthly(d, "last").iloc[0] == 3.0


def test_realised_vol_monthly():
    lvl = pd.Series([100.0, 101.0, 99.99], index=pd.to_datetime(["2026-01-05", "2026-01-06", "2026-01-07"]))
    r1, r2 = math.log(1.01), math.log(0.99)
    expect = math.sqrt((r1 ** 2 + r2 ** 2) / 2 * 252)   # = 0.15875
    assert DT.realised_vol_monthly(lvl).iloc[0] == pytest.approx(expect)


def test_basket_index_equal_weight():
    idx = pd.bdate_range("2026-01-05", periods=3)
    a = pd.Series([10.0, 11.0, 12.1], index=idx)       # +10%, +10%
    b = pd.Series([20.0, 19.0, 19.0], index=idx)       # -5%, 0%
    # average daily returns +2.5%, +5% -> 102.5, 107.625. The index starts on the first day with a
    # RETURN (day 1 has none), so day 0 is NaN; only ratios of the index are used downstream.
    np.testing.assert_allclose(DT.basket_index([a, b], idx), [nan, 102.5, 107.625])


def test_interp_on_grid_inside_and_flat_tail():
    s = pd.Series([100.0, 112.0], index=pd.to_datetime(["2020-07-01", "2021-07-01"]))
    g = pd.date_range("2020-05-01", "2021-09-01", freq="MS")
    out = DT.interp_on_grid(s, g)
    assert np.isnan(out.loc["2020-05-01"])
    # 1 Jan 2021 is 184 of 365 days from 1 Jul 2020 -> 100 + 12*184/365 = 106.05
    assert out.loc["2021-01-01"] == pytest.approx(100 + 12 * 184 / 365)
    assert out.loc["2021-09-01"] == 112.0               # held flat after the last point


def test_on_grid_ffill_limit():
    idx = pd.bdate_range("2026-01-05", periods=6)
    s = pd.Series([1.0], index=idx[:1])
    out = DT.on_grid(s, idx, 3)
    assert out.iloc[:4].tolist() == [1.0] * 4 and out.iloc[4:].isna().all()   # carried 3 days, no more


# ---------------------------------------------------------------- fair-value estimators
def test_lasso_zero_penalty_is_ols_and_large_penalty_is_zero():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(200, 3)); X = (X - X.mean(0)) / X.std(0)
    y = X @ np.array([2.0, 0.0, -1.0]) + rng.normal(0, 0.1, 200); y -= y.mean()
    ols, *_ = np.linalg.lstsq(X, y, rcond=None)
    np.testing.assert_allclose(FV.lasso_cd(X, y, 0.0, iters=2000, tol=1e-12), ols, atol=1e-6)
    lam_max = np.max(np.abs(X.T @ y)) / len(y)        # smallest penalty that zeroes everything
    np.testing.assert_allclose(FV.lasso_cd(X, y, lam_max * 1.01), 0.0)


def test_lasso_soft_threshold_one_variable():
    # one standardised regressor: w = sign(c) * max(|c| - lam, 0), c = x'y/n
    x = np.array([[-1.0], [1.0]]); y = np.array([-3.0, 3.0])   # c = 3, G = 1
    assert FV.lasso_cd(x, y, 1.0)[0] == pytest.approx(2.0)


def test_ar1_coefficient():
    rng = np.random.default_rng(1)
    e = np.zeros(5000)
    for t in range(1, len(e)):
        e[t] = 0.8 * e[t - 1] + rng.normal()
    assert FV._ar1(e) == pytest.approx(0.8, abs=0.02)
    assert np.isnan(FV._ar1(np.arange(10.0)))           # fewer than 24 points
