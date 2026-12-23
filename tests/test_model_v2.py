"""Model changes approved 23 Dec 2026: summed composite (2), direction/carry scores (1),
'not validated' tier flag (3), France TEC 10 tail (4), 1-month view (6)."""
import numpy as np
import pandas as pd
import pytest

from doomloop import conviction as CV
from doomloop import data as DT
from doomloop import ev as E
from doomloop import analytics as A
from doomloop import indicators as I
from doomloop.data import Panel


def test_validated_flag():
    cal = {"table_holdout": [{"tier": "High", "n": 51, "avg_pnl_sigma": -0.15},
                             {"tier": "Medium", "n": 188, "avg_pnl_sigma": 0.15},
                             {"tier": "Low", "n": 5, "avg_pnl_sigma": 0.3}]}
    assert CV.validated("High", cal) is False
    assert CV.validated("Medium", cal) is True
    assert CV.validated("Low", cal) is None          # too few holdout signals to say


@pytest.fixture(scope="module")
def model(synth_full):
    P = Panel(synth_full)
    ind = {k: I.build(P, inst, A.monitor_all(P)) for k, inst in I.INSTRUMENTS.items()}
    ind = {k: {**d, "fv_lasso": d["value"], "fv_factor": d["macro_fv"]} for k, d in ind.items()}
    return ind, E.PooledModel.fit(ind), P.dates


def test_composite_is_sum_of_positive_ic_forecasts(model):
    ind, pm, _ = model
    n = "IT-DE"; t = len(pm.comp[n]) - 5
    s = sum(pm.pred[n][k][t] for k in E.DIRECTIONAL
            if np.nan_to_num(pm.weight[k][t]) > 0 and not np.isnan(pm.pred[n][k][t]))
    assert pm.comp[n][t] == pytest.approx(s)


def test_direction_plus_carry_equals_edge_and_1m_view(model):
    ind, pm, dates = model
    res, meta = E.analyse_all(ind, dates)
    for r in res.values():
        assert r["edge_direction"] + r["edge_carry"] == pytest.approx(r["edge"])
        assert 0 <= r["direction_pctl"] <= 100 and 0 <= r["carry_pctl"] <= 100
        assert "validated" in r["conviction"]
        v = r["view_1m"]
        assert v["available"] in (True, False)
        if v["available"]:
            assert v["side"] in (I.INSTRUMENTS[r["name"]].falls_side, I.INSTRUMENTS[r["name"]].rises_side)


def test_france_tec10_tail_is_basis_adjusted(monkeypatch):
    m = pd.date_range("2025-01-01", "2026-11-01", freq="MS")
    ecb = pd.Series(np.linspace(3.5, 4.8, len(m)), index=m, name="FR 10Y")
    days = pd.bdate_range("2025-01-01", "2026-12-17")
    tec = pd.Series(np.interp(np.arange(len(days)), np.linspace(0, len(days) - 1, len(m)), ecb.values), index=days)
    out, gap = DT.splice_tail(ecb, DT.monthly(tec).reindex(m.union([pd.Timestamp("2026-12-01")])))
    assert abs(gap) < 0.05                                   # TEC 10 averages sit on the ECB series
    assert not np.isnan(out.loc["2026-12-01"])               # December now has a level


def test_overlap_share():
    r = {"ev_bp": 10.0, "indicators": [
        {"key": "value", "role": "direction", "weight": 0.1, "ev_bp": 4.0},
        {"key": "trend", "role": "direction", "weight": 0.1, "ev_bp": 4.0},
        {"key": "target2", "role": "direction", "weight": 0.1, "ev_bp": 2.0},
        {"key": "policy_pricing", "role": "direction", "weight": 0.1, "ev_bp": -1.0},   # opposite sign: ignored
        {"key": "vix", "role": "direction", "weight": 0.0, "ev_bp": 3.0}]}              # not in the sum: ignored
    assert E._overlap_share(r) == pytest.approx(0.8)


def test_bond_vol_is_directional_and_listed_once():
    assert "bond_vol" in I.DIRECTIONAL and I.INDICATORS.count("bond_vol") == 1


def test_tier_percentile_uses_rolling_window(monkeypatch):
    from doomloop import config as C
    monkeypatch.setattr(C, "TIER_WINDOW_MONTHS", 12)
    monkeypatch.setattr(CV, "MIN_HISTORY", 5)
    dates = pd.date_range("2000-01-01", periods=40, freq="MS").values.astype("datetime64[D]")
    e = np.r_[np.full(20, 5.0), np.full(20, 1.0)]          # huge edges early, small ones later
    series = {"IT-DE": {"edge": e, "pnl": np.zeros(40)}}
    cal = CV.calibrate(series, dates)
    # by month 39 the early 5.0s are out of the 12-month window, so a 1.0 is no longer "small"
    assert len(cal["sorted_abs_edge"]) <= 13 and cal["sorted_abs_edge"].max() == 1.0
