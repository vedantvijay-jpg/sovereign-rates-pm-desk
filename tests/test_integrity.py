"""Regression tests for the data/marking errors found in production, plus core blotter logic.
Run: python -m pytest -q tests"""
import numpy as np
import pandas as pd
import pytest

from doomloop import book as BK
from doomloop import data as DT


# ---------------------------------------------------------------- data alignment
def test_no_fill_past_last_real_close():
    """Error #1: a late-publishing yield (BoE) was carried forward and paired with a fresh one."""
    idx = pd.bdate_range("2026-12-07", "2026-12-14")
    uk = pd.Series([5.13, 5.11, 5.12, 5.09, 5.02], index=idx[:5])       # BoE: last obs 11 Dec
    out = DT.on_grid_no_tail(uk, idx, 0)
    assert out.loc["2026-12-11"] == 5.02
    assert np.isnan(out.loc["2026-12-14"])                                 # never carried to 14 Dec


def test_no_holiday_fill():
    """Audit finding: a holiday in one market must not borrow the previous close."""
    idx = pd.bdate_range("2026-12-21", "2026-12-28")
    s = pd.Series([3.1, 3.2, 3.3], index=[idx[0], idx[1], idx[-1]])        # closed 23-25 Dec
    out = DT.on_grid_no_tail(s, idx, 0)
    assert out.isna().sum() == len(idx) - 3


def test_splice_adjusts_for_source_gap():
    """Audit finding: ECB vs Bundesbank German 10Y differ by a basket gap; the join must remove it."""
    m = pd.date_range("2025-01-01", "2026-11-01", freq="MS")
    ecb = pd.Series(np.linspace(2.5, 3.3, len(m)), index=m)
    buba = (ecb + 0.08).reindex(pd.date_range("2025-01-01", "2026-12-01", freq="MS"))
    buba.iloc[-1] = 3.30                                                    # December, Bundesbank basis
    out, gap = DT.splice_tail(ecb, buba)
    assert gap == pytest.approx(-0.08)
    assert out.loc["2026-12-01"] == pytest.approx(3.22)                    # put on the ECB basis


# ---------------------------------------------------------------- marking
def _paths_monthly():
    d = np.array(["2026-09-01", "2026-10-01", "2026-11-01"], dtype="datetime64[D]")
    return {"FR-IT": (d, np.array([7.8, 21.0, 31.3]))}


def test_monthly_average_is_not_a_point_price():
    """Error #2: a 26 Oct quote was compared with October's average while the spread trended."""
    t, v = BK.model_point_at(_paths_monthly(), "FR-IT", "2026-10-26")
    assert v == pytest.approx(21.0 + (31.3 - 21.0) * 11 / 31, abs=0.01)     # interpolated mid-Oct -> mid-Nov
    assert v != pytest.approx(21.0)


def test_no_extrapolation_past_latest_month():
    t, v = BK.model_point_at(_paths_monthly(), "FR-IT", "2026-12-15")
    assert v == pytest.approx(31.3)


def test_entry_at_close_resolves_only_on_exact_real_close():
    rows = [{"status": "open", "entry_level_bp": "", "entry_rule": "close", "instrument": "UK-DE",
             "entry_date": "2026-12-14", "basis_bp": ""}]
    d = np.array(["2026-12-10", "2026-12-11"], dtype="datetime64[D]")
    assert not BK.resolve_entries(rows, {"UK-DE": (d, np.array([185.4, 182.0]))})   # 14 Dec not published
    d2 = np.append(d, np.datetime64("2026-12-14"))
    assert BK.resolve_entries(rows, {"UK-DE": (d2, np.array([185.4, 182.0, 183.6]))})
    assert rows[0]["entry_level_bp"] == "183.60"


# ---------------------------------------------------------------- blotter exits and P&L sign
@pytest.fixture
def ledger(tmp_path, monkeypatch):
    monkeypatch.setattr(BK, "BLOTTER", tmp_path / "trades.csv")
    monkeypatch.setattr(BK, "MARKS", tmp_path / "marks.csv")
    return tmp_path


def _res(n, level=100.0):
    from doomloop.indicators import INSTRUMENTS
    i = INSTRUMENTS[n]
    return {n: {"level_bp": level, "carry_bp_yr": 0.0, "duration": i.duration, "sigma_bp": 20.0, "edge": 0.3,
                "model_side": i.falls_side, "falls_side": i.falls_side, "rises_side": i.rises_side, "asof": "2026-12",
                "carry_eq_bp": 0.0, "ev_bp": 0.0, "conviction": {"tier": "High", "pctl": 95.0}}}


def _row(side, target="", stop="", expires=""):
    return {k: "" for k in BK.FIELDS} | {"id": "1", "instrument": "UK-DE", "side": side, "dv01": "1000",
                                          "entry_date": "2026-12-01", "entry_level_bp": "100.00", "basis_bp": "0",
                                          "target_bp": target, "stop_bp": stop, "expires": expires, "status": "open"}


def _path(levels):
    d = np.arange(np.datetime64("2026-12-02"), np.datetime64("2026-12-02") + np.timedelta64(len(levels), "D"))
    return {"UK-DE": (d, np.array(levels, float))}


def test_target_fills_at_target(ledger):
    BK.save([_row("tightener", target="90", stop="110")])
    closed = BK.check_exits(_res("UK-DE"), _path([98, 95, 88, 85]))
    assert closed[0]["exit_reason"] == "target" and float(closed[0]["exit_level_bp"]) == 90


def test_stop_fills_at_observed_gap_level(ledger):
    BK.save([_row("tightener", target="90", stop="110")])
    closed = BK.check_exits(_res("UK-DE"), _path([104, 113]))
    assert closed[0]["exit_reason"] == "stop" and float(closed[0]["exit_level_bp"]) == 113
    assert float(closed[0]["realised_pnl"]) == pytest.approx(-13 * 1000)    # tightener loses as spread widens


def test_expiry(ledger):
    BK.save([_row("widener", expires="2026-12-04")])
    closed = BK.check_exits(_res("UK-DE"), _path([101, 102, 103, 104]))
    assert closed[0]["exit_reason"] == "expiry" and closed[0]["exit_date"] == "2026-12-04"
    assert float(closed[0]["realised_pnl"]) > 0                             # widener gains as spread rises
