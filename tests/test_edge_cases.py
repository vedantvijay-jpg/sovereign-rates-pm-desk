"""Edge cases: empty data, gaps, duplicate dates, all-NaN columns, stock splits, bad downloads."""
import json
import logging
import os
import time

import numpy as np
import pandas as pd
import pytest

from doomloop import analytics as A
from doomloop import data as DT
from doomloop import indicators as I
from doomloop import validate as V
from doomloop.data import Panel
from doomloop.validate import DataError


# ---------------------------------------------------------------- _clean: the gate every parser goes through
def test_clean_sorts_dedupes_and_coerces(caplog):
    s = pd.Series(["3.0", "x", "1.0", "2.0", "2.5"],
                  index=pd.to_datetime(["2026-01-03", "2026-01-04", "2026-01-01", "2026-01-02", "2026-01-02"]))
    with caplog.at_level(logging.WARNING):
        out = DT._clean(s, "t")
    assert list(out.index) == list(pd.to_datetime(["2026-01-01", "2026-01-02", "2026-01-03"]))
    assert out.loc["2026-01-02"] == 2.5          # duplicate date: last value kept ...
    assert "duplicate" in caplog.text            # ... and it is logged, not silent
    assert out.dtype == np.float64 and "2026-01-04" not in out.index.strftime("%Y-%m-%d")


def test_clean_normalises_intraday_stamps_then_dedupes():
    s = pd.Series([1.0, 2.0], index=pd.to_datetime(["2026-01-02 09:00", "2026-01-02 15:30"]))
    out = DT._clean(s, "t")
    assert len(out) == 1 and out.iloc[0] == 2.0


@pytest.mark.parametrize("vals", [[], [np.nan, np.nan], ["n/a", "-"]])
def test_clean_empty_fails_loudly(vals):
    s = pd.Series(vals, index=pd.date_range("2026-01-01", periods=len(vals)), dtype=object)
    with pytest.raises(DataError, match="empty"):
        DT._clean(s, "t")
    assert DT._clean(s, "t", allow_empty=True).empty


# ---------------------------------------------------------------- validation of panels
def _df(n=5, **kw):
    return pd.DataFrame({"a": np.arange(n, dtype=float), **kw}, index=pd.date_range("2026-01-01", periods=n, freq="MS"))


def test_check_panel_rejects_structural_problems():
    df = _df()
    V.check_panel(df, "ok", ["a"], freq="MS")
    with pytest.raises(DataError, match="missing expected"):
        V.check_panel(df, "x", ["a", "b"])
    with pytest.raises(DataError, match="duplicate dates"):
        V.check_panel(df.iloc[[0, 1, 1, 2]], "x")
    with pytest.raises(DataError, match="not sorted"):
        V.check_panel(df.iloc[::-1], "x")
    with pytest.raises(DataError, match="timezone-aware"):
        V.check_panel(df.tz_localize("UTC"), "x")
    with pytest.raises(DataError, match="gaps"):
        V.check_panel(df.drop(df.index[2]), "x", freq="MS")
    with pytest.raises(DataError, match="empty"):
        V.check_panel(df.iloc[:0, :0], "x")
    with pytest.raises(DataError, match="non-float"):
        V.check_panel(df.assign(b=["q"] * 5), "x")


def test_check_panel_warns_on_all_nan_column(caplog):
    with caplog.at_level(logging.WARNING):
        V.check_panel(_df(b=np.nan), "x")
    assert "all-NaN" in caplog.text and "b" in caplog.text


def test_staleness_warning(caplog):
    idx = pd.bdate_range("2026-11-02", "2026-12-04")
    df = pd.DataFrame({"US 10Y": 4.0, "UK 10Y": 4.5}, index=idx)
    df.loc["2026-11-27":, "UK 10Y"] = np.nan
    with caplog.at_level(logging.WARNING):
        stale = V.check_daily_fresh(df, ["US 10Y", "UK 10Y"], pd.Timestamp("2026-12-07"), 4)
    assert len(stale) == 1 and stale[0].startswith("UK 10Y")      # 6 business days old
    assert "older than" in caplog.text


# ---------------------------------------------------------------- downloads: retries, stale cache, junk
@pytest.fixture
def raw(tmp_path, monkeypatch):
    monkeypatch.setattr(DT, "RAW", tmp_path)
    monkeypatch.setattr(DT.time, "sleep", lambda s: None)
    return tmp_path


def _age(f, days):
    t = time.time() - days * 86400
    os.utime(f, (t, t))


def test_get_retries_then_succeeds(raw, monkeypatch):
    calls = []
    def flaky(url):
        calls.append(url)
        if len(calls) < 3: raise ConnectionError("reset")
        return "DATE,X\n01 Jan 2026,1\n"
    monkeypatch.setattr(DT, "_download", flaky)
    assert DT._get("http://x/1").startswith("DATE") and len(calls) == 3


def test_get_rejects_html_and_empty(raw, monkeypatch):
    for body in ("<!DOCTYPE html><html>blocked</html>", "   "):
        monkeypatch.setattr(DT, "_download", lambda url, b=body: b)
        with pytest.raises(DataError):
            DT._get("http://x/" + str(len(body)))


def test_stale_cache_used_only_within_limit(raw, monkeypatch, caplog):
    url = "http://x/stale"
    f = DT._cache_file(url, ".txt"); f.write_text("cached")
    monkeypatch.setattr(DT, "_download", lambda u: (_ for _ in ()).throw(ConnectionError("down")))
    _age(f, 2)
    with caplog.at_level(logging.WARNING):
        assert DT._get(url) == "cached"
    assert "STALE cache" in caplog.text
    _age(f, 30)
    with pytest.raises(DataError, match="days old"):
        DT._get(url)


def test_yahoo_error_and_local_dates(monkeypatch):
    monkeypatch.setattr(DT, "_get", lambda url: json.dumps({"chart": {"result": None, "error": {"code": "Not Found"}}}))
    with pytest.raises(DataError, match="Not Found"):
        DT.yahoo("NOPE")
    monkeypatch.setattr(DT, "_get", lambda url: _yahoo_body([10.0, 11.0], [10.0, 11.0]))
    s = DT.yahoo("OK")
    assert list(s) == [10.0, 11.0]
    assert list(s.index) == [pd.Timestamp("2026-01-05"), pd.Timestamp("2026-01-06")]   # UTC + offset -> local dates


def test_pmap_records_failures():
    DT.FAILED.clear()
    out = DT._pmap(lambda v: 1 / v, {"ok": 1, "bad": 0})
    assert out["ok"] == 1 and out["bad"] is None and "bad" in DT.FAILED


# ---------------------------------------------------------------- gaps, all-NaN, empty inputs to the models
def test_basket_index_no_prices_is_nan_not_crash():
    idx = pd.bdate_range("2026-01-05", periods=3)
    assert DT.basket_index([None, None], idx).isna().all()


def test_splice_tail_empty_monthly_source():
    m = pd.Series(np.nan, index=pd.date_range("2026-01-01", periods=3, freq="MS"), name="DE 10Y")
    d = pd.Series([2.0, 2.1, 2.2], index=m.index)
    out, gap = DT.splice_tail(m, d)
    assert gap == 0.0 and out.tolist() == [2.0, 2.1, 2.2]


def test_rolling_all_nan_and_short_input():
    assert np.isnan(A.rolling(np.full(10, np.nan), 3, "std")).all()
    assert np.isnan(A.zscore(np.array([1.0, 2.0]), 36, 18)).all()      # shorter than min_periods


def test_indicators_survive_all_nan_column_and_gaps(synth_full):
    df = synth_full.copy()
    df["EPU IT"] = np.nan                                   # source down
    df.loc["2005-01-01":"2005-06-01", "IT 10Y"] = np.nan    # 6-month gap in a yield
    P = Panel(df)
    d = I.build(P, I.INSTRUMENTS["IT-DE"], A.monitor_all(P))
    assert np.isnan(d["epu"]).all()                         # missing input -> missing indicator, not 0
    assert np.isnan(d["x"][P.dates == np.datetime64("2005-03-01")]).all()
    assert np.isfinite(d["value"][-1]) and np.isfinite(d["trend"][-1])   # recovers after the gap


# ---------------------------------------------------------------- stock splits
def _yahoo_body(close, adj):
    ind = {"quote": [{"close": close}]}
    if adj is not None:
        ind["adjclose"] = [{"adjclose": adj}]
    ts = [1767610800 + 86400 * i for i in range(len(close))]
    return json.dumps({"chart": {"result": [{"timestamp": ts, "meta": {"gmtoffset": -18000}, "indicators": ind}]}})


def test_split_handled_by_adjusted_close(monkeypatch):
    raw = [100.0, 102.0, 51.0, 52.0]             # 2-for-1 split on day 3: raw close halves
    adj = [50.0, 51.0, 51.0, 52.0]               # adjusted history: no jump
    monkeypatch.setattr(DT, "_get", lambda url: _yahoo_body(raw, adj))
    s = DT.yahoo("SPLIT")
    assert s.pct_change().abs().max() < 0.03


def test_unadjusted_prices_refused(monkeypatch):
    """Without an adjusted close a split would look like a -50% crash, so the ticker is refused
    (logged, recorded as a failed source) rather than silently used."""
    monkeypatch.setattr(DT, "_get", lambda url: _yahoo_body([100.0, 102.0, 51.0], None))
    with pytest.raises(DataError, match="adjusted"):
        DT.yahoo("RAW")


def test_bad_print_spike_and_reversal_leaves_no_trace():
    idx = pd.bdate_range("2026-01-05", periods=5)
    a = pd.Series([100.0, 100.0, 154.0, 101.0, 101.0], index=idx)   # Stage 2 B1 (ETE.AT holiday prints)
    b = pd.Series(np.linspace(50, 51.5, 5), index=idx)
    out = DT.basket_index([a, b], idx)
    # true moves: A +1% overall, B +3% overall -> the basket ends a few % up, not ~17% down
    assert abs(out.iloc[-1] / out.iloc[1] - 1) < 0.05
