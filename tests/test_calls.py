"""Call-record review (23 Dec 2026): financed carry, conviction labels, record-only calls, frozen
entries, monthly-data exits and expiry, stale marks, export consistency."""
import numpy as np
import pandas as pd
import pytest

from doomloop import book as BK
from doomloop import conviction as CV
from doomloop import indicators as I
from doomloop.data import Panel


# ---------------------------------------------------------------- P1 financed carry
def _p(**cols):
    return Panel(pd.DataFrame(cols, index=pd.date_range("2026-11-01", periods=1, freq="MS")))


def test_cross_currency_carry_nets_short_rates():
    P = _p(**{"UK 10Y": [5.10], "DE 10Y": [3.18], "POLICY UK": [4.00], "POLICY DE": [2.79],
              "US 10Y": [4.97], "POLICY US": [4.38], "IT 10Y": [4.40]})
    # (5.10-4.00) - (3.18-2.79) = 1.10 - 0.39 = 0.71% -> 71bp, not the 192bp yield spread
    assert I.INSTRUMENTS["UK-DE"].carry_bp(P)[0] == pytest.approx(71.0)
    # (4.97-4.38) - (3.18-2.79) = 0.20% -> 20bp
    assert I.INSTRUMENTS["US-DE"].carry_bp(P)[0] == pytest.approx(20.0)
    # same currency: funding cancels, carry = the spread (4.40-3.18 = 122bp)
    assert I.INSTRUMENTS["IT-DE"].carry_bp(P)[0] == pytest.approx(122.0)


# ---------------------------------------------------------------- P2 conviction labels
def _r(side_falls=True, carry=6.0, ev=-0.1):
    return {"model_side": "tightener" if side_falls else "widener", "falls_side": "tightener",
            "carry_eq_bp": carry, "ev_bp": ev}


def test_driver_and_label():
    assert CV.driver(_r(carry=6.0, ev=-0.1)) == "carry"
    assert CV.driver(_r(carry=0.5, ev=-4.0)) == "direction"
    assert CV.driver(_r(carry=2.0, ev=-2.0)) == "carry and direction"
    cv = {"tier": "High", "driver": "carry"}
    assert CV.label(cv, "No edge") == "High · carry-driven, no directional edge"
    assert CV.label(cv, "Strong") == "High · carry-driven"
    assert CV.label({"tier": "Noise", "driver": "carry"}, "No edge") == "Noise"


# ---------------------------------------------------------------- ledger fixture
@pytest.fixture
def ledger(tmp_path, monkeypatch):
    monkeypatch.setattr(BK, "BLOTTER", tmp_path / "trades.csv")
    monkeypatch.setattr(BK, "MARKS", tmp_path / "marks.csv")
    monkeypatch.setattr(BK, "CORRECTIONS", tmp_path / "corrections.csv")
    return tmp_path


def _res(n="FR-IT", level=31.3):
    i = I.INSTRUMENTS[n]
    return {n: {"level_bp": level, "carry_bp_yr": 0.0, "duration": i.duration, "sigma_bp": 20.0, "edge": 0.0,
                "model_side": i.rises_side, "falls_side": i.falls_side, "rises_side": i.rises_side, "asof": "2026-11",
                "carry_eq_bp": 0.0, "ev_bp": 0.0, "conviction": {"tier": "Noise", "pctl": 10.0}}}


def _fr_it(**kw):
    return {k: "" for k in BK.FIELDS} | {"id": "1", "instrument": "FR-IT", "side": "widener", "dv01": "5000",
                                          "entry_date": "2026-10-26", "entry_level_bp": "45.00", "basis_bp": "20.35",
                                          "target_bp": "75.00", "stop_bp": "20.00", "status": "open"} | kw


def _monthly(levels, start="2026-09-01"):
    d = pd.date_range(start, periods=len(levels), freq="MS").values.astype("datetime64[D]")
    return {"FR-IT": (d, np.array(levels, float))}


# ---------------------------------------------------------------- P6 monthly exits, expiry, stale marks
def test_monthly_trigger_dated_at_month_end(ledger):
    BK.save([_fr_it()])
    # November average -5 -> quote basis 15.35 < stop 20: the trigger is dated 30 Nov, not 1 Nov
    closed = BK.check_exits(_res(), _monthly([7.8, 21.0, -5.0]))
    assert closed[0]["exit_reason"] == "stop" and closed[0]["exit_date"] == "2026-11-30"


def test_expiry_closes_on_expiry_date_not_next_month(ledger):
    BK.save([_fr_it(stop_bp="", target_bp="", expires="2026-11-15")])
    # Oct avg 21 (mid 15 Oct), Nov avg 31.3 (mid 15 Nov): level on 15 Nov = 31.3 (+ basis 20.35)
    closed = BK.check_exits(_res(), _monthly([7.8, 21.0, 31.3, 40.0]))
    assert closed[0]["exit_reason"] == "expiry" and closed[0]["exit_date"] == "2026-11-15"
    assert float(closed[0]["exit_level_bp"]) == pytest.approx(31.3 + 20.35)


def test_old_monthly_mark_is_labelled_stale(ledger):
    BK.save([_fr_it()])
    b = BK.mark(_res(), _monthly([7.8, 21.0, 31.3]))
    o = b["open"][0]
    if (pd.Timestamp.today() - pd.Timestamp("2026-11-30")).days > BK.STALE_MARK_DAYS:
        assert o["stale"] and "not a current quote" in o["mark_source"]


def test_manual_mark_overrides_and_is_not_stale(ledger):
    BK.save([_fr_it()])
    BK.add_mark("1", 33.0, str(pd.Timestamp.today().date()))
    o = BK.mark(_res(), _monthly([7.8, 21.0, 31.3]))["open"][0]
    assert o["mark_source"] == "your mark" and o["level_now"] == 33.0 and not o["stale"]
    assert o["move_bp"] == pytest.approx(-12.0)        # widener: 45 -> 33 loses 12bp


# ---------------------------------------------------------------- P7 record-only calls, P8 export
def _two_s_thirty():
    return {k: "" for k in BK.FIELDS} | {"id": "3", "instrument": "US 2s30s", "side": "steepener", "dv01": "5000",
                                          "entry_date": "2026-11-06", "entry_level_bp": "75.00", "target_bp": "115.00",
                                          "stop_bp": "55.00", "exit_date": "2026-12-08", "exit_level_bp": "55.00",
                                          "realised_pnl": "-100000", "exit_reason": "stop", "status": "closed",
                                          "links": "https://marketpadvv.com/x.html; javascript:alert(1)", "notes": "note"}


def test_record_only_call_exports_without_crash(ledger):
    BK.save([_fr_it(), _two_s_thirty()])
    out = BK.marketpad_html(_res(), _monthly([7.8, 21.0, 31.3]))
    assert "US 2s30s steepener" in out and "-20.0bp incl. carry (spread -20.0, carry +0.0)" in out
    assert "marketpadvv.com" in out and "javascript" not in out          # only http(s) links
    pub = BK.to_public(BK.mark(_res(), _monthly([7.8, 21.0, 31.3])))
    c = pub["closed"][0]
    assert c["pnl_bp"] == -20.0 and c["move_bp"] == -20.0 and c["links"] == ["https://marketpadvv.com/x.html"]


def test_corrections_shown_in_export_and_feed(ledger):
    BK.save([_fr_it()])
    BK.CORRECTIONS.write_text("id,field,old,new,date,type,reason\n1,basis_bp,24.00,20.35,2026-12-15,correction,interpolation\n")
    out = BK.marketpad_html(_res(), _monthly([7.8, 21.0, 31.3]))
    assert "Correction 2026-12-15: basis_bp 24.00" in out
    pub = BK.to_public(BK.mark(_res(), _monthly([7.8, 21.0, 31.3])))
    assert pub["open"][0]["corrections"][0]["new"] == "20.35"


def test_close_freezes_carry_rate(ledger):
    BK.save([_fr_it()])
    r = _res(); r["FR-IT"]["carry_bp_yr"] = 31.3
    row = BK.close_trade(r, "1", 40.0, "2026-12-01")
    assert row["exit_carry_bp_yr"] == "31.30"


def test_unknown_instrument_is_a_clear_error():
    with pytest.raises(SystemExit, match="not a model instrument"):
        BK._sign("XX 5s7s", "steepener")
