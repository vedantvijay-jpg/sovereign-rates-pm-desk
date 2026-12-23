"""Automatic FR-IT marks: they move the mark, never close a call, raise an alert at a stop or
target, keep their source, and never overwrite an existing mark. Plus the strict Radiocor parser."""
import numpy as np
import pandas as pd
import pytest

from doomloop import book as BK
from doomloop import frit_quotes as Q
from doomloop import indicators as I


@pytest.fixture
def ledger(tmp_path, monkeypatch):
    monkeypatch.setattr(BK, "BLOTTER", tmp_path / "trades.csv")
    monkeypatch.setattr(BK, "MARKS", tmp_path / "marks.csv")
    monkeypatch.setattr(BK, "CORRECTIONS", tmp_path / "corrections.csv")
    return tmp_path


def _res():
    i = I.INSTRUMENTS["FR-IT"]
    return {"FR-IT": {"level_bp": 31.3, "carry_bp_yr": 0.0, "duration": i.duration, "sigma_bp": 20.0, "edge": 0.0,
                      "model_side": "widener", "falls_side": i.falls_side, "rises_side": i.rises_side, "asof": "2026-11",
                      "carry_eq_bp": 0.0, "ev_bp": 0.0, "conviction": {"tier": "Noise", "pctl": 10.0}}}


def _paths():
    d = pd.date_range("2026-09-01", periods=3, freq="MS").values.astype("datetime64[D]")
    return {"FR-IT": (d, np.array([7.8, 21.0, 31.3]))}


def _row():
    return {k: "" for k in BK.FIELDS} | {"id": "1", "instrument": "FR-IT", "side": "widener", "dv01": "5000",
                                          "entry_date": "2026-10-26", "entry_level_bp": "45.00", "basis_bp": "20.35",
                                          "target_bp": "75.00", "stop_bp": "20.00", "status": "open"}


def test_auto_mark_through_stop_alerts_but_does_not_close(ledger):
    BK.save([_row()])
    BK.add_mark("1", 18.0, "2026-12-28", source="TEC 10 / Radiocor", auto=True)
    assert BK.check_exits(_res(), _paths()) == []                  # nothing closed
    b = BK.mark(_res(), _paths())
    o = b["open"][0]
    assert o["status"] == "open" and o["mark_source"] == "auto mark" and o["level_now"] == 18.0
    assert len(b["alerts"]) == 1 and "through the stop 20" in b["alerts"][0]


def test_manual_mark_through_stop_still_closes(ledger):
    BK.save([_row()])
    BK.add_mark("1", 18.0, "2026-12-28")
    closed = BK.check_exits(_res(), _paths())
    assert closed and closed[0]["exit_reason"] == "stop"


def test_old_marks_file_gets_new_columns_values_untouched(ledger):
    BK.MARKS.write_text("id,date,level_bp\n1,2026-12-22,33.00\n")
    BK.add_mark("1", 34.5, "2026-12-23", source="src", auto=True)
    lines = BK.MARKS.read_text().splitlines()
    assert lines == ["id,date,level_bp,source,auto", "1,2026-12-22,33.00,,", "1,2026-12-23,34.50,src,1"]
    m = BK.load_marks()["1"]
    assert (m[0][1], m[0][2]) == (33.0, False) and (m[1][1], m[1][2], m[1][3]) == (34.5, True, "src")


def test_never_overwrites_a_mark_for_the_same_day(ledger):
    BK.add_mark("1", 33.0, "2026-12-22")
    with pytest.raises(SystemExit, match="already has a mark"):
        BK.add_mark("1", 34.0, "2026-12-22", auto=True)


def test_feed_carries_mark_source(ledger):
    BK.save([_row()])
    BK.add_mark("1", 33.0, str(pd.Timestamp.today().date()), source="AFT TEC 10; Radiocor BTP Oct 2036", auto=True)
    pub = BK.to_public(BK.mark(_res(), _paths()))
    assert pub["open"][0]["mark_detail"] == "AFT TEC 10; Radiocor BTP Oct 2036"


# ---------------------------------------------------------------- Radiocor parser
CLOSE = ("<html><title>*** BTp: spread chiude in rialzo a 105 punti, rendimento 10 anni sale a 4,28%</title>"
         "<p>(Il Sole 24 Ore Radiocor) - Milano, 22 dic - ... il rendimento del BTp decennale italiano di riferimento, "
         "scadenza 1 ottobre 2036, sale al 4,28% dal 4,22% della chiusura di ieri. Lo spread sale a 105 punti.</p></html>")
URL = "https://en.ilsole24ore.com/radiocor/nRC_22.12.2026_17.42_49510495"


def test_parse_radiocor_close():
    q = Q.parse_radiocor(CLOSE, URL)
    assert q["date"] == "2026-12-22" and q["yield_pct"] == 4.28 and q["bond"] == "BTP 01 Oct 2036"


def test_parse_radiocor_refuses_opening_report():
    page = CLOSE.replace("spread chiude in rialzo", "spread apre in calo")
    with pytest.raises(Q.QuoteError, match="not a closing report"):
        Q.parse_radiocor(page, URL.replace("17.42", "09.10"))


def test_parse_radiocor_refuses_missing_bond():
    with pytest.raises(Q.QuoteError, match="maturity"):
        Q.parse_radiocor(CLOSE.replace("scadenza 1 ottobre 2036, ", ""), URL)


def test_spread():
    assert Q.spread_bp(4.61, 4.28) == 33.0
    assert Q.spread_bp(4.607, 4.28) == 32.7


class _Resp:
    def __init__(self, code, body): self.status_code, self._b = code, body
    def json(self): return self._b
    def raise_for_status(self):
        if self.status_code >= 400: raise RuntimeError(self.status_code)


def test_tec10_exact_date_only(monkeypatch):
    body = {"results": [{"obs_value": 4.607, "time_period_end": "2026-12-22"}]}
    monkeypatch.setattr(Q.requests, "get", lambda *a, **k: _Resp(200, body))
    assert Q.tec10("2026-12-22")["yield_pct"] == 4.607
    monkeypatch.setattr(Q.requests, "get", lambda *a, **k: _Resp(200, {"results": []}))
    with pytest.raises(Q.QuoteError, match="not published"):
        Q.tec10("2026-12-24")
    monkeypatch.setattr(Q.requests, "get", lambda *a, **k: _Resp(401, {}))
    with pytest.raises(Q.QuoteError, match="API key"):
        Q.tec10("2026-12-22")


def test_frit_mark_pairs_same_date(monkeypatch):
    monkeypatch.setattr(Q, "fetch_radiocor", lambda url: Q.parse_radiocor(CLOSE, URL))
    monkeypatch.setattr(Q, "tec10", lambda day: {"date": day, "yield_pct": 4.607, "source": f"TEC 10 {day}"})
    m = Q.frit_mark(URL)
    assert m["date"] == "2026-12-22" and m["level_bp"] == 32.7
    assert m["command"][:7] == ["python", "trade.py", "mark", "1", "32.7", "--date", "2026-12-22"] and "--auto" in m["command"]


def test_record_italy_appends_once_and_never_overwrites(tmp_path):
    f = tmp_path / "it.csv"
    q = Q.parse_radiocor(CLOSE, URL)
    assert Q.record_italy(q, f) is True
    assert Q.record_italy(q, f) is False                     # same day, same value: no duplicate
    with pytest.raises(Q.QuoteError, match="needs a correction"):
        Q.record_italy({**q, "yield_pct": 4.30}, f)          # same day, different value: refuse
    assert f.read_text().splitlines()[1].startswith("2026-12-22,4.28,BTP 01 Oct 2036")
