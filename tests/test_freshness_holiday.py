"""H1: UK curve holiday grace (20 Dec - 10 Jan, up to 14 days) without hiding the warning."""
import json

from doomloop import freshness as F


def _check(tmp_path, built, uk_last, us_last=None):
    p = tmp_path / "freshness.json"
    p.write_text(json.dumps({"built": built, "last_obs": {
        "daily:UK 10Y": uk_last, "daily:UK 5Y": uk_last, "daily:US 10Y": us_last or built}}))
    return F.check(p)


def test_uk_8_days_old_on_christmas_publishes_but_stays_flagged(tmp_path):
    f = _check(tmp_path, "2026-12-25", "2026-12-17")
    assert f["critical_late"] == []
    assert {r["series"] for r in f["late"]} == {"UK 10Y", "UK 5Y"}   # warning banner still shows
    assert "UK 10Y" in F.banner_html(f)


def test_uk_grace_has_a_limit(tmp_path):
    f = _check(tmp_path, "2027-01-05", "2026-12-17")              # 19 days old
    assert [r["series"] for r in f["critical_late"]] == ["UK 10Y"]


def test_grace_ends_after_10_january(tmp_path):
    f = _check(tmp_path, "2027-01-11", "2027-01-02")              # 9 days old, outside window
    assert [r["series"] for r in f["critical_late"]] == ["UK 10Y"]


def test_grace_does_not_cover_other_core_series(tmp_path):
    f = _check(tmp_path, "2026-12-25", "2026-12-24", us_last="2026-12-16")
    assert [r["series"] for r in f["critical_late"]] == ["US 10Y"]
