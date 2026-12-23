"""Data extraction layer (pandas).

Downloads raw CSV/JSON from public sources (ECB, Eurostat, BoE, Bundesbank, Japan
MoF, OECD, Yahoo Finance), parses each into a `pd.Series` with a DatetimeIndex, and
aligns/resamples everything into two DataFrames saved as pickles:

    data/panel_monthly.pkl   month-start index, 1990 -> today
    data/panel_daily.pkl     business-day index, 1990 -> today

pandas does the loading, alignment and resampling. The models (analytics, VAR,
regressions, backtests) work on numpy arrays: `Panel` is the hand-off point, a thin
wrapper whose `P[col]` returns a float64 ndarray and `P.dates` a datetime64 array.
"""
from __future__ import annotations

import hashlib
import io
import json
import logging
import subprocess
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import requests

from . import config as C
from .validate import DataError, check_panel, check_daily_fresh, check_series

log = logging.getLogger(__name__)

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
RAW = DATA / "raw"
UA = {"User-Agent": C.USER_AGENT}
CACHE_HOURS = C.CACHE_HOURS
FAILED: dict[str, str] = {}   # sources that failed in the last build -> error message
_FRED_GATE = threading.Semaphore(1)  # FRED throttles parallel clients


# ============================================================== numpy hand-off
class Panel:
    """DataFrame-backed panel that hands numpy arrays to the models."""

    def __init__(self, df: pd.DataFrame):
        self.df = df.astype(float)

    @property
    def dates(self) -> np.ndarray:
        return self.df.index.values.astype("datetime64[D]")

    @property
    def cols(self) -> dict[str, np.ndarray]:
        return {k: self[k] for k in self.df.columns}

    def __getitem__(self, k) -> np.ndarray:
        return self.df[k].to_numpy(dtype=float, copy=True)

    def __contains__(self, k): return k in self.df.columns
    def __setitem__(self, k, v): self.df[k] = np.asarray(v, float)

    def window(self, start=None, end=None) -> "Panel":
        return Panel(self.df.loc[start:end])

    def last_valid(self, k):
        s = self.df[k].dropna()
        return (np.datetime64(s.index[-1], "D"), s.iloc[-1]) if len(s) else (None, np.nan)

    def save(self, path): self.df.to_pickle(path)

    @classmethod
    def load(cls, path): return cls(pd.read_pickle(path))


# ============================================================== fetching
def _download(url: str) -> str:
    """requests first; fall back to curl (some proxies drop Python's CONNECT)."""
    if "stlouisfed" in url:  # FRED: strictly serial, HTTP/1.1 via curl
        with _FRED_GATE:
            return _curl(url)
    try:
        r = requests.get(url, headers=UA, timeout=C.HTTP_TIMEOUT)
        r.raise_for_status()
        return r.text
    except Exception as e:
        log.debug("requests failed for %s (%s); trying curl", url[:80], e)
        return _curl(url)


def _curl(url: str) -> str:
    out = subprocess.run(["curl", "-sS", "--fail", "--http1.1", "-m", str(C.CURL_TIMEOUT),
                          "-A", UA["User-Agent"], url], capture_output=True, text=True,
                         timeout=C.CURL_TIMEOUT + 10)
    if out.returncode != 0:
        raise RuntimeError(out.stderr.strip()[:200])
    return out.stdout


def _cache_file(url: str, ext: str) -> Path:
    RAW.mkdir(parents=True, exist_ok=True)
    return RAW / (hashlib.md5(url.encode()).hexdigest() + ext)


def _age_hours(f: Path) -> float:
    return (time.time() - f.stat().st_mtime) / 3600


def _fetch_cached(url: str, ext: str, fetch, validate, retries: int):
    """Shared cache/retry policy: fresh cache -> download with back-off -> stale cache (bounded)."""
    f = _cache_file(url, ext)
    if f.exists() and _age_hours(f) < CACHE_HOURS:
        return f.read_bytes()
    err = None
    for i in range(retries):
        try:
            body = fetch()
            validate(body)
            f.write_bytes(body)
            return body
        except Exception as e:  # network hiccup or junk response -> back off and retry
            err = e
            log.debug("attempt %d/%d failed for %s: %s", i + 1, retries, url[:80], e)
            if i < retries - 1:
                time.sleep(2 ** i)
    if f.exists():
        age_d = _age_hours(f) / 24
        if age_d <= C.MAX_STALE_CACHE_DAYS:
            log.warning("using STALE cache (%.1f days old) for %s: download failed (%s)", age_d, url[:80], err)
            return f.read_bytes()
        raise DataError(f"download failed for {url[:80]} ({err}) and the cached copy is {age_d:.0f} days old "
                        f"(limit {C.MAX_STALE_CACHE_DAYS})")
    raise DataError(f"failed to fetch {url[:80]} after {retries} attempts: {err}")


def _check_text(b: bytes) -> None:
    head = b.lstrip()[:15].lower()
    if not b.strip():
        raise DataError("empty response")
    if head.startswith((b"<!doctype html", b"<html")):
        raise DataError("got an HTML page instead of data")


def _check_xlsx(b: bytes) -> None:
    if b[:2] != b"PK":
        raise DataError("not an xlsx file")


def _get(url: str, retries: int = C.FETCH_RETRIES) -> str:
    """Text download with cache, retries and loud failure (see _fetch_cached)."""
    return _fetch_cached(url, ".txt", lambda: _download(url).encode(), _check_text, retries).decode()


def _get_bytes(url: str, retries: int = C.FETCH_RETRIES) -> bytes:
    """Binary download (xlsx) with the same cache policy as _get."""
    def fetch():
        r = requests.get(url, headers=UA, timeout=C.HTTP_TIMEOUT); r.raise_for_status()
        return r.content
    return _fetch_cached(url, ".bin", fetch, _check_xlsx, retries)


# ============================================================== parsers -> pd.Series
def _clean(s: pd.Series, name: str, allow_empty: bool = False) -> pd.Series:
    """Numeric, NaN-free, sorted, unique, midnight-stamped float series. Anything dropped is logged."""
    raw = s
    s = pd.to_numeric(s, errors="coerce")
    bad = int((s.isna() & raw.notna() & (raw.astype(str).str.strip() != "")).sum())
    if bad:
        log.debug("%s: %d non-numeric value(s) treated as missing", name, bad)
    s = s.dropna().astype(float)
    s.index = pd.DatetimeIndex(s.index).normalize()
    dup = s.index.duplicated(keep="last")
    if dup.any():
        log.warning("%s: %d duplicate date(s); keeping the last value, e.g. %s",
                    name, int(dup.sum()), [str(d.date()) for d in s.index[dup][:3]])
    s = s[~dup].sort_index()
    return check_series(s.rename(name), name, allow_empty=allow_empty)


def _period_index(p: pd.Series) -> pd.DatetimeIndex:
    """'2026', '2026-11' or '2026-11-30' -> timestamps (period start)."""
    return pd.DatetimeIndex([pd.Period(x).start_time for x in p.astype(str).str.strip()])


def fred(sid: str) -> pd.Series:
    df = pd.read_csv(io.StringIO(_get(C.FRED.format(sid))), index_col=0, parse_dates=True)
    return _clean(df.iloc[:, 0], sid)


def ecb(key: str) -> pd.Series:
    df = pd.read_csv(io.StringIO(_get(C.ECB.format(key))), usecols=["TIME_PERIOD", "OBS_VALUE"])
    return _clean(df.set_index(_period_index(df["TIME_PERIOD"]))["OBS_VALUE"], key)


def boe(code: str) -> pd.Series:
    df = pd.read_csv(io.StringIO(_get(C.BOE.format(code))))
    df.index = pd.to_datetime(df["DATE"], format="%d %b %Y")
    return _clean(df[code], code)


def bundesbank(key: str) -> pd.Series:
    # metadata lines up top; data rows look like "2026-12-11;3,20;"
    rows = [l for l in _get(C.BUBA.format(key)).splitlines() if l[:4].isdigit() and l[4:5] == "-"]
    df = pd.read_csv(io.StringIO("\n".join(rows)), sep=";", header=None, decimal=",",
                     na_values=["."], usecols=[0, 1], index_col=0, parse_dates=True)
    return _clean(df[1], key)


def mof(tenor: str) -> pd.Series:
    parts = []
    for url in (C.MOF_HIST, C.MOF_CUR):
        df = pd.read_csv(io.StringIO(_get(url)), skiprows=1, na_values=["-"])
        df = df[df["Date"].astype(str).str[:1].str.isdigit()]
        parts.append(df.set_index(pd.to_datetime(df["Date"], format="%Y/%m/%d"))[tenor])
    return _clean(pd.concat(parts), f"JGB{tenor}")


def ust(tenor: str) -> pd.Series:
    """Official US Treasury daily par yield curve (1990 ->), column e.g. '10 Yr'."""
    df = pd.read_csv(io.StringIO(_get(C.UST_CURVE)))
    df.index = pd.to_datetime(df["Date"], format="%m/%d/%Y")
    return _clean(df[tenor], f"UST {tenor}")


def yahoo(ticker: str) -> pd.Series:
    chart = json.loads(_get(C.YAHOO.format(ticker))).get("chart") or {}
    if chart.get("error") or not chart.get("result"):
        raise DataError(f"Yahoo {ticker}: {chart.get('error') or 'no result in response'}")
    r = chart["result"][0]
    if not r.get("timestamp"):
        raise DataError(f"Yahoo {ticker}: response has no timestamps")
    ts = pd.to_datetime(np.array(r["timestamp"]) + r["meta"].get("gmtoffset", 0), unit="s")
    q = r["indicators"]
    px = q.get("adjclose", [{}])[0].get("adjclose")
    if not px:  # raw closes would let unadjusted splits through as fake crashes: refuse loudly
        raise DataError(f"Yahoo {ticker}: no split/dividend-adjusted close in the response")
    return _clean(pd.Series(px, index=ts, dtype=float), ticker)


def oecd(url: str) -> dict[str, pd.Series | None]:
    """OECD SDMX csv -> {country: Series} (one measure per query)."""
    df = pd.read_csv(io.StringIO(_get(url)), usecols=["REF_AREA", "TIME_PERIOD", "OBS_VALUE"])
    out = {}
    for code, c in C.OECD_CODES.items():
        g = df[df["REF_AREA"] == code]
        s = _clean(g.set_index(_period_index(g["TIME_PERIOD"]))["OBS_VALUE"], c, allow_empty=True) if len(g) else None
        out[c] = s
    missing = [c for c, v in out.items() if v is None or v.empty]
    if len(missing) == len(out):
        raise DataError(f"OECD query returned no data for any country: {url[:90]}")
    if missing:
        log.info("OECD %s: no data for %s", url.split("/data/")[-1].split("/")[0][:40], ", ".join(missing))
    return out


def oecd_cpi() -> dict[str, pd.Series | None]:
    return oecd(C.OECD_CPI)


def oecd_eo(measure: str) -> dict[str, pd.Series | None]:
    """OECD Economic Outlook annual series; annual obs placed mid-year (1 July)."""
    out = oecd(C.OECD.format(C.OECD_EO.format(measure)).replace("1990-01", "1990"))
    return {c: (s.set_axis(s.index + pd.DateOffset(months=6)) if s is not None else None)
            for c, s in out.items()}


def eurostat_hicp(geo: str) -> pd.Series:
    d = json.loads(_get(C.EUROSTAT_HICP.format(geo)))
    t = d["dimension"]["time"]["category"]["index"]  # period -> flat position
    s = pd.Series({p: d["value"].get(str(i), np.nan) for p, i in t.items()})
    return _clean(s.set_axis(_period_index(pd.Series(s.index))), geo)


def hicp(c: str, key: str) -> pd.Series:
    """ECB HICP annual rate (ends Dec-2025) spliced with Eurostat ECOICOP-v2."""
    old = ecb(key)
    try:
        geo = {"GR": "EL"}.get(c, c)  # Eurostat codes Greece as EL
        return old.combine_first(eurostat_hicp(geo)[lambda s: s.index > old.index[-1]]).rename(c)
    except Exception as e:
        log.warning("Eurostat HICP %s unavailable (%s); using ECB series only", c, e)
        return old


def epu() -> dict[str, pd.Series]:
    """Economic Policy Uncertainty indices by country (monthly, news-based)."""
    books = {}
    out = {}
    for c, (book, col) in C.EPU.items():
        if book not in books:
            df = pd.read_excel(io.BytesIO(_get_bytes(C.EPU_URL.format(book))))
            df = df[pd.to_numeric(df["Year"], errors="coerce").notna()]
            df.index = pd.to_datetime(dict(year=df["Year"].astype(int), month=df["Month"].astype(int), day=1))
            books[book] = df
        out[c] = _clean(books[book][col], f"EPU {c}", allow_empty=True)
    return out


def tec10_daily(start: str = "2025-01-01") -> pd.Series:
    """France TEC 10 (daily, %) from the Banque de France Webstat API, sorted, since `start`."""
    import os
    url = C.TEC10_EXPORT.format(start=start)
    key = os.environ.get(C.TEC10_ENV_KEY)
    headers = {**UA, **({"Authorization": f"Apikey {key}"} if key else {})}
    def fetch():
        r = requests.get(url, headers=headers, timeout=C.HTTP_TIMEOUT)
        if r.status_code in (401, 403):
            raise DataError(f"Webstat refused the request ({r.status_code}): API key missing or invalid")
        r.raise_for_status()
        return r.content
    body = _fetch_cached(url, ".json", fetch, _check_text, C.FETCH_RETRIES)
    rows = json.loads(body)
    s = pd.Series({pd.Timestamp(x["time_period_end"][:10]): x["obs_value"] for x in rows})
    return _clean(s, "TEC 10")


SOURCES = {"ust": ust, "yahoo": yahoo, "fred": fred, "ecb": ecb, "boe": boe, "buba": bundesbank, "mof": mof}


def fetch(src_key: tuple[str, str]) -> pd.Series:
    src, key = src_key
    return SOURCES[src](key)


def _pmap(fn, items: dict) -> dict:
    """Fetch in parallel. A failed source becomes None (its columns turn NaN) and is logged at
    ERROR and recorded in FAILED -> data/freshness.json, so freshness.py flags it as late."""
    with ThreadPoolExecutor(max_workers=C.FETCH_WORKERS) as ex:
        futs = {k: ex.submit(fn, v) for k, v in items.items()}
        out = {}
        for k, f in futs.items():
            try:
                out[k] = f.result()
            except Exception as e:
                log.error("source %s FAILED: %s", k, e)
                FAILED[str(k)] = str(e)[:300]
                out[k] = None
        return out


# ============================================================== alignment helpers
def on_grid(s: pd.Series | None, idx: pd.DatetimeIndex, limit: int | None = 0) -> pd.Series:
    """Exact-date alignment, then forward fill up to `limit` steps (None = unlimited)."""
    if s is None:
        return pd.Series(np.nan, index=idx)
    out = s.reindex(idx)
    return out if limit == 0 else out.ffill(limit=limit)


def on_grid_no_tail(s: pd.Series | None, idx: pd.DatetimeIndex, limit: int = 3) -> pd.Series:
    """Like on_grid with a forward-fill for holidays, but never past the series' LAST REAL
    observation. Otherwise a yield that publishes late (e.g. BoE, a day or two behind) gets
    carried forward and paired with another market's fresh close, giving a spread made of
    two different days."""
    out = on_grid(s, idx, limit)
    if s is not None and len(s.dropna()):
        out[out.index > s.dropna().index[-1]] = np.nan
    return out


def splice_tail(monthly_src: pd.Series, daily_mean: pd.Series, n: int = C.SPLICE_MONTHS) -> tuple[pd.Series, float]:
    """Extend a monthly source past its last value with monthly means of a daily series, shifted
    by the average gap between the two over the last `n` overlapping months (different bond
    baskets sit at different levels; an unadjusted join would create a fake jump)."""
    both = pd.concat([monthly_src, daily_mean], axis=1).dropna().tail(n)
    gap = float((both.iloc[:, 0] - both.iloc[:, 1]).mean()) if len(both) >= C.SPLICE_MIN_OVERLAP else 0.0
    last = monthly_src.last_valid_index()
    if last is None:  # monthly source missing entirely: daily means alone, no basis shift possible
        log.warning("splice_tail: monthly source %s is empty; using daily means unadjusted", monthly_src.name)
        return daily_mean.copy(), 0.0
    out = monthly_src.copy()
    out = out.reindex(out.index.union(daily_mean.index))
    out[out.index > last] = (daily_mean + gap).reindex(out.index)[out.index > last]
    return out, gap


def step_on_grid(s: pd.Series | None, idx: pd.DatetimeIndex) -> pd.Series:
    """Hold each observation flat from its own date until the next one. Used for annual OECD EO
    series: interpolating toward next year's value would use a figure not yet known."""
    if s is None:
        return pd.Series(np.nan, index=idx)
    return s.reindex(s.index.union(idx)).ffill().reindex(idx)


def release_lag(group: str, c: str) -> int:
    """Publication lag in months for a monthly macro series (config.RELEASE_LAG)."""
    lags = C.RELEASE_LAG[group]
    return int(lags.get(c, lags["default"]))


def released(s: pd.Series | None, idx: pd.DatetimeIndex, lag: int, limit: int) -> pd.Series:
    """Place reference-month values in the row of the month they were published (lag months later),
    then forward-fill so the total reach from the reference month stays `limit` months."""
    if s is None:
        return pd.Series(np.nan, index=idx)
    if lag:
        s = s.set_axis(s.index + pd.DateOffset(months=lag))
    return on_grid(s, idx, max(limit - lag, 0))


def monthly(s: pd.Series, how: str = "mean") -> pd.Series:
    r = s.dropna().resample("MS")
    return r.mean() if how == "mean" else r.last()


def basket_index(prices: list[pd.Series], idx: pd.DatetimeIndex) -> pd.Series:
    """Equal-weight total-return index of a bank basket (rebased to 100)."""
    live = [p for p in prices if p is not None]
    if not live:
        return pd.Series(np.nan, index=idx)
    px = pd.concat([on_grid(p, idx, C.FFILL["bank_px"]) for p in live], axis=1)
    rets = filter_bad_prints(px)                 # bad prints removed, genuine big moves kept
    avg = rets.mean(axis=1)                     # skips NaN per day
    started = avg.notna().cumsum() > 0
    return (100 * (1 + avg.fillna(0)).cumprod()).where(started)


def filter_bad_prints(px: pd.DataFrame) -> pd.DataFrame:
    """Daily returns with bad prints removed.

    A bad print is a jump of >= SPIKE_RET that the price undoes (back within SPIKE_REVERT_TOL of
    the pre-jump level) within SPIKE_REVERT_DAYS: every return in that round trip is dropped, so
    the index carries no trace of it. Non-positive prices and gains above MAX_DAILY_GAIN are also
    dropped. Genuine large moves that are NOT reversed (e.g. RBS -67% on 19 Jan 2009) are kept.
    Splits are handled upstream by Yahoo's adjusted close."""
    px = px.where(px > 0)
    rets = px.pct_change(fill_method=None)
    out = rets.copy()
    k = C.SPIKE_REVERT_DAYS
    for col in rets:
        r = rets[col].to_numpy()
        g = np.log1p(r)                              # log returns add up over the round trip
        for i in np.flatnonzero(np.abs(np.nan_to_num(r)) >= C.SPIKE_RET):
            path = np.nancumsum(g[i:i + k + 1])
            back = np.flatnonzero(np.abs(np.expm1(path[1:])) <= C.SPIKE_REVERT_TOL)
            if len(back):
                out.iloc[i:i + back[0] + 2, out.columns.get_loc(col)] = np.nan
        out[col] = out[col].mask(out[col] > C.MAX_DAILY_GAIN)
    return out


def realised_vol_monthly(idx_level: pd.Series) -> pd.Series:
    """Annualised realised vol of daily log returns within each month."""
    r = np.log(idx_level).diff().dropna()
    return np.sqrt((r ** 2).resample("MS").mean() * 252)


# ============================================================== build panels
def build(force: bool = False, verbose: bool = True) -> tuple[Panel, Panel]:
    """Download (or read cached) sources and build the monthly and daily panels."""
    if force:
        for f in RAW.glob("*.txt"): f.unlink()
    say = log.info if verbose else log.debug
    FAILED.clear()
    F = C.FFILL

    say("fetching yields")
    my = _pmap(fetch, C.MONTHLY_YIELDS)
    dy = _pmap(fetch, {**C.DAILY_YIELDS, **C.EXTRA_DAILY})
    say("fetching stress indicators (ECB CISS, bank equities)")
    ciss = _pmap(ecb, C.CISS)
    tickers = sorted({t for v in C.BANKS.values() for t in v} | set(C.GLOBAL_RISK.values()))
    px = _pmap(yahoo, {t: t for t in tickers})
    say("fetching macro")
    mac = _pmap(lambda f: f(), {"cpi": oecd_cpi, "unemp": lambda: oecd(C.OECD.format(C.OECD_UNEMP)),
                                "short": lambda: oecd(C.OECD.format(C.OECD_SHORT)),
                                "debt": lambda: oecd_eo(C.EO_DEBT), "gdp": lambda: oecd_eo(C.EO_GDP),
                                "netlend": lambda: oecd_eo(C.EO_NETLEND),
                                "cpi_eo": lambda: oecd_eo(C.EO_CPI),
                                "hicp": lambda: {c: hicp(c, k) for c, k in C.ECB_HICP.items()},
                                "policy_override": lambda: {c: fetch(sk) for c, sk in C.POLICY_OVERRIDE.items()},
                                "sovhold": lambda: {c: ecb(k) for c, k in C.ECB_SOV_HOLDINGS.items()},
                                "bankassets": lambda: {c: ecb(k) for c, k in C.ECB_BANK_ASSETS.items()},
                                "target2": lambda: {c: ecb(k) for c, k in C.ECB_TARGET2.items()},
                                "epu": epu})
    if all(v is None for v in dy.values()):
        raise DataError("every daily yield source failed: refusing to build panels")

    # ---------------------------------------------------------- daily panel
    # columns are collected in a dict and assembled once (no fragmented-frame inserts)
    today = pd.Timestamp.today().normalize()
    didx = pd.bdate_range(C.PANEL_START, today)
    Dc_ = {}
    for c in C.DAILY_YIELDS:   # no fill: spreads only on days both markets closed
        Dc_[f"{c} 10Y"] = on_grid_no_tail(dy[c], didx, F["daily_yield"])
    for k in C.EXTRA_DAILY:
        Dc_[k] = on_grid_no_tail(dy[k], didx, F["daily_yield"])
    for c, s in ciss.items():
        Dc_[f"CISS {c}"] = on_grid(s, didx, F["ciss"])
    for c, tks in C.BANKS.items():
        Dc_[f"BANKS {c}"] = basket_index([px[t] for t in tks], didx)
    for k, t in C.GLOBAL_RISK.items():
        Dc_[k] = on_grid(px[t], didx, F["global_risk"])
    D = pd.DataFrame(Dc_, index=didx)
    last = max((D[f"{c} 10Y"].last_valid_index() for c in C.DAILY_YIELDS
                if D[f"{c} 10Y"].last_valid_index() is not None))
    D = D.loc[:last]

    # ---------------------------------------------------------- monthly panel
    midx = pd.date_range(C.PANEL_START, today, freq="MS")
    M = {}
    for c, s in my.items():
        M[f"{c} 10Y"] = on_grid(s, midx)
    # Monthly means of daily yields. The current (partial) month is averaged only up to the
    # last date EVERY daily yield has a real close, so all legs cover the same days.
    yield_cols = [f"{c} 10Y" for c in C.DAILY_YIELDS] + list(C.EXTRA_DAILY)
    ends = [D[k].last_valid_index() for k in yield_cols]
    if any(e is None for e in ends):
        raise DataError(f"daily yields with no data: {[k for k, e in zip(yield_cols, ends) if e is None]}")
    common_end = min(ends)
    Dc = D.loc[:common_end]
    # UK/US/JP have no monthly source. For euro members (DE) the ECB monthly series lags,
    # so its tail is filled with monthly means of the daily (Bundesbank) yields, shifted by
    # their average gap to the ECB series over the last 12 overlapping months: the two use
    # different bond baskets (~7bp apart), and an unadjusted join would move every spread
    # to Bunds by that much in the spliced months.
    SPLICE_GAP = {}
    for c in C.DAILY_YIELDS:
        dm = monthly(Dc[f"{c} 10Y"]).reindex(midx)
        k = f"{c} 10Y"
        if k not in M:
            M[k] = dm
        else:
            spliced, gap = splice_tail(M[k], dm, C.SPLICE_MONTHS)
            SPLICE_GAP[k] = gap
            M[k] = spliced.reindex(midx)
    # France: months after the latest ECB value come from the daily TEC 10 (see config.TEC10_EXPORT)
    tec = None
    try:
        start = str((M["FR 10Y"].last_valid_index() - pd.DateOffset(months=C.SPLICE_MONTHS + 1)).date())
        tec = tec10_daily(start)
        spliced, gap = splice_tail(M["FR 10Y"], monthly(tec[:common_end]).reindex(midx), C.SPLICE_MONTHS)
        SPLICE_GAP["FR 10Y"] = gap
        M["FR 10Y"] = spliced.reindex(midx)
    except Exception as e:
        log.warning("TEC 10 unavailable (%s): French 10Y stays on the ECB monthly series", e)
        FAILED["TEC 10"] = str(e)[:300]
    for k in C.EXTRA_DAILY:
        M[k] = monthly(Dc[k]).reindex(midx)
    for c in C.CISS:
        M[f"CISS {c}"] = monthly(D[f"CISS {c}"]).reindex(midx)
    for k in C.GLOBAL_RISK:
        M[k] = monthly(D[k]).reindex(midx)
    for c in C.BANKS:
        M[f"BANKS {c}"] = monthly(D[f"BANKS {c}"], "last").reindex(midx)
        M[f"BANKVOL {c}"] = realised_vol_monthly(D[f"BANKS {c}"]).reindex(midx)

    # macro: monthly series placed at their publication month and ffilled; annual EO series
    # held flat from mid-year.
    # Annual EO values for the current year are projections -> used only up to today.
    year_end = pd.Timestamp(f"{today.year}-12-31")
    annual = step_on_grid   # annual EO values held flat from their mid-year stamp
    get = lambda key, c: (mac.get(key) or {}).get(c)
    for c in C.MACRO_COUNTRIES:
        M[f"UNEMP {c}"] = released(get("unemp", c), midx, release_lag("UNEMP", c), F["unemp"])
        # short rate: OECD 3M interbank (a monthly-average market rate: known at month end)
        M[f"POLICY {c}"] = on_grid(get("short", c), midx, F["policy_oecd"])
        ov = get("policy_override", c)
        if ov is not None:  # official series (BoE Bank Rate, 3M T-bill), monthly average
            M[f"POLICY {c}"] = monthly(ov).reindex(midx).ffill(limit=F["policy_override"])
        cpi = get("hicp", c)
        cm = released(cpi if cpi is not None else get("cpi", c), midx, release_lag("CPI", c), F["cpi"])
        eo = get("cpi_eo", c)
        if eo is not None and cm.notna().any():  # extend a stale monthly CPI with the EO annual path
            ea = annual(eo[:year_end], midx)
            cm[cm.index > cm.last_valid_index()] = ea
        M[f"CPI {c}"] = cm
        for k, src in (("DEBT", "debt"), ("GDP", "gdp"), ("DEFICIT", "netlend")):
            s = get(src, c)
            M[f"{k} {c}"] = annual(s[:year_end] if s is not None else None, midx)
        M[f"DEFICIT {c}"] = -M[f"DEFICIT {c}"]   # deficit, % GDP (positive = borrowing)

    # doom-loop channel data (monthly, end-of-month stocks -> month-start index)
    for c in C.HOME_BIAS_COUNTRIES:
        for key, col, grp in (("sovhold", "SOVHOLD", "ECB_BSI"), ("bankassets", "BANKASSETS", "ECB_BSI"),
                              ("target2", "TARGET2", "TARGET2")):
            M[f"{col} {c}"] = released(get(key, c), midx, release_lag(grp, c), F["ecb_monthly"])
        M[f"HOMEBIAS {c}"] = 100 * M[f"SOVHOLD {c}"] / M[f"BANKASSETS {c}"]   # % of bank assets
    for c, s_ in (mac["epu"] or {}).items():
        M[f"EPU {c}"] = released(s_, midx, release_lag("EPU", c), F["epu"])
    M = pd.DataFrame(M, index=midx)

    # last REAL observation of every raw source (before forward-fills hide staleness)
    def _last(x):
        return str(x.dropna().index[-1].date()) if x is not None and len(x.dropna()) else None
    fresh = {}
    for c, s_ in dy.items(): fresh[f"daily:{c if c in C.EXTRA_DAILY else c + ' 10Y'}"] = _last(s_)
    for c, s_ in my.items(): fresh[f"monthly_yield:{c} 10Y"] = _last(s_)
    for c, s_ in ciss.items(): fresh[f"daily:CISS {c}"] = _last(s_)
    for t_, s_ in px.items(): fresh[f"daily:{t_}"] = _last(s_)
    fresh["daily:TEC 10 (France)"] = _last(tec)
    for key, cat in (("cpi", "monthly_macro:CPI"), ("unemp", "monthly_macro:UNEMP"), ("short", "monthly_macro:3M rate"),
                     ("hicp", "monthly_macro:HICP"), ("sovhold", "monthly_ecb:Bank home bias"),
                     ("target2", "monthly_ecb:TARGET2"), ("epu", "monthly_macro:EPU"),
                     ("policy_override", "daily:Policy rate")):
        for c, s_ in (mac.get(key) or {}).items():
            if key == "cpi" and c in C.ECB_HICP:            # euro CPI comes from ECB/Eurostat HICP
                continue
            if key == "short" and c in C.POLICY_OVERRIDE:   # UK/US policy from BoE / Treasury
                continue
            fresh[f"{cat} {c}"] = _last(s_)
    DATA.mkdir(exist_ok=True)
    (DATA / "freshness.json").write_text(json.dumps({"built": str(today.date()), "last_obs": fresh,
                                                     "common_yield_end": str(common_end.date()),
                                                     "splice_gap_pct": SPLICE_GAP,
                                                     "failed_sources": dict(FAILED)}, indent=1))

    Mp, Dp = Panel(validate_monthly(M)), Panel(validate_daily(D))
    Mp.save(DATA / "panel_monthly.pkl"); Dp.save(DATA / "panel_daily.pkl")
    say(f"saved monthly panel {M.index[0]:%Y-%m}..{M.index[-1]:%Y-%m} ({M.shape[1]} cols), "
        f"daily panel {D.index[0]:%Y-%m-%d}..{D.index[-1]:%Y-%m-%d} ({D.shape[1]} cols)")
    if FAILED:
        log.error("%d source(s) failed this build: %s", len(FAILED), ", ".join(FAILED))
    return Mp, Dp


def _monthly_expected() -> list[str]:
    cols = [f"{c} 10Y" for c in {**C.MONTHLY_YIELDS, **C.DAILY_YIELDS}] + list(C.EXTRA_DAILY)
    cols += [f"CISS {c}" for c in C.CISS] + list(C.GLOBAL_RISK)
    cols += [f"{k} {c}" for c in C.BANKS for k in ("BANKS", "BANKVOL")]
    cols += [f"{k} {c}" for c in C.MACRO_COUNTRIES for k in ("UNEMP", "POLICY", "CPI", "DEBT", "GDP", "DEFICIT")]
    cols += [f"{k} {c}" for c in C.HOME_BIAS_COUNTRIES for k in ("SOVHOLD", "BANKASSETS", "TARGET2", "HOMEBIAS")]
    return cols


def _daily_expected() -> list[str]:
    return ([f"{c} 10Y" for c in C.DAILY_YIELDS] + list(C.EXTRA_DAILY) + [f"CISS {c}" for c in C.CISS]
            + [f"BANKS {c}" for c in C.BANKS] + list(C.GLOBAL_RISK))


def validate_monthly(df: pd.DataFrame) -> pd.DataFrame:
    return check_panel(df.astype(float), "monthly panel", _monthly_expected(), freq="MS")


def validate_daily(df: pd.DataFrame, today: pd.Timestamp | None = None) -> pd.DataFrame:
    check_panel(df.astype(float), "daily panel", _daily_expected(), freq="B")
    check_daily_fresh(df, [f"{c} 10Y" for c in C.DAILY_YIELDS], today, C.MAX_DAILY_AGE_BDAYS)
    return df


def load(refresh: bool = False) -> tuple[Panel, Panel]:
    """Cached panels if younger than CACHE_HOURS, else rebuild. Validated either way."""
    fm, fd = DATA / "panel_monthly.pkl", DATA / "panel_daily.pkl"
    if refresh or not fm.exists() or not fd.exists() or _age_hours(fm) > CACHE_HOURS:
        return build()
    log.debug("using cached panels (%.1f h old)", _age_hours(fm))
    M, D = Panel.load(fm), Panel.load(fd)
    validate_monthly(M.df); validate_daily(D.df)
    return M, D
