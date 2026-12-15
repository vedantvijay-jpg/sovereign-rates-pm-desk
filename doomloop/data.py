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
import subprocess
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import requests

from . import config as C

ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "data" / "raw"
UA = {"User-Agent": "Mozilla/5.0 (research script)"}
CACHE_HOURS = 12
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
        r = requests.get(url, headers=UA, timeout=(10, 90))
        r.raise_for_status()
        return r.text
    except Exception:
        return _curl(url)


def _curl(url: str) -> str:
    out = subprocess.run(["curl", "-sS", "--fail", "--http1.1", "-m", "120",
                          "-A", UA["User-Agent"], url], capture_output=True, text=True, timeout=130)
    if out.returncode != 0:
        raise RuntimeError(out.stderr.strip()[:200])
    return out.stdout


def _get(url: str, retries: int = 3) -> str:
    RAW.mkdir(parents=True, exist_ok=True)
    f = RAW / (hashlib.md5(url.encode()).hexdigest() + ".txt")
    if f.exists() and time.time() - f.stat().st_mtime < CACHE_HOURS * 3600:
        return f.read_text()
    err = None
    for i in range(retries):
        try:
            text = _download(url)
            if text.lstrip()[:15].lower().startswith(("<!doctype html", "<html")):
                raise RuntimeError("got an HTML page instead of data")
            f.write_text(text)
            return text
        except Exception as e:  # network hiccup -> back off
            err = e; time.sleep(2 ** i)
    if f.exists():  # stale cache beats nothing
        print(f"  ! using stale cache for {url[:80]} ({err})")
        return f.read_text()
    raise RuntimeError(f"failed to fetch {url}: {err}")


def _get_bytes(url: str, retries: int = 3) -> bytes:
    """Binary download (xlsx) with the same cache policy as _get."""
    RAW.mkdir(parents=True, exist_ok=True)
    f = RAW / (hashlib.md5(url.encode()).hexdigest() + ".bin")
    if f.exists() and time.time() - f.stat().st_mtime < CACHE_HOURS * 3600:
        return f.read_bytes()
    err = None
    for i in range(retries):
        try:
            r = requests.get(url, headers=UA, timeout=(10, 90)); r.raise_for_status()
            if r.content[:2] != b"PK":
                raise RuntimeError("not an xlsx file")
            f.write_bytes(r.content); return r.content
        except Exception as e:
            err = e; time.sleep(2 ** i)
    if f.exists():
        print(f"  ! using stale cache for {url[:80]} ({err})"); return f.read_bytes()
    raise RuntimeError(f"failed to fetch {url}: {err}")


# ============================================================== parsers -> pd.Series
def _clean(s: pd.Series, name: str) -> pd.Series:
    s = pd.to_numeric(s, errors="coerce").dropna()
    s = s[~s.index.duplicated(keep="last")].sort_index()
    s.index = pd.DatetimeIndex(s.index).normalize()
    return s.rename(name)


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
    r = json.loads(_get(C.YAHOO.format(ticker)))["chart"]["result"][0]
    ts = pd.to_datetime(np.array(r["timestamp"]) + r["meta"].get("gmtoffset", 0), unit="s")
    q = r["indicators"]
    px = q.get("adjclose", [{}])[0].get("adjclose") or q["quote"][0]["close"]
    return _clean(pd.Series(px, index=ts, dtype=float), ticker)


def oecd(url: str) -> dict[str, pd.Series | None]:
    """OECD SDMX csv -> {country: Series} (one measure per query)."""
    df = pd.read_csv(io.StringIO(_get(url)), usecols=["REF_AREA", "TIME_PERIOD", "OBS_VALUE"])
    out = {}
    for code, c in C.OECD_CODES.items():
        g = df[df["REF_AREA"] == code]
        out[c] = _clean(g.set_index(_period_index(g["TIME_PERIOD"]))["OBS_VALUE"], c) if len(g) else None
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
        print(f"  ! Eurostat HICP {c}: {e}")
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
        out[c] = _clean(books[book][col], f"EPU {c}")
    return out


SOURCES = {"ust": ust, "yahoo": yahoo, "fred": fred, "ecb": ecb, "boe": boe, "buba": bundesbank, "mof": mof}


def fetch(src_key: tuple[str, str]) -> pd.Series:
    src, key = src_key
    return SOURCES[src](key)


def _pmap(fn, items: dict) -> dict:
    with ThreadPoolExecutor(max_workers=8) as ex:
        futs = {k: ex.submit(fn, v) for k, v in items.items()}
        out = {}
        for k, f in futs.items():
            try: out[k] = f.result()
            except Exception as e:
                print(f"  ! {k}: {e}"); out[k] = None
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


def splice_tail(monthly_src: pd.Series, daily_mean: pd.Series, n: int = 12) -> tuple[pd.Series, float]:
    """Extend a monthly source past its last value with monthly means of a daily series, shifted
    by the average gap between the two over the last `n` overlapping months (different bond
    baskets sit at different levels; an unadjusted join would create a fake jump)."""
    both = pd.concat([monthly_src, daily_mean], axis=1).dropna().tail(n)
    gap = float((both.iloc[:, 0] - both.iloc[:, 1]).mean()) if len(both) >= 6 else 0.0
    out = monthly_src.copy()
    last = monthly_src.last_valid_index()
    tail = daily_mean.index > last if last is not None else slice(None)
    out = out.reindex(out.index.union(daily_mean.index))
    out[out.index > last] = (daily_mean + gap).reindex(out.index)[out.index > last]
    return out, gap


def interp_on_grid(s: pd.Series | None, idx: pd.DatetimeIndex) -> pd.Series:
    """Time-weighted linear interpolation onto `idx`; NaN before the first point,
    held flat after the last (for annual series placed mid-year)."""
    if s is None:
        return pd.Series(np.nan, index=idx)
    u = s.reindex(s.index.union(idx)).interpolate(method="time", limit_area="inside")
    out = u.reindex(idx)
    out[idx > s.index[-1]] = s.iloc[-1]
    return out


def monthly(s: pd.Series, how: str = "mean") -> pd.Series:
    r = s.dropna().resample("MS")
    return r.mean() if how == "mean" else r.last()


def basket_index(prices: list[pd.Series], idx: pd.DatetimeIndex) -> pd.Series:
    """Equal-weight total-return index of a bank basket (rebased to 100)."""
    px = pd.concat([on_grid(p, idx, 5) for p in prices if p is not None], axis=1)
    rets = px.pct_change(fill_method=None)
    rets = rets.mask(rets.abs() > 0.5)          # bad ticks / unadjusted splits
    avg = rets.mean(axis=1)                     # skips NaN per day
    started = avg.notna().cumsum() > 0
    return (100 * (1 + avg.fillna(0)).cumprod()).where(started)


def realised_vol_monthly(idx_level: pd.Series) -> pd.Series:
    """Annualised realised vol of daily log returns within each month."""
    r = np.log(idx_level).diff().dropna()
    return np.sqrt((r ** 2).resample("MS").mean() * 252)


# ============================================================== build panels
def build(force: bool = False, verbose: bool = True) -> tuple[Panel, Panel]:
    if force:
        for f in RAW.glob("*.txt"): f.unlink()
    log = print if verbose else (lambda *a: None)

    log("• yields")
    my = _pmap(fetch, C.MONTHLY_YIELDS)
    dy = _pmap(fetch, {**C.DAILY_YIELDS, **C.EXTRA_DAILY})
    log("• stress indicators (ECB CISS, bank equities)")
    ciss = _pmap(ecb, C.CISS)
    tickers = sorted({t for v in C.BANKS.values() for t in v} | set(C.GLOBAL_RISK.values()))
    px = _pmap(yahoo, {t: t for t in tickers})
    log("• macro")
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

    # ---------------------------------------------------------- daily panel
    today = pd.Timestamp.today().normalize()
    didx = pd.bdate_range("1990-01-01", today)
    D = pd.DataFrame(index=didx)
    for c in C.DAILY_YIELDS:
        D[f"{c} 10Y"] = on_grid_no_tail(dy[c], didx, 0)   # no fill: spreads only on days both markets closed
    for k in C.EXTRA_DAILY:
        D[k] = on_grid_no_tail(dy[k], didx, 0)
    for c, s in ciss.items():
        D[f"CISS {c}"] = on_grid(s, didx, 3)
    for c, tks in C.BANKS.items():
        D[f"BANKS {c}"] = basket_index([px[t] for t in tks], didx)
    for k, t in C.GLOBAL_RISK.items():
        D[k] = on_grid(px[t], didx, 3)
    last = max(D[f"{c} 10Y"].last_valid_index() for c in C.DAILY_YIELDS)
    D = D.loc[:last]

    # ---------------------------------------------------------- monthly panel
    midx = pd.date_range("1990-01-01", today, freq="MS")
    M = pd.DataFrame(index=midx)
    for c, s in my.items():
        M[f"{c} 10Y"] = on_grid(s, midx)
    # Monthly means of daily yields. The current (partial) month is averaged only up to the
    # last date EVERY daily yield has a real close, so all legs cover the same days.
    yield_cols = [f"{c} 10Y" for c in C.DAILY_YIELDS] + list(C.EXTRA_DAILY)
    common_end = min(D[k].last_valid_index() for k in yield_cols)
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
            spliced, gap = splice_tail(M[k], dm)
            SPLICE_GAP[k] = gap
            M[k] = spliced.reindex(midx)
    for k in C.EXTRA_DAILY:
        M[k] = monthly(Dc[k]).reindex(midx)
    for c in C.CISS:
        M[f"CISS {c}"] = monthly(D[f"CISS {c}"]).reindex(midx)
    for k in C.GLOBAL_RISK:
        M[k] = monthly(D[k]).reindex(midx)
    for c in C.BANKS:
        M[f"BANKS {c}"] = monthly(D[f"BANKS {c}"], "last").reindex(midx)
        M[f"BANKVOL {c}"] = realised_vol_monthly(D[f"BANKS {c}"]).reindex(midx)

    # macro: monthly series ffilled; annual EO series interpolated between mid-years.
    # Annual EO values for the current year are projections -> used only up to today.
    year_end = pd.Timestamp(f"{today.year}-12-31")
    for c in C.MACRO_COUNTRIES:
        M[f"UNEMP {c}"] = on_grid(mac["unemp"][c], midx, 3)
        # short rate: OECD 3M interbank (publication lags a few months -> bridge 8m)
        M[f"POLICY {c}"] = on_grid(mac["short"][c], midx, 8)
        ov = (mac["policy_override"] or {}).get(c)
        if ov is not None:  # official series (BoE Bank Rate, 3M T-bill), monthly average
            M[f"POLICY {c}"] = monthly(ov).reindex(midx).ffill(limit=2)
        cpi = (mac["hicp"] or {}).get(c)
        cm = on_grid(cpi if cpi is not None else mac["cpi"][c], midx, 3)
        eo = mac["cpi_eo"][c] if mac["cpi_eo"] else None
        if eo is not None and cm.notna().any():  # extend a stale monthly CPI with the EO annual path
            ea = interp_on_grid(eo[:year_end], midx)
            cm[cm.index > cm.last_valid_index()] = ea
        M[f"CPI {c}"] = cm
        for k, src in (("DEBT", "debt"), ("GDP", "gdp"), ("DEFICIT", "netlend")):
            s = (mac[src] or {}).get(c)
            M[f"{k} {c}"] = interp_on_grid(s[:year_end] if s is not None else None, midx)
        M[f"DEFICIT {c}"] = -M[f"DEFICIT {c}"]   # deficit, % GDP (positive = borrowing)

    # doom-loop channel data (monthly, end-of-month stocks -> month-start index)
    for c in C.HOME_BIAS_COUNTRIES:
        for key, col in (("sovhold", "SOVHOLD"), ("bankassets", "BANKASSETS"), ("target2", "TARGET2")):
            src = (mac[key] or {}).get(c)
            M[f"{col} {c}"] = on_grid(src, midx, 2)
        M[f"HOMEBIAS {c}"] = 100 * M[f"SOVHOLD {c}"] / M[f"BANKASSETS {c}"]   # % of bank assets
    for c, s_ in (mac["epu"] or {}).items():
        M[f"EPU {c}"] = on_grid(s_, midx, 2)

    # last REAL observation of every raw source (before forward-fills hide staleness)
    def _last(x):
        return str(x.dropna().index[-1].date()) if x is not None and len(x.dropna()) else None
    fresh = {}
    for c, s_ in dy.items(): fresh[f"daily:{c if c in C.EXTRA_DAILY else c + ' 10Y'}"] = _last(s_)
    for c, s_ in my.items(): fresh[f"monthly_yield:{c} 10Y"] = _last(s_)
    for c, s_ in ciss.items(): fresh[f"daily:CISS {c}"] = _last(s_)
    for t_, s_ in px.items(): fresh[f"daily:{t_}"] = _last(s_)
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
    (ROOT / "data").mkdir(exist_ok=True)
    (ROOT / "data" / "freshness.json").write_text(json.dumps({"built": str(today.date()), "last_obs": fresh,
                                                             "common_yield_end": str(common_end.date()),
                                                             "splice_gap_pct": SPLICE_GAP}, indent=1))

    out = ROOT / "data"
    Mp, Dp = Panel(M), Panel(D)
    Mp.save(out / "panel_monthly.pkl"); Dp.save(out / "panel_daily.pkl")
    log(f"• saved monthly panel {M.index[0]:%Y-%m}..{M.index[-1]:%Y-%m} ({M.shape[1]} cols), "
        f"daily panel {D.index[0]:%Y-%m-%d}..{D.index[-1]:%Y-%m-%d} ({D.shape[1]} cols)")
    return Mp, Dp


def load(refresh: bool = False) -> tuple[Panel, Panel]:
    out = ROOT / "data"
    fm, fd = out / "panel_monthly.pkl", out / "panel_daily.pkl"
    if refresh or not fm.exists() or time.time() - fm.stat().st_mtime > CACHE_HOURS * 3600:
        return build()
    return Panel.load(fm), Panel.load(fd)
