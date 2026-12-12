"""Data extraction layer.

Downloads raw CSV/JSON from public sources (FRED, ECB, BoE, Bundesbank, Japan MoF,
OECD, Yahoo Finance), parses everything straight into numpy arrays (datetime64 +
float64 - no pandas), and aligns it into two panels saved as .npz:

    data/panel_monthly.npz   month-end grid, 1990 -> today
    data/panel_daily.npz     business-day grid, 1999 -> today
"""
from __future__ import annotations

import hashlib
import json
import subprocess
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

import numpy as np
import requests

from . import config as C

ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "data" / "raw"
UA = {"User-Agent": "Mozilla/5.0 (research script)"}
CACHE_HOURS = 12
_FRED_GATE = threading.Semaphore(1)  # FRED throttles parallel clients


# ============================================================== containers
@dataclass
class Series:
    name: str
    dates: np.ndarray    # datetime64[D]
    values: np.ndarray   # float64

    def __post_init__(self):
        o = np.argsort(self.dates, kind="stable")
        d, v = self.dates[o], self.values[o].astype(float)
        keep = ~np.isnan(v)
        d, v = d[keep], v[keep]
        # de-duplicate dates, keep last observation
        _, idx = np.unique(d[::-1], return_index=True)
        idx = len(d) - 1 - idx
        self.dates, self.values = d[idx], v[idx]

    def to_monthly(self, how: str = "mean") -> "Series":
        m = self.dates.astype("datetime64[M]")
        uniq, inv = np.unique(m, return_inverse=True)
        if how == "mean":
            v = np.bincount(inv, self.values) / np.bincount(inv)
        else:  # last observation in month
            last = np.zeros(len(uniq), dtype=int)
            last[inv] = np.arange(len(m))
            v = self.values[last]
        return Series(self.name, uniq.astype("datetime64[D]"), v)


@dataclass
class Panel:
    """Aligned 2-D dataset: one date axis, many named float columns."""
    dates: np.ndarray
    cols: dict[str, np.ndarray] = field(default_factory=dict)

    def __getitem__(self, k): return self.cols[k]
    def __contains__(self, k): return k in self.cols
    def __setitem__(self, k, v): self.cols[k] = np.asarray(v, float)

    def window(self, start=None, end=None) -> "Panel":
        m = np.ones(len(self.dates), bool)
        unit = np.datetime_data(self.dates.dtype)[0]
        if start: m &= self.dates >= np.datetime64(start).astype(f"datetime64[{unit}]")
        if end: m &= self.dates <= np.datetime64(end).astype(f"datetime64[{unit}]")
        return Panel(self.dates[m], {k: v[m] for k, v in self.cols.items()})

    def last_valid(self, k):
        v = self.cols[k]; i = np.flatnonzero(~np.isnan(v))
        return (self.dates[i[-1]], v[i[-1]]) if len(i) else (None, np.nan)

    def save(self, path):
        np.savez_compressed(path, __dates__=self.dates, **self.cols)

    @classmethod
    def load(cls, path):
        z = np.load(path)
        return cls(z["__dates__"], {k: z[k] for k in z.files if k != "__dates__"})


def align(series: dict[str, Series], grid: np.ndarray, ffill_limit: int | None = 0,
          interpolate: bool = False) -> Panel:
    """Place each series on `grid`. ffill_limit=None -> unlimited forward fill."""
    p = Panel(grid)
    for k, s in series.items():
        if s is None or len(s.dates) == 0:
            p[k] = np.full(len(grid), np.nan); continue
        d = s.dates.astype(grid.dtype)
        if interpolate:
            x, xg = d.astype("int64").astype(float), grid.astype("int64").astype(float)
            out = np.interp(xg, x, s.values, left=np.nan, right=np.nan)
            # beyond the last point: hold flat
            out[xg > x[-1]] = s.values[-1]
            p[k] = out; continue
        out = np.full(len(grid), np.nan)
        pos = np.searchsorted(grid, d)
        ok = (pos < len(grid)) & (grid[np.minimum(pos, len(grid) - 1)] == d)
        out[pos[ok]] = s.values[ok]
        p[k] = ffill(out, ffill_limit) if ffill_limit != 0 else out
    return p


def ffill(x: np.ndarray, limit: int | None = None) -> np.ndarray:
    """Vectorised forward fill (optionally limited to `limit` steps)."""
    x = np.asarray(x, float)
    valid = ~np.isnan(x)
    idx = np.where(valid, np.arange(len(x)), -1)
    np.maximum.accumulate(idx, out=idx)
    out = np.where(idx >= 0, x[np.maximum(idx, 0)], np.nan)
    if limit is not None:
        out[(np.arange(len(x)) - idx) > limit] = np.nan
        out[valid] = x[valid]
    return out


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


def _num(tokens) -> np.ndarray:
    out = np.full(len(tokens), np.nan)
    for i, t in enumerate(tokens):
        try: out[i] = float(t.strip().strip('"').replace(",", "."))
        except ValueError: pass
    return out


def _dates(tokens, fmt=None) -> np.ndarray:
    if fmt is None:  # ISO: YYYY, YYYY-MM or YYYY-MM-DD
        return np.array([np.datetime64(t.strip(), "D") if len(t.strip()) == 10
                         else np.datetime64(t.strip()).astype("datetime64[D]") for t in tokens])
    return np.array([np.datetime64(datetime.strptime(t.strip(), fmt).date()) for t in tokens])


def _csv_columns(text: str, date_col: str, val_col: str, sep=",", filt=None):
    lines = [l for l in text.splitlines() if l.strip()]
    hdr = [h.strip().strip('"') for h in lines[0].split(sep)]
    di, vi = hdr.index(date_col), hdr.index(val_col)
    rows = [l.split(sep) for l in lines[1:]]
    if filt: rows = [r for r in rows if filt(hdr, r)]
    return [r[di] for r in rows], [r[vi] for r in rows]


def fred(sid: str) -> Series:
    lines = _get(C.FRED.format(sid)).strip().splitlines()[1:]
    d, v = zip(*(l.split(",")[:2] for l in lines))
    return Series(sid, _dates(d), _num(v))


def ecb(key: str) -> Series:
    d, v = _csv_columns(_get(C.ECB.format(key)), "TIME_PERIOD", "OBS_VALUE")
    return Series(key, _dates(d), _num(v))


def boe(code: str) -> Series:
    lines = _get(C.BOE.format(code)).strip().splitlines()[1:]
    d, v = zip(*(l.split(",")[:2] for l in lines))
    return Series(code, _dates(d, "%d %b %Y"), _num(v))


def bundesbank(key: str) -> Series:
    rows = [l.split(";") for l in _get(C.BUBA.format(key)).splitlines()
            if len(l) > 10 and l[4] == "-" and l[:4].isdigit()]
    return Series(key, _dates([r[0] for r in rows]), _num([r[1] for r in rows]))


def mof(tenor: str) -> Series:
    d_all, v_all = [], []
    for url in (C.MOF_HIST, C.MOF_CUR):
        lines = _get(url).splitlines()
        hdr = lines[1].split(",")
        j = hdr.index(tenor)
        for l in lines[2:]:
            p = l.split(",")
            if len(p) > j and p[0][:1].isdigit():
                d_all.append(np.datetime64(datetime.strptime(p[0], "%Y/%m/%d").date()))
                v_all.append(p[j])
    return Series(f"JGB{tenor}", np.array(d_all), _num(v_all))


def yahoo(ticker: str) -> Series:
    r = json.loads(_get(C.YAHOO.format(ticker)))["chart"]["result"][0]
    ts = np.array(r["timestamp"], dtype="int64") + r["meta"].get("gmtoffset", 0)
    q = r["indicators"]
    px = q.get("adjclose", [{}])[0].get("adjclose") or q["quote"][0]["close"]
    px = np.array([np.nan if x is None else x for x in px], float)
    return Series(ticker, ts.astype("datetime64[s]").astype("datetime64[D]"), px)


def oecd(url: str) -> dict[str, Series]:
    """OECD SDMX csv -> {country: Series} (one measure per query)."""
    lines = _get(url).strip().splitlines()
    hdr = lines[0].split(",")
    ia, it, iv = hdr.index("REF_AREA"), hdr.index("TIME_PERIOD"), hdr.index("OBS_VALUE")
    rows = [l.split(",") for l in lines[1:]]
    out = {}
    for code, c in C.OECD_CODES.items():
        r = [x for x in rows if x[ia] == code]
        out[c] = Series(c, _dates([x[it] for x in r]), _num([x[iv] for x in r])) if r else None
    return out


def oecd_cpi() -> dict[str, Series]:
    return oecd(C.OECD_CPI)


def eurostat_hicp(geo: str) -> Series:
    d = json.loads(_get(C.EUROSTAT_HICP.format(geo)))
    t = d["dimension"]["time"]["category"]["index"]
    per = sorted(t, key=t.get)
    v = np.array([d["value"].get(str(t[p]), np.nan) for p in per], float)
    return Series(geo, _dates(per), v)


def hicp(c: str, key: str) -> Series:
    old = ecb(key)
    try:
        new = eurostat_hicp(c)
        new_part = new.dates > old.dates[-1]
        return Series(c, np.concatenate([old.dates, new.dates[new_part]]),
                      np.concatenate([old.values, new.values[new_part]]))
    except Exception as e:
        print(f"  ! Eurostat HICP {c}: {e}")
        return old


def oecd_eo(measure: str) -> dict[str, Series]:
    """OECD Economic Outlook annual series; annual obs placed mid-year."""
    out = oecd(C.OECD.format(C.OECD_EO.format(measure)).replace("1990-01", "1990"))
    for c, s_ in out.items():
        if s_ is not None:
            s_.dates = s_.dates + np.timedelta64(181, "D")
    return out


SOURCES = {"yahoo": yahoo, "fred": fred, "ecb": ecb, "boe": boe, "buba": bundesbank, "mof": mof}


def fetch(src_key: tuple[str, str]) -> Series:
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


# ============================================================== build panels
def basket_index(prices: list[Series], grid: np.ndarray) -> np.ndarray:
    """Equal-weight total-return index of a bank basket (rebased to 100)."""
    p = align({s.name: s for s in prices if s is not None}, grid, ffill_limit=5)
    rets = []
    for v in p.cols.values():
        r = np.full(len(v), np.nan)
        r[1:] = v[1:] / v[:-1] - 1
        r[np.abs(r) > 0.5] = np.nan  # bad ticks / splits not adjusted
        rets.append(r)
    R = np.vstack(rets)
    n = (~np.isnan(R)).sum(0)
    avg = np.where(n > 0, np.nansum(R, 0) / np.maximum(n, 1), np.nan)
    started = np.cumsum(n > 0) > 0
    idx = np.where(started, 100 * np.cumprod(np.where(np.isnan(avg), 0, avg) + 1), np.nan)
    return idx


def build(force: bool = False, verbose: bool = True) -> tuple[Panel, Panel]:
    if force:
        for f in RAW.glob("*.txt"): f.unlink()
    log = print if verbose else (lambda *a: None)

    log("• yields")
    my = _pmap(fetch, C.MONTHLY_YIELDS)
    dy = _pmap(fetch, {**C.DAILY_YIELDS, **C.EXTRA_DAILY})
    log("• stress indicators (ECB CISS, bank equities)")
    ciss = _pmap(ecb, C.CISS)
    tickers = sorted({t for v in C.BANKS.values() for t in v})
    px = _pmap(yahoo, {t: t for t in tickers})
    log("• macro")
    mac = _pmap(lambda f: f(), {"cpi": oecd_cpi, "unemp": lambda: oecd(C.OECD.format(C.OECD_UNEMP)),
                                "short": lambda: oecd(C.OECD.format(C.OECD_SHORT)),
                                "debt": lambda: oecd_eo(C.EO_DEBT), "gdp": lambda: oecd_eo(C.EO_GDP),
                                "cpi_eo": lambda: oecd_eo(C.EO_CPI),
                                "hicp": lambda: {c: hicp(c, k) for c, k in C.ECB_HICP.items()}})

    # ---------------------------------------------------------- daily panel
    today = np.datetime64("today", "D")
    grid = np.arange(np.datetime64("1990-01-01"), today + 1)
    grid = grid[np.is_busday(grid)]
    D = align({f"{c} 10Y": s for c, s in dy.items() if c in C.DAILY_YIELDS}, grid, ffill_limit=3)
    for k, s in align({"US 30Y": dy["US30Y"], "JP 30Y": dy["JP30Y"]}, grid, 3).cols.items(): D[k] = s
    for c, s in align({f"CISS {c}": s for c, s in ciss.items()}, grid, 3).cols.items(): D[c] = s
    for c, tks in C.BANKS.items():
        D[f"BANKS {c}"] = basket_index([px[t] for t in tks], grid)
    last = max(np.flatnonzero(~np.isnan(D[f"{c} 10Y"]))[-1] for c in C.DAILY_YIELDS)
    D = Panel(D.dates[: last + 1], {k: v[: last + 1] for k, v in D.cols.items()})

    # ---------------------------------------------------------- monthly panel
    mgrid = np.arange(np.datetime64("1990-01"), today.astype("datetime64[M]") + 1)
    mg = mgrid.astype("datetime64[D]")
    M = align({f"{c} 10Y": s for c, s in my.items()}, mg)
    # extend monthly yields with monthly means of daily data where monthly lags
    for c in C.DAILY_YIELDS:
        dm = align({"x": Series("x", D.dates, D[f"{c} 10Y"]).to_monthly("mean")}, mg)["x"]
        if f"{c} 10Y" not in M:
            M[f"{c} 10Y"] = dm; continue
        m = M[f"{c} 10Y"]
        lastm = np.flatnonzero(~np.isnan(m))[-1]
        tail = np.arange(len(m)) > lastm
        m[tail] = dm[tail]
    for k in ("US 30Y", "JP 30Y"):
        M[k] = align({"x": Series("x", D.dates, D[k]).to_monthly("mean")}, mg)["x"]
    for c in C.CISS:
        M[f"CISS {c}"] = align({"x": Series("x", D.dates, D[f"CISS {c}"]).to_monthly("mean")}, mg)["x"]
    for c in C.BANKS:
        M[f"BANKS {c}"] = align({"x": Series("x", D.dates, D[f"BANKS {c}"]).to_monthly("last")}, mg)["x"]
    # realised vol of bank basket (annualised, from daily returns within month)
    for c in C.BANKS:
        b = D[f"BANKS {c}"]
        r = np.full(len(b), np.nan); r[1:] = np.log(b[1:] / b[:-1])
        ok = ~np.isnan(r)
        mm = D.dates[ok].astype("datetime64[M]")
        u, inv = np.unique(mm, return_inverse=True)
        vol = np.sqrt(np.bincount(inv, r[ok] ** 2) / np.bincount(inv) * 252)
        M[f"BANKVOL {c}"] = align({"x": Series("x", u.astype("datetime64[D]"), vol)}, mg)["x"]

    # macro: monthly series ffilled; annual IMF series interpolated between mid-years.
    # Annual EO values for the current year are projections -> used only up to today.
    for c in C.COUNTRIES:
        M[f"UNEMP {c}"] = align({"x": mac["unemp"][c]}, mg, ffill_limit=3)["x"]
        # short rate: OECD 3M interbank (publication lags a few months -> bridge 8m)
        M[f"POLICY {c}"] = align({"x": mac["short"][c]}, mg, ffill_limit=8)["x"]
        cpi = (mac["hicp"] or {}).get(c) or mac["cpi"][c]
        cm = align({"x": cpi}, mg, ffill_limit=3)["x"]
        eo = mac["cpi_eo"][c] if mac["cpi_eo"] else None
        if eo is not None:  # extend a stale monthly CPI with the EO annual path
            keep = eo.dates <= np.datetime64(f"{today.astype('datetime64[Y]')}-12-31")
            ea = align({"x": Series("e", eo.dates[keep], eo.values[keep])}, mg, interpolate=True)["x"]
            lastm = np.flatnonzero(~np.isnan(cm))[-1]
            cm[lastm + 1:] = ea[lastm + 1:]
        M[f"CPI {c}"] = cm
        for k, src in (("DEBT", "debt"), ("GDP", "gdp")):
            s_ = mac[src][c]
            keep = s_.dates <= np.datetime64(f"{today.astype('datetime64[Y]')}-12-31")
            M[f"{k} {c}"] = align({"x": Series(k, s_.dates[keep], s_.values[keep])}, mg, interpolate=True)["x"]
    # euro-area policy rate before ECB DFR history (1999) is meaningless -> NaN ok

    out = ROOT / "data"
    M.save(out / "panel_monthly.npz"); D.save(out / "panel_daily.npz")
    log(f"• saved monthly panel {M.dates[0]}..{M.dates[-1]} ({len(M.cols)} cols), "
        f"daily panel {D.dates[0]}..{D.dates[-1]} ({len(D.cols)} cols)")
    return M, D


def load(refresh: bool = False) -> tuple[Panel, Panel]:
    out = ROOT / "data"
    fm, fd = out / "panel_monthly.npz", out / "panel_daily.npz"
    if refresh or not fm.exists() or time.time() - fm.stat().st_mtime > CACHE_HOURS * 3600:
        return build()
    return Panel.load(fm), Panel.load(fd)
