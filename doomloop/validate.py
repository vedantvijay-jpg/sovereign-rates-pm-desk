"""Pipeline checks: fail loudly on malformed data instead of carrying on quietly.

Three levels:
  * raw series (after each parser): DatetimeIndex, timezone-naive, sorted, unique, float, non-empty
  * built panels (after data.build / on load): the same index rules plus expected columns,
    all-NaN columns and the age of the newest real observation
  * the hand-off to the models (Panel): float64 only

Structural problems (wrong index, duplicates, unsorted, tz-aware, missing columns, empty)
raise DataError. Content problems that can be legitimate (an all-NaN column because a
source is down, data a few days old) are logged as warnings; data/freshness.json and
freshness.py still decide whether the public build may publish.
"""
from __future__ import annotations

import logging

import numpy as np
import pandas as pd

log = logging.getLogger(__name__)


class DataError(RuntimeError):
    """Raised when downloaded or built data is empty or malformed."""


def check_index(idx: pd.Index, name: str) -> None:
    if not isinstance(idx, pd.DatetimeIndex):
        raise DataError(f"{name}: index is {type(idx).__name__}, expected DatetimeIndex")
    if idx.tz is not None:
        raise DataError(f"{name}: index is timezone-aware ({idx.tz}); the pipeline uses naive local dates")
    if idx.hasnans:
        raise DataError(f"{name}: index contains NaT")
    if not idx.is_unique:
        dups = idx[idx.duplicated()].unique()[:5]
        raise DataError(f"{name}: {idx.duplicated().sum()} duplicate dates, e.g. {list(map(str, dups))}")
    if not idx.is_monotonic_increasing:
        raise DataError(f"{name}: index is not sorted ascending")


def check_series(s: pd.Series, name: str, allow_empty: bool = False) -> pd.Series:
    """Validate a parsed source series; returns it unchanged."""
    if s is None:
        raise DataError(f"{name}: no data (None)")
    check_index(s.index, name)
    if not allow_empty and s.dropna().empty:
        raise DataError(f"{name}: parsed to an empty series (source returned no usable rows)")
    if s.dtype != np.float64:
        raise DataError(f"{name}: dtype {s.dtype}, expected float64")
    if not np.isfinite(s.dropna().to_numpy()).all():
        raise DataError(f"{name}: contains inf")
    return s


def check_panel(df: pd.DataFrame, name: str, expected: list[str] | None = None,
                freq: str | None = None) -> pd.DataFrame:
    """Validate a built panel; raises on structure, warns on all-NaN columns."""
    if df.empty or df.shape[1] == 0:
        raise DataError(f"{name}: panel is empty")
    check_index(df.index, name)
    if freq == "MS" and not (df.index == pd.date_range(df.index[0], periods=len(df), freq="MS")).all():
        raise DataError(f"{name}: monthly index has gaps or is not month-start")
    if freq == "B" and (df.index.dayofweek >= 5).any():
        raise DataError(f"{name}: business-day index contains weekend dates")
    if expected:
        missing = [c for c in expected if c not in df.columns]
        if missing:
            raise DataError(f"{name}: missing expected columns {missing[:10]}"
                            + (f" (+{len(missing) - 10} more)" if len(missing) > 10 else ""))
    bad = [c for c in df.columns if not pd.api.types.is_float_dtype(df[c])]
    if bad:
        raise DataError(f"{name}: non-float columns {bad[:10]}")
    if not df.columns.is_unique:
        raise DataError(f"{name}: duplicate column names {list(df.columns[df.columns.duplicated()])}")
    empty = [c for c in df.columns if df[c].isna().all()]
    if empty:
        log.warning("%s: %d all-NaN column(s), a source is probably down: %s", name, len(empty), empty[:10])
    return df


def check_daily_fresh(df: pd.DataFrame, cols: list[str], today: pd.Timestamp | None = None,
                      max_bdays: int = 4, name: str = "daily panel") -> list[str]:
    """Warn if the newest real close of any of `cols` is older than `max_bdays` business days."""
    today = (today or pd.Timestamp.today()).normalize()
    stale = []
    for c in cols:
        last = df[c].last_valid_index() if c in df else None
        age = None if last is None else len(pd.bdate_range(last, today)) - 1
        if age is None or age > max_bdays:
            stale.append(f"{c} (last {last.date() if last is not None else 'never'}, {age} bdays)")
    if stale:
        log.warning("%s: latest data older than %d business days: %s", name, max_bdays, ", ".join(stale))
    return stale
