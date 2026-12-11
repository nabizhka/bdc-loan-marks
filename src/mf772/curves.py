"""Zero curve as of a date, from the GSW columns of market_daily."""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.mf772db.models import GSW

TENORS = np.array(sorted(GSW), dtype=float)
COLUMNS = [GSW[k] for k in sorted(GSW)]


def zero_rows(market: pd.DataFrame, dates: pd.Series) -> np.ndarray:
    """GSW zero yields (fraction, continuous) on or before each date, one row per date."""
    m = market[["date", *COLUMNS]].dropna(subset=COLUMNS).sort_values("date")
    m["date"] = pd.to_datetime(m["date"]).astype("datetime64[ns]")
    want = pd.DataFrame({"date": pd.to_datetime(dates).astype("datetime64[ns]").to_numpy(),
                         "row": np.arange(len(dates))})
    got = pd.merge_asof(want.sort_values("date"), m, on="date", direction="backward")
    got = got.sort_values("row")
    if got[COLUMNS].isna().any().any():
        raise ValueError("a date falls before the first GSW observation")
    return got[COLUMNS].to_numpy() / 100.0


def zero_at(z: np.ndarray, t: np.ndarray) -> np.ndarray:
    """Interpolate zero yields linearly in maturity, flat outside 1 to 30 years.

    z is rows x tenors, t is rows x times. Below one year the curve is held at the 1-year
    yield, a stated simplification (GSW has no shorter tenor in our pull).
    """
    tc = np.clip(t, TENORS[0], TENORS[-1])
    hi = np.clip(np.searchsorted(TENORS, tc, side="left"), 1, len(TENORS) - 1)
    lo = hi - 1
    w = (tc - TENORS[lo]) / (TENORS[hi] - TENORS[lo])
    zl = np.take_along_axis(z, lo, axis=1)
    zh = np.take_along_axis(z, hi, axis=1)
    return zl * (1 - w) + zh * w


def discount(z: np.ndarray, t: np.ndarray) -> np.ndarray:
    """Discount factor exp(-z(t) t)."""
    return np.exp(-zero_at(z, t) * t)
