"""Bond issuer-month panel: filters, the bonds of each issuer's last week in the month, and the
per-group curve fits (run in parallel; results do not depend on the worker count)."""
from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

from src.mf772 import bondcurve, prereg
from src.mf772.curves import zero_rows

KEY = ["permno", "month"]


def select(b: pd.DataFrame, sample: str, strict: bool = True) -> tuple[pd.DataFrame, list]:
    """Pre-registered bond filters. strict=False is the defaulter description: seniority may be
    unknown, a missing coupon frequency is semiannual, and the spread screen is not applied."""
    funnel = [("bond-weeks in sample", int((b["sample"] == sample).sum()))]
    d = b[b["sample"] == sample].copy()
    lo, hi = pd.Timestamp(prereg.BOND_START), pd.Timestamp(prereg.BOND_END)
    d = d[(d["week"] >= lo) & (d["week"] <= hi)]
    funnel.append(("2014 to 2025", len(d)))
    d = d[d["permno"].notna()]
    funnel.append(("linked to a CRSP firm that week", len(d)))
    freq = d["cpn_freq"] if strict else d["cpn_freq"].fillna(prereg.BOND_COUPONS_PER_YEAR)
    d = d[(freq == prereg.BOND_COUPONS_PER_YEAR) & (d["cpn"] > 0)]
    funnel.append(("semiannual, coupon above 0", len(d)))
    if strict:
        d = d[d["seniority"] == "senior unsecured"]
        funnel.append(("senior unsecured", len(d)))
    d = d[d["ttm_years"].between(*prereg.BOND_TTM) & d["price"].between(*prereg.BOND_PRICE)]
    funnel.append(("0.5 to 30 years left, clean price 20 to 150", len(d)))
    if strict:
        d = d[d["spread_gsw_bp"].between(*prereg.BOND_SPREAD_BP)]
        funnel.append(("screening spread -100 to 3,000bp", len(d)))
    d["permno"] = d["permno"].astype(int)
    d["month"] = d["week"].dt.to_period("M").dt.to_timestamp("M")
    last = d.groupby(KEY)["week"].transform("max")
    d = d[d["week"] == last].sort_values([*KEY, "cusip"]).reset_index(drop=True)
    funnel.append(("bonds on the issuer's last week of the month", len(d)))
    funnel.append(("issuer-months", int(d.groupby(KEY).ngroups)))
    return d, funnel


def _fit_one(args: tuple) -> list[dict]:
    z, ttm, cpn, dirty, spread, recoveries, reach = args
    g = bondcurve.group(z, ttm, cpn)
    out = []
    for r in recoveries:
        h0 = np.clip(np.nan_to_num(spread, nan=100.0), 1.0, None) / 1e4 / (1 - r)
        out.append({"recovery": r, **bondcurve.fit(g, dirty, r, h0, reach)})
    return out


def fit_all(d: pd.DataFrame, market: pd.DataFrame, workers: int = 8,
            key: list[str] | None = None, recoveries: tuple[float, ...] = prereg.RECOVERY_GRID,
            reach: float = 0.0) -> pd.DataFrame:
    """Fit every group in d (issuer-month by default) on the recovery grid. One row per
    group x recovery. d must be sorted by the key. reach: see bondcurve.tie_matrix."""
    key = KEY if key is None else key
    z = zero_rows(market, d["week"])
    cpn = d["cpn"].to_numpy(float) / 100
    ttm = d["ttm_years"].to_numpy(float)
    dirty = d["price"].to_numpy(float) / 100 + bondcurve.accrued(ttm, cpn)
    spread = d["spread_gsw_bp"].to_numpy(float)
    codes, keys = pd.factorize(pd.MultiIndex.from_frame(d[key]))
    bounds = np.flatnonzero(np.diff(np.r_[-1, codes, -2]))
    tasks = [(z[a:b], ttm[a:b], cpn[a:b], dirty[a:b], spread[a:b], recoveries, reach)
             for a, b in zip(bounds[:-1], bounds[1:], strict=True)]
    with ProcessPoolExecutor(max_workers=workers) as ex:
        res = list(ex.map(_fit_one, tasks, chunksize=64))
    rows = []
    for k, fits in zip(keys, res, strict=True):
        for f in fits:
            rows.append({**dict(zip(key, k, strict=True)), **f})
    return pd.DataFrame(rows)


def issuer_rating(d: pd.DataFrame) -> pd.DataFrame:
    """Issuer S&P notch that month (the median over its bonds) and its group."""
    r = d.groupby(KEY)["sp_grade_num"].median().round().rename("rating_num").reset_index()
    r["rating_group"] = "unrated"
    for name, (lo, hi) in prereg.RATING_GROUPS.items():
        r.loc[r["rating_num"].between(lo, hi), "rating_group"] = name
    return r
