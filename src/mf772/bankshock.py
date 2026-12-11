"""H6: bank returns and CDS on a fund shock, scaled by lending to non-banks.

weekly_returns()    daily % total returns compounded to weeks ending Friday
fund_index()        listed-fund weekly return, weighted by last week's market value
orthogonal_shock()  residual of the fund index on market and bank indices, unit SD
exposure()          latest public Y-9C ratio, winsorized and in pooled-SD units
panel()             bank-week rows with the outcome, shock, exposure and controls
design()            y, X (interaction first), week clusters, after absorbing bank and week
Rules: docs/preregistration.md, the bank section.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import absorb, prereg


def _friday(d: pd.Series) -> pd.Series:
    return pd.to_datetime(d).dt.to_period("W-FRI").dt.end_time.dt.normalize()


def weekly_returns(md: pd.DataFrame, cols: tuple[str, ...]) -> pd.DataFrame:
    d = md[["date", *cols]].dropna(subset=list(cols), how="all").copy()
    d["week"] = _friday(d["date"])
    g = d.groupby("week")[list(cols)]
    out = g.apply(lambda x: (1 + x / 100).prod(min_count=1) - 1)
    return out.reset_index()


def fund_index(fw: pd.DataFrame) -> pd.DataFrame:
    d = fw[["ticker", "week", "ret_week", "mktcap_usd"]].sort_values(["ticker", "week"]).copy()
    d["w"] = d.groupby("ticker")["mktcap_usd"].shift(1)
    d = d.dropna(subset=["ret_week", "w"])
    d = d[d["w"] > 0]
    g = d.assign(rw=d["ret_week"] * d["w"]).groupby("week")
    return pd.DataFrame({"week": g.size().index, "fund_ret": (g["rw"].sum() / g["w"].sum()).values,
                         "funds": g.size().values})


def orthogonal_shock(y: pd.Series, Z: pd.DataFrame) -> tuple[pd.Series, np.ndarray]:
    """Residual of y on [1, Z] over rows where all are present, scaled to SD 1."""
    ok = y.notna() & Z.notna().all(axis=1)
    A = np.column_stack([np.ones(ok.sum()), Z[ok].to_numpy(float)])
    b, *_ = np.linalg.lstsq(A, y[ok].to_numpy(float), rcond=None)
    e = y[ok].to_numpy(float) - A @ b
    return pd.Series(e / e.std(ddof=1), index=y[ok].index), b


def _winsor_sd(x: pd.Series) -> pd.Series:
    lo, hi = x.quantile(list(prereg.H6_WINSOR))
    w = x.clip(lo, hi)
    return w / w.std(ddof=1)


def exposure(bw: pd.DataFrame) -> pd.DataFrame:
    """e (base), e_rank (within Y-9C quarter percentile) and e_loans (over total loans)."""
    d = bw[["permno", "week", "y9c_qdate", "nbfi_to_tier1", "nbfi_loans", "total_loans"]].copy()
    d["e"] = _winsor_sd(d["nbfi_to_tier1"])
    d["e_rank"] = d.groupby("y9c_qdate")["nbfi_to_tier1"].rank(pct=True)
    d["e_loans"] = _winsor_sd(d["nbfi_loans"] / d["total_loans"])
    return d[["permno", "week", "e", "e_rank", "e_loans"]]


def panel(bw: pd.DataFrame, shock: pd.DataFrame) -> pd.DataFrame:
    """shock: week, s (and s_lead). Adds r (winsorized), r_raw, r2 (two-week), dcds, controls."""
    d = bw[bw["days"] >= prereg.H6_MIN_DAYS].sort_values(["permno", "week"]).copy()
    d = d.merge(exposure(bw), on=["permno", "week"], how="left")
    g = d.groupby("permno")
    gap = g["week"].diff().dt.days
    nxt = g["week"].shift(-1)
    d["log_mc_lag"] = np.where(gap == 7, g["log_mktcap"].shift(1), np.nan)
    d["r_raw"] = d["ret_week"]
    lo, hi = d["ret_week"].quantile(list(prereg.H6_WINSOR))
    d["r"] = d["ret_week"].clip(lo, hi)
    d["r2"] = np.where((nxt - d["week"]).dt.days == 7,
                       (1 + d["ret_week"]) * (1 + g["ret_week"].shift(-1)) - 1, np.nan)
    d["dcds"] = np.where(gap == 7, d["cds5y_bp"] - g["cds5y_bp"].shift(1), np.nan)
    d["loans_assets"] = d["total_loans"] / d["total_assets"]
    return d.merge(shock, on="week", how="inner")


def design(d: pd.DataFrame, y: str, e: str = "e", s: str = "s",
           extra: tuple[str, ...] = ()) -> dict:
    """Interaction s*e first, then e, s*log_mc_lag and s*extra; bank and week absorbed."""
    cols = [y, s, e, "log_mc_lag", *extra]
    x = d.dropna(subset=cols)
    X = np.column_stack([x[s] * x[e], x[e], x[s] * x["log_mc_lag"],
                         *[x[s] * x[c] for c in extra]])
    yy = x[y].to_numpy(float)
    bank, week = x["permno"].to_numpy(), x["week"].to_numpy()
    Z = absorb.demean(np.column_stack([yy, X]), bank, week)
    return {"y": Z[:, 0], "X": Z[:, 1:], "groups": week, "bank": bank,
            "df_absorbed": absorb.n_effects(bank, week), "n": len(x),
            "banks": int(x["permno"].nunique()), "weeks": int(x["week"].nunique()),
            "rows": x[["permno", "week"]]}
