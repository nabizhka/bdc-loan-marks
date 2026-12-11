"""Realized default intensity for listed firms: a logit hazard at several lags (CRSP months).

Row = firm-month t with covariates X_t. Event at lag j: the firm's last listed month is t + j and
it delists for default. A row is in the lag-j sample if the firm is still listed at t + j (event
or not); exits before t + j, and months past the data end, leave it. One logit per lag in
LP_LAGS; the monthly hazard between lags is interpolated linearly on the logit scale, and
S(T) = prod_{j=1}^{12T} (1 - p_j), lambda-P(T) = -ln S(T) / T.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import statsmodels.api as sm

from src.mf772 import prereg
from src.mf772.hazard import auc


def panel(m: pd.DataFrame, event: str) -> pd.DataFrame:
    """Firm-months with covariates and y_j for every lag (NaN = not observed at that lag)."""
    m = m[~m["spac_name"].astype(bool)].copy()
    young = m.groupby("permno")["young_at_delist"].transform("max").astype(bool)
    m = m[~young]
    m["mi"] = m["month_end"].dt.year * 12 + m["month_end"].dt.month
    m["last_mi"] = m.groupby("permno")["mi"].transform("max")
    m["dflt"] = m.groupby("permno")[event].transform("max").astype(float)
    end = int(m["mi"].max())
    m["log_price_cap"] = np.log(np.minimum(m["price"].abs(), prereg.LP_PRICE_CAP))
    m = m.dropna(subset=list(prereg.LP_COVARIATES))
    for j in prereg.LP_LAGS:
        tgt = (m["mi"] + j).to_numpy()
        last = m["last_mi"].to_numpy()
        y = np.where(tgt < last, 0.0, np.where(tgt == last, m["dflt"].to_numpy(), np.nan))
        m[f"y_{j}"] = np.where(tgt > end, np.nan, y)
    return m.reset_index(drop=True)


def winsor_bounds(d: pd.DataFrame) -> dict[str, tuple[float, float]]:
    lo, hi = prereg.LP_WINSOR
    return {c: (float(d[c].quantile(lo)), float(d[c].quantile(hi)))
            for c in prereg.LP_COVARIATES}


def design(d: pd.DataFrame, bounds: dict[str, tuple[float, float]]) -> pd.DataFrame:
    x = pd.DataFrame({c: d[c].clip(*bounds[c]) for c in prereg.LP_COVARIATES}, index=d.index)
    return sm.add_constant(x, has_constant="add")


def fit_lags(d: pd.DataFrame, bounds: dict[str, tuple[float, float]],
             lags: tuple[int, ...] = prereg.LP_LAGS) -> tuple[dict[int, pd.Series], pd.DataFrame]:
    """One logit per lag, SE clustered by firm. Returns params by lag and a coefficient table."""
    params, rows = {}, []
    for j in lags:
        s = d[d[f"y_{j}"].notna()]
        x, y = design(s, bounds), s[f"y_{j}"].to_numpy(float)
        res = sm.Logit(y, x).fit(method="newton", maxiter=100, disp=0, cov_type="cluster",
                                 cov_kwds={"groups": pd.factorize(s["permno"])[0]})
        params[j] = res.params
        p = res.predict(x)
        for c in x.columns:
            rows.append({"lag_months": j, "term": c, "coef": res.params[c], "se": res.bse[c],
                         "p": res.pvalues[c], "rows": len(s), "events": int(y.sum()),
                         "firms": s["permno"].nunique(), "auc_in_sample": auc(y, p),
                         "converged": bool(res.mle_retvals.get("converged", False))})
    return params, pd.DataFrame(rows)


def monthly_logits(x: pd.DataFrame, params: dict[int, pd.Series], months: int) -> np.ndarray:
    """Linear predictor for months 1..months (rows x months), logit-linear between lags."""
    lags = np.array(sorted(params), dtype=float)
    eta = np.column_stack([x.to_numpy(float) @ params[int(j)].to_numpy(float) for j in lags])
    grid = np.arange(1, months + 1, dtype=float)
    idx = np.clip(np.searchsorted(lags, grid, side="right") - 1, 0, len(lags) - 2)
    w = np.clip((grid - lags[idx]) / (lags[idx + 1] - lags[idx]), 0.0, 1.0)
    return eta[:, idx] * (1 - w) + eta[:, idx + 1] * w


def lambda_p(x: pd.DataFrame, params: dict[int, pd.Series],
             horizons_y: tuple[int, ...] = prereg.BOND_HORIZONS_Y) -> pd.DataFrame:
    """Realized intensity lambda-P(T) and cumulative PD for each row of the design x."""
    eta = monthly_logits(x, params, 12 * max(horizons_y))
    log_surv = np.cumsum(-np.logaddexp(0.0, eta), axis=1)       # ln(1 - sigmoid(eta))
    out = {}
    for t in horizons_y:
        ls = log_surv[:, 12 * t - 1]
        out[f"lp_{t}y"], out[f"pd_{t}y"] = -ls / t, -np.expm1(ls)
    return pd.DataFrame(out, index=x.index)
