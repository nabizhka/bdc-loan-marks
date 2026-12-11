"""Discrete-time logit hazard for the first non-accrual (Shumway 2001), clustered by borrower.

Pr(NA at t+k | at risk) = Lambda(a_t + a_f + b log lambda-Q_t + g'X_t). Rows in a fixed-effect
level or category with zero events (or only events) leave the fit first: they carry no
information on b and make the logit diverge. The count of rows dropped is returned.
"""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy.stats import rankdata


def auc(y: np.ndarray, score: np.ndarray) -> float:
    """Area under the ROC curve via the rank-sum identity (ties get average ranks)."""
    pos = y == 1
    n1, n0 = int(pos.sum()), int((~pos).sum())
    if n1 == 0 or n0 == 0:
        return float("nan")
    r = rankdata(score)
    return float((r[pos].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def drop_empty(d: pd.DataFrame, y: str, cats: list[str], dummies: list[str]) -> pd.DataFrame:
    """Remove rows in any category level, or with any dummy = 1, whose outcome never varies
    (zero events, or every row an event): its effect runs to infinity and says nothing on b."""
    while True:
        keep = pd.Series(True, index=d.index)
        for c in cats:
            mean = d.groupby(c)[y].transform("mean")
            keep &= (mean > 0) & (mean < 1)
        for c in dummies:
            on = d[c].astype(bool)
            m = d.loc[on, y].mean() if on.any() else 0.5
            keep &= ~(on & ((m == 0) | (m == 1)))
        if keep.all():
            return d
        d = d[keep]


def design_matrix(d: pd.DataFrame, x: str, cats: list[str], dummies: list[str],
                  numeric: list[str], bases: dict[str, str] | None = None) -> pd.DataFrame:
    """Constant, `x`, the dummies that are ever 1, numeric controls, then one dummy per
    category level other than the base (the given base if present, else the first level)."""
    parts = [pd.Series(1.0, index=d.index, name="const"), d[x].astype(float)]
    parts += [d[c].astype(float) for c in dummies if d[c].astype(bool).any()]
    parts += [d[c].astype(float) for c in numeric]
    for c in cats:
        lv = d[c].astype(str)
        base = (bases or {}).get(c)
        levels = sorted(lv.unique())
        ref = base if base in levels else levels[0]
        dm = pd.get_dummies(lv, prefix=c, dtype=float).drop(columns=f"{c}_{ref}")
        parts.append(dm)
    return pd.concat(parts, axis=1)


def fit(d: pd.DataFrame, y: str, x: str, cats: list[str], dummies: list[str],
        numeric: list[str], cluster: str | list[str], bases: dict[str, str] | None = None) -> dict:
    """Fit the logit; report b on `x` with clustered SE, plus size, events and AUC."""
    n_in = len(d)
    d = drop_empty(d, y, cats, dummies)
    design = design_matrix(d, x, cats, dummies, numeric, bases)
    if isinstance(cluster, str):
        groups = pd.factorize(d[cluster])[0]
    else:   # two-way clusters: statsmodels takes a two-column group array
        groups = np.column_stack([pd.factorize(d[c])[0] for c in cluster])
    model = sm.Logit(d[y].to_numpy(float), design)
    kw = {"disp": 0, "cov_type": "cluster", "cov_kwds": {"groups": groups}}
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        try:
            res, how = model.fit(method="newton", maxiter=100, **kw), "newton"
        except np.linalg.LinAlgError:     # a singular Hessian on the way: start from BFGS
            start = model.fit(method="bfgs", maxiter=5000, disp=0).params
            res = model.fit(start_params=start, method="newton", maxiter=100, **kw)
            how = "bfgs then newton"
    b, se = float(res.params[x]), float(res.bse[x])
    sd = float(d[x].std())
    yy = d[y].to_numpy(float)
    return {"beta": b, "se": se, "z": b / se, "p": float(res.pvalues[x]),
            "ci_lo": b - 1.96 * se, "ci_hi": b + 1.96 * se,
            "odds_ratio_per_sd": float(np.exp(b * sd)), "sd_x": sd,
            "rows": len(d), "events": int(yy.sum()), "rows_dropped_empty": n_in - len(d),
            "clusters": int((groups if groups.ndim == 1 else groups[:, 0]).max() + 1),
            "params": design.shape[1],
            "auc_model": auc(yy, res.predict(design)), "auc_x_alone": auc(yy, d[x].to_numpy()),
            "converged": bool(res.mle_retvals.get("converged", False)), "method": how,
            "warnings": "; ".join(sorted({type(w.message).__name__ for w in caught}))}
