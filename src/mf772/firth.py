"""Firth's penalized logit (Firth 1993) and a borrower-resample interval for one slope.

The penalty is the Jeffreys prior, l(b) + 1/2 log|X'WX|. It removes the first-order small-sample
bias of the logit, which matters with rare events (Phase 8 disagreement test, about 57 events),
and the estimate stays finite under separation. The interval is the percentile interval of the
slope over resamples of whole clusters (borrowers) with replacement.
Rules: docs/preregistration.md, change log entry of 2026-11-26.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.linalg import qr as pivoted_qr
from scipy.special import expit

from . import hazard

MAX_STEP = 5.0


def _pen_loglik(eta: np.ndarray, y: np.ndarray, r: np.ndarray) -> float:
    ll = float(np.sum(y * eta - np.logaddexp(0.0, eta)))
    with np.errstate(divide="ignore"):       # a singular R gives -inf: that step is refused
        return ll + float(np.sum(np.log(np.abs(np.diag(r)))))  # 1/2 log|R'R|


def _qr(X: np.ndarray, eta: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    p = expit(eta)
    q, r = np.linalg.qr(np.sqrt(p * (1 - p))[:, None] * X)
    return p, q, r


def fit_firth(X: np.ndarray, y: np.ndarray, maxiter: int = 50, tol: float = 1e-8
              ) -> tuple[np.ndarray, bool, int]:
    """Newton on the modified score X'(y - p + h(1/2 - p)), h the hat diagonal of W^1/2 X,
    with step-halving on the penalized log likelihood. Columns other than the first that are
    constant (a level absent from a resample) or collinear with others are dropped and get
    NaN; a resample whose slope column is dropped returns NaN for it."""
    keep = np.ones(X.shape[1], bool)
    keep[1:] = X[:, 1:].max(0) > X[:, 1:].min(0)
    idx = np.flatnonzero(keep)
    r0, piv = pivoted_qr(X[:, idx], mode="r", pivoting=True)
    dg = np.abs(np.diag(r0))
    rank = int((dg > 1e-9 * dg[0]).sum())
    if rank < len(idx):                      # collinear columns (a resample can make them)
        keep[:] = False
        keep[idx[np.sort(piv[:rank])]] = True
    Xk = X[:, keep]
    b = np.zeros(Xk.shape[1])
    m = min(max(y.mean(), 1e-6), 1 - 1e-6)
    b[0] = np.log(m / (1 - m))
    eta = Xk @ b
    p, q, r = _qr(Xk, eta)
    cur = _pen_loglik(eta, y, r)
    ok, it = False, 0
    while it < maxiter:
        it += 1
        h = np.einsum("ij,ij->i", q, q)
        u = Xk.T @ (y - p + h * (0.5 - p))
        step = np.linalg.solve(r, np.linalg.solve(r.T, u))     # (R'R)^-1 U
        big = np.max(np.abs(step))
        if big < tol:
            ok = True
            break
        if big > MAX_STEP:                   # as logistf: no coordinate moves more than 5
            step = step * (MAX_STEP / big)
        for _ in range(30):                  # halve until the penalized likelihood improves
            nb = b + step
            neta = Xk @ nb
            np_, nq, nr = _qr(Xk, neta)
            new = _pen_loglik(neta, y, nr)
            if np.isfinite(new) and new >= cur - 1e-12:
                break
            step = step / 2
        else:                                # no improving step: stop where it is
            break
        b, eta, p, q, r, cur = nb, neta, np_, nq, nr, new
    out = np.full(X.shape[1], np.nan)
    out[keep] = b
    return out, ok, it


def prepare(d: pd.DataFrame, y: str, x: str, cats: list[str], numeric: list[str],
            cluster: str, bases: dict[str, str] | None = None
            ) -> tuple[np.ndarray, np.ndarray, np.ndarray, int, int]:
    """Same sample and design as hazard.fit: levels with no events leave first. Returns the
    design, outcome, cluster codes, the column of `x` and the rows dropped."""
    d = d[d[y].notna()]                      # censored inside the horizon: not in the sample
    n_in = len(d)
    d = hazard.drop_empty(d, y, cats, [])
    design = hazard.design_matrix(d, x, cats, [], numeric, bases)
    groups = pd.factorize(d[cluster])[0]
    return (design.to_numpy(float), d[y].to_numpy(float), groups,
            int(design.columns.get_loc(x)), n_in - len(d))


def resample_rows(groups: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Row indices of a resample of whole clusters, drawn with replacement."""
    order = np.argsort(groups, kind="stable")
    counts = np.bincount(groups)
    starts = np.concatenate([[0], np.cumsum(counts)[:-1]])
    pick = rng.integers(0, len(counts), len(counts))
    n = counts[pick]
    offs = np.arange(n.sum()) - np.repeat(np.cumsum(n) - n, n)
    return order[np.repeat(starts[pick], n) + offs]


def boot_slopes(X: np.ndarray, y: np.ndarray, groups: np.ndarray, j: int, reps: int,
                rng: np.random.Generator) -> np.ndarray:
    """Firth slope on column j over `reps` cluster resamples; NaN if a resample has no event."""
    out = np.full(reps, np.nan)
    for r in range(reps):
        idx = resample_rows(groups, rng)
        if y[idx].sum() > 0:
            out[r] = fit_firth(X[idx], y[idx])[0][j]
    return out


def fit(d: pd.DataFrame, y: str, x: str, cats: list[str], numeric: list[str], cluster: str,
        bases: dict[str, str] | None, reps: int, rng: np.random.Generator) -> dict:
    """Firth slope on `x`, its percentile interval over `reps` cluster resamples."""
    X, yy, g, j, dropped = prepare(d, y, x, cats, numeric, cluster, bases)
    b, ok, it = fit_firth(X, yy)
    bs = boot_slopes(X, yy, g, j, reps, rng)
    good = bs[~np.isnan(bs)]
    lo, hi = np.quantile(good, [0.025, 0.975])
    p_two = 2 * min((good <= 0).mean(), (good >= 0).mean())
    sd = float(X[:, j].std(ddof=1))           # over the fitted rows, as hazard.fit does
    return {"beta": float(b[j]), "se": float(good.std(ddof=1)), "ci_lo": float(lo),
            "ci_hi": float(hi), "p": float(min(1.0, p_two)),
            "odds_ratio_per_sd": float(np.exp(b[j] * sd)), "sd_x": sd, "rows": len(yy),
            "events": int(yy.sum()), "rows_dropped_empty": dropped, "clusters": int(g.max() + 1),
            "params": X.shape[1], "resamples": reps, "resamples_no_event": int(np.isnan(bs).sum()),
            "converged": ok, "iterations": it, "method": "firth, borrower resample"}
