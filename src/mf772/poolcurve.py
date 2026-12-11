"""Phase 8 section 11: one piecewise-constant intensity curve per lien and quarter, fitted across
the loans of that cell on their marks.

The value is the loan equation of intensity.py with P(t) = exp(-H(t)), H(t) = sum_p h_p * overlap
of [0, t] with piece p, on the bond pieces [0, 1), [1, 3), [3, inf). With h equal in every piece
it is intensity.value at that flat h. The fit is least squares on the mark, each loan's residual
divided by its risky annuity at its own flat intensity, with the bond tie rule.
"""
from __future__ import annotations

import numpy as np
from scipy.optimize import least_squares

from src.mf772 import prereg
from src.mf772.bondcurve import N_PIECES, overlap, tie_matrix
from src.mf772.intensity import Legs


def value(lg: Legs, h: np.ndarray, spread: np.ndarray, rec: np.ndarray) -> np.ndarray:
    """Value per unit of face of every loan at one piecewise curve h (N_PIECES,)."""
    h = np.asarray(h, dtype=float)
    p_c = np.exp(-overlap(lg.t_cpn) @ h)
    coupons = ((lg.float_leg + spread[:, None] * lg.fixed_leg) * p_c).sum(axis=1)
    p_u = np.exp(-overlap(lg.u) @ h)
    dp = (p_u[:, :-1] - p_u[:, 1:]) * lg.mask_u
    return coupons + lg.d_mat * np.exp(-overlap(lg.mat) @ h) + rec * (lg.d_u * dp).sum(axis=1)


def annuity(lg: Legs, h0: np.ndarray) -> np.ndarray:
    """Risky annuity per unit of spread at each loan's own flat intensity."""
    return (lg.fixed_leg * np.exp(-h0[:, None] * lg.t_cpn)).sum(axis=1)


def fit(lg: Legs, mark: np.ndarray, spread: np.ndarray, rec: np.ndarray, h0: np.ndarray,
        reach: float = prereg.CURVE_ID_REACH_Y) -> dict:
    tie = tie_matrix(lg.mat, reach)
    a = annuity(lg, h0)
    start = np.full(tie.shape[1], float(np.clip(np.median(h0), 1e-3, prereg.H_MAX * 0.9)))

    def res(theta: np.ndarray) -> np.ndarray:
        return (value(lg, tie @ theta, spread, rec) - mark) / a

    out = least_squares(res, start, bounds=(0.0, prereg.H_MAX), method="trf", xtol=1e-12,
                        ftol=1e-12, gtol=1e-12, max_nfev=400)
    h = tie @ out.x
    err = value(lg, h, spread, rec) - mark
    at_bound = bool(np.any(out.x <= 1e-10) or np.any(out.x >= prereg.H_MAX - 1e-10))
    return {**{f"h{p + 1}": float(h[p]) for p in range(N_PIECES)}, "loans": len(mark),
            "n_free": tie.shape[1], "at_bound": at_bound,
            "rmse_pts": float(np.sqrt(np.mean(err ** 2)) * 100),
            "mean_err_pts": float(np.mean(err) * 100), "success": bool(out.success)}


def average(h: np.ndarray, k: int) -> float:
    """The curve's mean intensity over the first k quarters."""
    t = k / 4
    return float(overlap(np.array(t)) @ np.asarray(h, dtype=float) / t)
