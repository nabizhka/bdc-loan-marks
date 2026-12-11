"""Mark-implied flat default intensity for a floating-rate loan (proposal, value equation).

M(h) = sum_i (f_i + s) D_i D(t_i) P(t_i) + D(T) P(T) + R sum_m D(u_m) [P(u_{m-1}) - P(u_m)]

with P(t) = exp(-h t). Forwards come from the same curve, so f_i D_i D(t_i) equals
D(t_{i-1}) - D(t_i) and no explicit forward is needed. Coupons run back from maturity in
quarter steps (the first period is a stub from today), defaults fall on a monthly grid, and the
rate floor is ignored. At h = 0 the value is 1 + s * annuity.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from src.mf772 import prereg
from src.mf772.curves import discount


@dataclass
class Legs:
    """Pre-computed cash-flow pieces for a block of loans (rows padded with zeros)."""

    t_cpn: np.ndarray     # coupon times
    float_leg: np.ndarray  # D(t_{i-1}) - D(t_i)
    fixed_leg: np.ndarray  # accrual * D(t_i)
    d_mat: np.ndarray     # D(T)
    mat: np.ndarray       # T
    u: np.ndarray         # default grid, u_0 = 0 first column
    d_u: np.ndarray       # D(u_m) for m >= 1
    mask_u: np.ndarray    # valid default steps


def legs(z: np.ndarray, ttm: np.ndarray) -> Legs:
    """Build the coupon and default grids for loans with zero rows z and maturities ttm."""
    ttm = np.asarray(ttm, dtype=float)
    step = 1.0 / prereg.COUPONS_PER_YEAR
    n_c = np.ceil(ttm / step - 1e-9).astype(int)
    k = np.arange(n_c.max())[None, :]
    t_c = ttm[:, None] - step * (n_c[:, None] - 1 - k)      # ascending, last = T
    ok_c = k < n_c[:, None]
    t_c = np.where(ok_c, t_c, ttm[:, None])
    t_prev = np.concatenate([np.zeros((len(ttm), 1)), t_c[:, :-1]], axis=1)
    t_prev = np.where(ok_c, np.maximum(t_prev, 0.0), ttm[:, None])
    d_c, d_p = discount(z, t_c), discount(z, t_prev)
    float_leg = np.where(ok_c, d_p - d_c, 0.0)
    fixed_leg = np.where(ok_c, (t_c - t_prev) * d_c, 0.0)
    n_m = np.ceil(ttm * prereg.DEFAULT_GRID_PER_YEAR - 1e-9).astype(int)
    j = np.arange(n_m.max() + 1)[None, :]
    u = ttm[:, None] * np.minimum(j, n_m[:, None]) / n_m[:, None]
    d_u = discount(z, u[:, 1:])
    mask_u = j[:, 1:] <= n_m[:, None]
    d_mat = discount(z, ttm[:, None])[:, 0]
    return Legs(t_c, float_leg, fixed_leg, d_mat, ttm, u, d_u, mask_u)


def value(lg: Legs, h: np.ndarray, spread: np.ndarray, rec: np.ndarray,
          prepay: float = 0.0) -> np.ndarray:
    """Loan value per unit of face at flat intensity h (one h per row). With prepay > 0 the loan
    also repays at par at that constant rate (Phase 8 section 5); prepay = 0 is the Phase 3 path."""
    if prepay:
        return _value_prepay(lg, np.asarray(h, dtype=float), spread, rec, prepay)
    h = np.asarray(h, dtype=float)[:, None]
    p_c = np.exp(-h * lg.t_cpn)
    coupons = ((lg.float_leg + spread[:, None] * lg.fixed_leg) * p_c).sum(axis=1)
    p_u = np.exp(-h * lg.u)
    dp = (p_u[:, :-1] - p_u[:, 1:]) * lg.mask_u
    recovery = rec * (lg.d_u * dp).sum(axis=1)
    return coupons + lg.d_mat * np.exp(-h[:, 0] * lg.mat) + recovery


def _value_prepay(lg: Legs, h: np.ndarray, spread: np.ndarray, rec: np.ndarray,
                  prepay: float) -> np.ndarray:
    """Value with default at h and repayment at par at `prepay`, independent; a grid step's
    leaving probability splits h / (h + prepay) to default, the rest to repayment."""
    tot = (h + prepay)[:, None]
    p_c = np.exp(-tot * lg.t_cpn)
    coupons = ((lg.float_leg + spread[:, None] * lg.fixed_leg) * p_c).sum(axis=1)
    p_u = np.exp(-tot * lg.u)
    leave = ((p_u[:, :-1] - p_u[:, 1:]) * lg.mask_u * lg.d_u).sum(axis=1)
    share_d = h / (h + prepay)
    return (coupons + lg.d_mat * np.exp(-tot[:, 0] * lg.mat)
            + leave * (rec * share_d + (1 - share_d)))


def solve(lg: Legs, mark: np.ndarray, spread: np.ndarray,
          rec: np.ndarray, prepay: float = 0.0) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Flat h with value(h) = mark, by bisection on [0, H_MAX].

    Returns (h, censored, capped): censored where the mark is at or above the default-free
    value (h set to 0), capped where it is at or below value(H_MAX) (h set to H_MAX).
    """
    n = len(mark)
    rec = np.broadcast_to(np.asarray(rec, dtype=float), (n,))
    lo, hi = np.zeros(n), np.full(n, prereg.H_MAX)
    v0 = value(lg, lo, spread, rec, prepay)
    vmax = value(lg, hi, spread, rec, prepay)
    censored, capped = mark >= v0, mark <= vmax
    for _ in range(prereg.BISECTION_STEPS):
        mid = 0.5 * (lo + hi)
        above = value(lg, mid, spread, rec, prepay) > mark      # value falls in h
        lo = np.where(above, mid, lo)
        hi = np.where(above, hi, mid)
    h = 0.5 * (lo + hi)
    h = np.where(censored, 0.0, np.where(capped, prereg.H_MAX, h))
    return h, censored, capped


def solve_blocks(z: np.ndarray, ttm: np.ndarray, mark: np.ndarray, spread: np.ndarray,
                 rec: np.ndarray, block: int = 4000, prepay: float = 0.0
                 ) -> tuple[np.ndarray, ...]:
    """solve() over blocks sorted by maturity, so padding stays short. Order is preserved."""
    order = np.argsort(ttm, kind="mergesort")
    rec = np.broadcast_to(np.asarray(rec, dtype=float), mark.shape)
    out = [np.empty(len(mark)), np.empty(len(mark), bool), np.empty(len(mark), bool)]
    for start in range(0, len(order), block):
        idx = order[start:start + block]
        res = solve(legs(z[idx], ttm[idx]), mark[idx], spread[idx], rec[idx], prepay)
        for o, r in zip(out, res, strict=True):
            o[idx] = r
    return tuple(out)
