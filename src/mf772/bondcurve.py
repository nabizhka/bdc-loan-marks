"""Piecewise-constant default intensity per issuer and date from fixed-coupon bond prices.

Bond value per unit of face, recovery of face R at default (the bond version of the loan
equation in intensity.py):

    V(h) = sum_i (c / m) D(t_i) P(t_i) + D(T) P(T) + R sum_k D(u_k) [P(u_{k-1}) - P(u_k)]

with P(t) = exp(-H(t)), H(t) = sum_p h_p * overlap of [0, t] with piece p, pieces [0, 1),
[1, 3), [3, inf). Coupons run back from maturity in 1/m-year steps, so the first is a stub and
the dirty price is clean + (c / m) * the share of the current period already accrued. The fit is
least squares on dirty price, each bond scaled by its risky annuity, with h in [0, H_MAX].
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.optimize import least_squares

from src.mf772 import prereg
from src.mf772.curves import discount

EDGES = np.array([0.0, *prereg.BOND_KNOTS, np.inf])
N_PIECES = len(EDGES) - 1


def overlap(t: np.ndarray) -> np.ndarray:
    """Length of [0, t] inside each piece; shape t.shape + (N_PIECES,)."""
    t = np.asarray(t, dtype=float)[..., None]
    return np.clip(np.minimum(t, EDGES[1:]) - EDGES[:-1], 0.0, None)


def accrued(ttm: np.ndarray, cpn: np.ndarray, m: int = prereg.BOND_COUPONS_PER_YEAR) -> np.ndarray:
    """Accrued interest per unit of face; cpn is the annual coupon as a fraction."""
    step = 1.0 / m
    n_c = np.ceil(np.asarray(ttm) / step - 1e-9)
    return cpn / m * (n_c * step - ttm) / step


@dataclass
class Group:
    """Cash-flow pieces for the bonds of one issuer-date (rows padded with zeros)."""

    cf: np.ndarray        # coupon (+ principal at T) per unit face, bonds x coupon dates
    dcf: np.ndarray       # D(t) at those dates
    ocf: np.ndarray       # overlap at those dates, bonds x dates x pieces
    du: np.ndarray        # D(u_k), k >= 1
    ou: np.ndarray        # overlap at u_k, k = 0..n (bonds x n+1 x pieces)
    mu: np.ndarray        # valid default steps (bonds x n)
    ann_t: np.ndarray     # coupon times for the annuity
    ok_c: np.ndarray      # valid coupon dates
    ttm: np.ndarray


def group(z: np.ndarray, ttm: np.ndarray, cpn: np.ndarray,
          m: int = prereg.BOND_COUPONS_PER_YEAR) -> Group:
    """z: bonds x GSW tenors (fraction); ttm in years; cpn annual fraction."""
    ttm = np.asarray(ttm, dtype=float)
    step = 1.0 / m
    n_c = np.ceil(ttm / step - 1e-9).astype(int)
    k = np.arange(n_c.max())[None, :]
    ok_c = k < n_c[:, None]
    t_c = np.where(ok_c, ttm[:, None] - step * (n_c[:, None] - 1 - k), ttm[:, None])
    cf = np.where(ok_c, cpn[:, None] / m, 0.0)
    last = n_c - 1
    cf[np.arange(len(ttm)), last] += 1.0
    n_m = np.ceil(ttm * prereg.DEFAULT_GRID_PER_YEAR - 1e-9).astype(int)
    j = np.arange(n_m.max() + 1)[None, :]
    u = ttm[:, None] * np.minimum(j, n_m[:, None]) / n_m[:, None]
    return Group(cf, discount(z, t_c), overlap(t_c), discount(z, u[:, 1:]), overlap(u),
                 j[:, 1:] <= n_m[:, None], t_c, ok_c, ttm)


def value_jac(g: Group, h: np.ndarray, rec: float) -> tuple[np.ndarray, np.ndarray]:
    """Value per unit face at piecewise h (N_PIECES,), and dV/dh (bonds x N_PIECES)."""
    pc = np.exp(-g.ocf @ h)
    pu = np.exp(-g.ou @ h)
    w = g.cf * g.dcf * pc
    v = w.sum(axis=1)
    jac = -(w[..., None] * g.ocf).sum(axis=1)
    dp = (pu[:, :-1] - pu[:, 1:]) * g.mu
    v = v + rec * (g.du * dp).sum(axis=1)
    ddp = (-pu[:, :-1, None] * g.ou[:, :-1] + pu[:, 1:, None] * g.ou[:, 1:]) * g.mu[..., None]
    jac = jac + rec * (g.du[..., None] * ddp).sum(axis=1)
    return v, jac


def annuity(g: Group, h0: np.ndarray, m: int = prereg.BOND_COUPONS_PER_YEAR) -> np.ndarray:
    """Risky annuity per unit of coupon rate, flat h0 per bond."""
    pc = np.exp(-h0[:, None] * g.ann_t)
    return (np.where(g.ok_c, g.dcf * pc, 0.0) / m).sum(axis=1)


def tie_matrix(ttm: np.ndarray, reach: float = 0.0) -> np.ndarray:
    """Map free parameters to the pieces: pieces no bond reaches copy the one before, and
    there are never more free pieces than bonds. With reach > 0 (Phase 8 section 7) a piece is
    free only if a bond reaches at least `reach` years past its start."""
    if reach:
        reached = int((ttm.max() >= EDGES[1:-1] + reach).sum()) + 1
    else:
        reached = int(np.searchsorted(EDGES[1:-1], ttm.max(), side="left")) + 1
    n_free = max(1, min(reached, len(ttm), N_PIECES))
    mat = np.zeros((N_PIECES, n_free))
    for p in range(N_PIECES):
        mat[p, min(p, n_free - 1)] = 1.0
    return mat


def fit(g: Group, dirty: np.ndarray, rec: float, h0: np.ndarray, reach: float = 0.0) -> dict:
    """Weighted least squares on dirty price; returns pieces, lambda-Q(T) and fit stats."""
    tie = tie_matrix(g.ttm, reach)
    a = annuity(g, h0)
    start = np.full(tie.shape[1], float(np.clip(np.median(h0), 1e-4, prereg.H_MAX * 0.9)))

    def res(theta: np.ndarray) -> np.ndarray:
        return (value_jac(g, tie @ theta, rec)[0] - dirty) / a

    def jac(theta: np.ndarray) -> np.ndarray:
        return (value_jac(g, tie @ theta, rec)[1] @ tie) / a[:, None]

    out = least_squares(res, start, jac=jac, bounds=(0.0, prereg.H_MAX), method="trf",
                        xtol=1e-12, ftol=1e-12, gtol=1e-12, max_nfev=200)
    h = tie @ out.x
    err = value_jac(g, h, rec)[0] - dirty
    at_bound = bool(np.any(out.x <= 1e-10) or np.any(out.x >= prereg.H_MAX - 1e-10))
    lq = {f"lq_{t}y": float(overlap(np.array(t, float)) @ h / t) for t in prereg.BOND_HORIZONS_Y}
    return {**{f"h{p + 1}": float(h[p]) for p in range(N_PIECES)}, **lq,
            "n_bonds": len(dirty), "n_free": tie.shape[1], "at_bound": at_bound,
            "rmse_price_pts": float(np.sqrt(np.mean(err ** 2)) * 100),
            "rmse_spread_bp": float(np.sqrt(np.mean((err / a) ** 2)) * 1e4),
            "success": bool(out.success)}
