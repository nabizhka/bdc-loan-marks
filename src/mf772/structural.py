"""Merton asset solve and Black-Cox breach probability of the asset-coverage limit.

Merton: E = A N(d1) - L e^{-rT} N(d2) and sigma_E E = N(d1) sigma_A A, solved for (A, sigma_A).
Breach: the risk-neutral probability that A, a GBM with log drift mu = r - delta - sigma_A^2/2,
touches the barrier B within T (proposal, breach equation). The payout rate delta is included because BDCs pay out about
10% a year.
"""
from __future__ import annotations

import warnings

import numpy as np
from scipy.optimize import fsolve
from scipy.stats import norm


def merton_equity(a: float, sa: float, liab: float, r: float, t: float) -> tuple[float, float]:
    """Equity value and equity vol implied by assets a with vol sa."""
    s = sa * np.sqrt(t)
    d1 = (np.log(a / liab) + (r + sa ** 2 / 2) * t) / s
    d2 = d1 - s
    e = a * norm.cdf(d1) - liab * np.exp(-r * t) * norm.cdf(d2)
    return float(e), float(norm.cdf(d1) * sa * a / e)


def merton_solve(e: float, se: float, liab: float, r: float, t: float) -> tuple[float, float, bool]:
    """(A, sigma_A, ok) from equity e and equity vol se (fraction)."""
    def eqs(x: np.ndarray) -> list[float]:
        a, sa = x
        if a <= 0 or sa <= 0:
            return [1e6, 1e6]
        e_m, se_m = merton_equity(a, sa, liab, r, t)
        return [(e_m - e) / e, se_m - se]

    guess = [e + liab, se * e / (e + liab)]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        (a, sa), _, flag, _ = fsolve(eqs, guess, full_output=True, xtol=1e-12)
    ok = bool(flag == 1 and a > 0 and sa > 0 and np.max(np.abs(eqs(np.array([a, sa])))) < 1e-8)
    return (float(a), float(sa), ok) if ok else (np.nan, np.nan, False)


def breach_probability(a: float, b: float, sa: float, r: float, delta: float, t: float) -> float:
    """Probability that assets touch barrier b within t; 1 if already at or below it."""
    if not (a > b):
        return 1.0
    mu = r - delta - sa ** 2 / 2
    s = sa * np.sqrt(t)
    x = np.log(b / a)
    reflect = (b / a) ** (2 * mu / sa ** 2)
    return float(norm.cdf((x - mu * t) / s) + reflect * norm.cdf((x + mu * t) / s))


def breach_monte_carlo(a: float, b: float, sa: float, r: float, delta: float, t: float,
                       paths: int, steps: int, rng: np.random.Generator) -> tuple[float, float]:
    """Simulated breach frequency with discrete monitoring and its standard error."""
    mu = r - delta - sa ** 2 / 2
    dt = t / steps
    log_b = np.log(b / a)
    hit = np.zeros(paths, bool)
    x = np.zeros(paths)
    for _ in range(steps):
        x += mu * dt + sa * np.sqrt(dt) * rng.standard_normal(paths)
        hit |= x <= log_b
    p = hit.mean()
    return float(p), float(np.sqrt(p * (1 - p) / paths))
