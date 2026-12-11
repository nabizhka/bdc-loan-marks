"""Phase 8 section 12, second item: the one-factor Gaussian copula in the large-pool limit.

Pool loss at horizon T given the factor Z (O'Kane 2008, section 16.2):
    L(Z) = lgd * Phi((C - sqrt(rho) Z) / sqrt(1 - rho)),   C = Phi^-1(p)
Tranche [a, d] expected loss is E[min(max(L - a, 0), d - a)] / (d - a), computed here with
a fine quadrature over Z and, for checking, with O'Kane's closed form through the
bivariate normal: E[min(L, K)] = lgd * Phi2(C, -A(K), -sqrt(rho)) + K * Phi(A(K)).
Rules: docs/preregistration.md, Phase 8 section 12.
"""
from __future__ import annotations

import numpy as np
from scipy import optimize, stats

# Fine trapezoid grid on the factor: the payoff has a kink, which Gauss-Hermite handles badly.
_NODES = np.linspace(-9.0, 9.0, 18001)
_WEIGHTS = np.exp(-0.5 * _NODES**2)
_WEIGHTS[[0, -1]] *= 0.5
_WEIGHTS = _WEIGHTS / _WEIGHTS.sum()


def pool_loss(z: np.ndarray, p: float, rho: float, lgd: float) -> np.ndarray:
    """Large-pool loss fraction conditional on factor values z."""
    if rho <= 0:
        return np.full_like(np.asarray(z, float), lgd * p)
    c = stats.norm.ppf(p)
    return lgd * stats.norm.cdf((c - np.sqrt(rho) * z) / np.sqrt(1 - rho))


def tranche_el(a: float, d: float, p: float, rho: float, lgd: float) -> float:
    """Expected loss of tranche [a, d] as a fraction of its width, by quadrature."""
    loss = pool_loss(_NODES, p, rho, lgd)
    return float(_WEIGHTS @ (np.clip(loss - a, 0.0, d - a)) / (d - a))


def _emin(k: float, p: float, rho: float, lgd: float) -> float:
    """E[min(L, k)] in closed form (O'Kane 2008, section 16.2.2)."""
    if k <= 0:
        return 0.0
    if k >= lgd:
        return lgd * p
    b = np.sqrt(rho)
    c = stats.norm.ppf(p)
    big_a = (c - np.sqrt(1 - rho) * stats.norm.ppf(k / lgd)) / b
    cov = np.array([[1.0, -b], [-b, 1.0]])
    phi2 = stats.multivariate_normal.cdf([c, -big_a], mean=[0.0, 0.0], cov=cov,
                                         abseps=1e-10, releps=1e-10)
    return float(lgd * phi2 + k * stats.norm.cdf(big_a))


def tranche_el_closed(a: float, d: float, p: float, rho: float, lgd: float) -> float:
    """Closed-form check of tranche_el, for 0 < rho < 1."""
    return (_emin(d, p, rho, lgd) - _emin(a, p, rho, lgd)) / (d - a)


def loss_rate(el: float, t: float) -> float:
    """Expected tranche loss to t as a loss rate per year: -ln(1 - el) / t."""
    return float(-np.log1p(-min(el, 1 - 1e-12)) / t)


def implied_corr(target: float, a: float, p: float, lgd: float, t: float, d: float = 1.0,
                 lo: float = 1e-4, hi: float = 0.99, grid: int = 200) -> list[float]:
    """Every rho in (lo, hi) whose tranche [a, d] loss rate equals target (none, one or two)."""
    rs = np.linspace(lo, hi, grid)
    f = np.array([loss_rate(tranche_el(a, d, p, r, lgd), t) - target for r in rs])
    roots = []
    for i in np.flatnonzero(np.sign(f[:-1]) * np.sign(f[1:]) < 0):
        roots.append(float(optimize.brentq(
            lambda r: loss_rate(tranche_el(a, d, p, r, lgd), t) - target,
            rs[i], rs[i + 1], xtol=1e-8)))
    return roots


def simulate_pool(n: int, p: float, rho: float, lgd: float, reps: int,
                  seed: int) -> np.ndarray:
    """Finite-pool losses: n names, one Gaussian factor, reps scenarios (for the check)."""
    rng = np.random.Generator(np.random.PCG64(seed))
    c = stats.norm.ppf(p)
    z = rng.standard_normal(reps)
    pz = stats.norm.cdf((c - np.sqrt(rho) * z) / np.sqrt(1 - rho)) if rho > 0 else np.full(reps, p)
    return lgd * rng.binomial(n, pz) / n


def implied_lgd(target: float, a: float, p: float, rho: float, t: float,
                d: float = 1.0) -> float:
    """Loss given default at which tranche [a, d] has loss rate target; NaN if none up to 1.
    Below lgd = a the tranche cannot lose, so the search runs on (a, 1]."""
    def f(lgd: float) -> float:
        return loss_rate(tranche_el(a, d, p, rho, lgd), t) - target
    if a >= 1 or f(1.0) < 0:
        return float("nan")
    return float(optimize.brentq(f, a, 1.0, xtol=1e-8))
