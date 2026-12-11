"""Small-size reruns of the phase-2 solver checks (scripts/mf772_phase2_sim.py)."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.mf772 import intensity, structural  # noqa: E402


def test_intensity_round_trip() -> None:
    rng = np.random.Generator(np.random.PCG64(1))
    n = 500
    z = np.full((n, 8), 0.04)
    ttm = rng.uniform(0.25, 8, n)
    spread = rng.uniform(0.01, 0.12, n)
    rec = np.full(n, 0.6)
    h = rng.uniform(0.001, 0.5, n)
    lg = intensity.legs(z, ttm)
    got, cens, cap = intensity.solve(lg, intensity.value(lg, h, spread, rec), spread, rec)
    assert np.abs(got - h).max() < 1e-8
    assert not cens.any() and not cap.any()


def test_default_free_value_is_one_plus_spread_annuity() -> None:
    z = np.zeros((1, 8))
    lg = intensity.legs(z, np.array([2.0]))
    v = intensity.value(lg, np.zeros(1), np.array([0.05]), np.array([0.6]))
    assert abs(v[0] - 1.10) < 1e-12        # zero rates: 1 + 0.05 * 2 years


def test_flags() -> None:
    z = np.full((2, 8), 0.03)
    lg = intensity.legs(z, np.array([3.0, 3.0]))
    s, r = np.array([0.05, 0.05]), np.array([0.6, 0.6])
    h, cens, cap = intensity.solve(lg, np.array([1.3, 0.5]), s, r)
    assert cens[0] and h[0] == 0.0
    assert cap[1]


def test_merton_and_breach() -> None:
    e, se = structural.merton_equity(2.0, 0.1, 1.0, 0.04, 1.0)
    a, sa, ok = structural.merton_solve(e, se, 1.0, 0.04, 1.0)
    assert ok and abs(a - 2.0) < 1e-8 and abs(sa - 0.1) < 1e-8
    assert structural.breach_probability(0.9, 1.0, 0.1, 0.04, 0.1, 1.0) == 1.0
    rng = np.random.Generator(np.random.PCG64(2))
    exact = structural.breach_probability(1.1, 1.0, 0.1, 0.04, 0.1, 1.0)
    shifted = np.exp(0.5826 * 0.1 * np.sqrt(1 / 252))
    mc, se_mc = structural.breach_monte_carlo(1.1, shifted, 0.1, 0.04, 0.1, 1.0, 40000, 252, rng)
    assert abs(exact - mc) < 4 * se_mc
