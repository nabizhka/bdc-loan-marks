"""Tests for cluster-robust wild bootstrap inference."""

from __future__ import annotations

import numpy as np
import statsmodels.api as sm

from src.mf772.wildboot import ols_cluster, wild_cluster_t


def _sample(seed: int, effect: float = 0.0) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    groups = np.repeat(np.arange(24), 8)
    x = rng.normal(size=groups.size)
    X = np.column_stack((np.ones(groups.size), x))
    errors = rng.normal(scale=0.8, size=24)[groups] + rng.normal(scale=0.7, size=groups.size)
    return effect * x + errors, X, groups


def test_ols_cluster_matches_statsmodels() -> None:
    y, X, groups = _sample(101, effect=0.35)
    beta, se = ols_cluster(y, X, groups)
    reference = sm.OLS(y, X).fit(cov_type="cluster", cov_kwds={"groups": groups})

    np.testing.assert_allclose(beta, reference.params, atol=1e-8, rtol=0.0)
    np.testing.assert_allclose(se, reference.bse, atol=1e-8, rtol=0.0)


def test_null_rejection_rate_is_reasonable() -> None:
    rejected = 0
    for draw in range(200):
        y, X, groups = _sample(1_000 + draw)
        result = wild_cluster_t(y, X, groups, j=1, reps=499, seed=10_000 + draw)
        rejected += not result["lo"] <= 0.0 <= result["hi"]

    assert 0.01 <= rejected / 200 <= 0.12


def test_wild_bootstrap_is_seed_reproducible() -> None:
    y, X, groups = _sample(202)
    first = wild_cluster_t(y, X, groups, j=1, reps=499, seed=99)
    second = wild_cluster_t(y, X, groups, j=1, reps=499, seed=99)

    assert first == second


def test_strong_effect_is_rejected() -> None:
    y, X, groups = _sample(303, effect=1.25)
    result = wild_cluster_t(y, X, groups, j=1, reps=499, seed=77)

    assert result["lo"] > 0.0
