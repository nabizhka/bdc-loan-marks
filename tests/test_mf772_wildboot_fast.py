from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.mf772 import wildboot  # noqa: E402


def _data(n: int, n_clusters: int, seed: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    X = np.column_stack((np.ones(n), rng.normal(size=(n, 2))))
    groups = np.repeat(np.arange(n_clusters), n // n_clusters)
    y = X @ np.array([0.3, -0.2, 0.4]) + rng.normal(size=n) + groups / n_clusters
    return y, X, groups


def test_fast_rademacher_matches_wild_cluster_t() -> None:
    y, X, groups = _data(300, 20, 17)

    expected = wildboot.wild_cluster_t(y, X, groups, j=1, reps=999, seed=41)
    actual = wildboot.wild_cluster_t_fast(y, X, groups, j=1, reps=999, seed=41)

    assert actual.keys() == expected.keys()
    for key in actual:
        if key == "reps":
            assert actual[key] == expected[key]
        else:
            assert actual[key] == pytest.approx(expected[key], abs=1e-10, rel=1e-10)


def test_webb_interval_is_finite_and_contains_coefficient() -> None:
    y, X, groups = _data(300, 20, 23)

    result = wildboot.wild_cluster_t_fast(y, X, groups, j=2, reps=999, seed=29, weights="webb")

    assert np.isfinite([result["lo"], result["hi"]]).all()
    assert result["lo"] <= result["coef"] <= result["hi"]


def test_fast_bootstrap_completes_large_workload_within_thirty_seconds() -> None:
    y, X, groups = _data(40_000, 250, 31)

    started = time.perf_counter()
    wildboot.wild_cluster_t_fast(y, X, groups, j=1, reps=9_999, seed=37)

    assert time.perf_counter() - started < 30.0


def test_absorbed_degrees_of_freedom_widen_standard_error() -> None:
    y, X, groups = _data(300, 20, 43)

    baseline = wildboot.wild_cluster_t_fast(y, X, groups, j=1, reps=99, seed=47)
    absorbed = wildboot.wild_cluster_t_fast(
        y, X, groups, j=1, reps=99, seed=47, df_absorbed=12
    )

    assert absorbed["se"] > baseline["se"]


def test_invalid_weights_raise_value_error() -> None:
    y, X, groups = _data(300, 20, 53)

    with pytest.raises(ValueError, match="weights"):
        wildboot.wild_cluster_t_fast(y, X, groups, j=1, reps=99, seed=59, weights="invalid")


def test_restricted_p_is_one_at_the_estimate_and_ci_brackets_it() -> None:
    y, X, groups = _data(450, 15, 61)
    r = wildboot.wild_cluster_restricted(y, X, groups, j=1, reps=999, seed=3)
    at = wildboot.wild_cluster_restricted(y, X, groups, j=1, reps=999, seed=3, beta0=r["coef"])
    assert at["p_boot"] == 1.0 and 0.0 <= r["p_boot"] <= 1.0
    ci = wildboot.wild_cluster_restricted_ci(y, X, groups, j=1, reps=499, seed=3)
    assert ci["lo"] < r["coef"] < ci["hi"]
    assert abs((ci["hi"] - ci["lo"]) / (4 * r["se"]) - 1) < 0.5   # near +-2 SE with 15 clusters
