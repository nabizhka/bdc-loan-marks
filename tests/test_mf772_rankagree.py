"""Rank agreement: hand cases, the permutation test's size and power, seeds."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.mf772 import rankagree as ra  # noqa: E402


def long(a: np.ndarray, b: np.ndarray) -> pd.DataFrame:
    f, q = a.shape
    return pd.DataFrame({"ticker": np.repeat([f"F{i:02d}" for i in range(f)], q),
                         "quarter": np.tile([f"Q{t:02d}" for t in range(q)], f),
                         "a": a.ravel(), "b": b.ravel()})


def persistent(rng: np.random.Generator, f: int, q: int, r: float = 0.9) -> np.ndarray:
    z = np.empty((f, q))
    z[:, 0] = rng.normal(size=f)
    for t in range(1, q):
        z[:, t] = r * z[:, t - 1] + np.sqrt(1 - r * r) * rng.normal(size=f)
    return z + rng.normal(size=q)[None, :]


def test_hand_case_ties_and_min_n() -> None:
    d = pd.DataFrame({"ticker": list("ABCD") * 3,
                      "quarter": ["q1"] * 4 + ["q2"] * 4 + ["q3"] * 4,
                      "a": [1, 2, 3, 4, 1, 2, 3, 4, 1, 2, np.nan, np.nan],
                      "b": [1, 2, 3, 4, 4, 3, 2, 1, 1, 2, 3, 4]})
    q = ra.quarter_spearman(d, "a", "b", min_n=3)
    assert list(q["quarter"]) == ["q1", "q2"]          # q3 has only 2 pairs
    assert np.allclose(q["rho"], [1.0, -1.0]) and ra.mean_rho(d, "a", "b", 3) == 0.0
    t = pd.DataFrame({"ticker": list("ABCD"), "quarter": "q", "a": [1, 1, 2, 3],
                      "b": [1, 2, 3, 4]})
    # average ranks 1.5, 1.5, 3, 4 against 1, 2, 3, 4
    x, y = np.array([1.5, 1.5, 3, 4]), np.arange(1, 5.0)
    assert np.isclose(ra.mean_rho(t, "a", "b", 3), np.corrcoef(x, y)[0, 1])
    c = t.assign(a=1.0)                                  # constant column: no quarter
    assert ra.quarter_spearman(c, "a", "b", 3).empty and np.isnan(ra.mean_rho(c, "a", "b", 3))


def test_planted_association_and_bootstrap() -> None:
    rng = np.random.default_rng(1)
    u = persistent(rng, 20, 16)
    d = long(u, u + 0.5 * rng.normal(size=u.shape))
    p = ra.perm_test(d, "a", "b", reps=499, seed=7)
    assert p["p"] < 0.01 and p["stat"] > 0.5
    ci = ra.cluster_boot_ci(d, "a", "b", reps=300, seed=7)
    assert ci["lo"] <= p["stat"] <= ci["hi"]


def test_size_under_persistent_null() -> None:
    rng = np.random.default_rng(2)
    rej = [ra.perm_test(long(persistent(rng, 20, 12), persistent(rng, 20, 12)), "a", "b",
                        reps=199, seed=i)["p"] < 0.05 for i in range(200)]
    assert 0.01 <= np.mean(rej) <= 0.12


def test_seed_reproduces_and_missing_cells() -> None:
    rng = np.random.default_rng(3)
    d = long(persistent(rng, 15, 10), persistent(rng, 15, 10))
    d.loc[rng.random(len(d)) < 0.2, "b"] = np.nan
    assert ra.perm_test(d, "a", "b", 99, 5) == ra.perm_test(d, "a", "b", 99, 5)
    assert ra.cluster_boot_ci(d, "a", "b", 50, 5) == ra.cluster_boot_ci(d, "a", "b", 50, 5)
