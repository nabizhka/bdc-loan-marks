import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.mf772 import absorb  # noqa: E402


def test_two_way_demeaning_matches_dummy_ols() -> None:
    rng = np.random.default_rng(772)
    units, periods = np.indices((30, 40))
    keep = rng.random(units.size) >= 0.3
    units, periods = units.ravel()[keep], periods.ravel()[keep]
    X = rng.normal(size=(units.size, 2))
    y = X @ np.array([1.5, -0.7]) + rng.normal(size=30)[units] + rng.normal(size=40)[periods]

    demeaned = absorb.demean(np.column_stack((y, X)), units, periods)
    within_coef = np.linalg.lstsq(demeaned[:, 1:], demeaned[:, 0], rcond=None)[0]
    dummies = np.column_stack(
        (np.ones(units.size), X, np.eye(30)[units, 1:], np.eye(40)[periods, 1:]))
    dummy_coef = np.linalg.lstsq(dummies, y, rcond=None)[0][1:3]

    np.testing.assert_allclose(within_coef, dummy_coef, atol=1e-8)


def test_one_way_demeaning_matches_pandas_groupby() -> None:
    values = np.array([1.0, 3.0, 2.0, 8.0, 5.0])
    groups = np.array(["a", "a", "b", "b", "b"])
    expected = values - pd.Series(values).groupby(groups).transform("mean").to_numpy()

    np.testing.assert_allclose(absorb.demean(values, groups), expected)


def test_one_dimensional_input_returns_one_dimensional_output() -> None:
    result = absorb.demean(np.array([1.0, 3.0, 2.0]), np.array([0, 0, 1]))

    assert result.ndim == 1
