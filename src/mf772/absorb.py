"""Within transformations for one- and two-way fixed effects."""
from __future__ import annotations

import numpy as np


def _subtract_group_means(values: np.ndarray, groups: np.ndarray) -> None:
    """Subtract each group's column means from values in place."""
    _, inverse = np.unique(groups, return_inverse=True)
    counts = np.bincount(inverse)
    means = np.column_stack(
        [
            np.bincount(inverse, weights=values[:, column], minlength=counts.size)
            for column in range(values.shape[1])
        ]
    ) / counts[:, None]
    values -= means[inverse]


def demean(
    X: np.ndarray,
    groups_a: np.ndarray,
    groups_b: np.ndarray | None = None,
    tol: float = 1e-10,
    max_iter: int = 1000,
) -> np.ndarray:
    """Absorb one or two sets of group fixed effects from X."""
    one_dimensional = X.ndim == 1
    values = np.array(X, dtype=float, copy=True)
    if one_dimensional:
        values = values[:, None]

    if groups_b is None:
        _subtract_group_means(values, groups_a)
        return values[:, 0] if one_dimensional else values

    for _ in range(max_iter):
        previous = values.copy()
        _subtract_group_means(values, groups_a)
        _subtract_group_means(values, groups_b)
        if np.max(np.abs(values - previous)) < tol:
            return values[:, 0] if one_dimensional else values
    raise RuntimeError("Two-way demeaning did not converge")


def n_effects(groups_a: np.ndarray, groups_b: np.ndarray | None = None) -> int:
    """Return the number of parameters absorbed by the fixed effects."""
    effects = np.unique(groups_a).size
    return effects if groups_b is None else effects + np.unique(groups_b).size - 1
