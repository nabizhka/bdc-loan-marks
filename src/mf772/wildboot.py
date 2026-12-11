"""Cluster-robust OLS and wild-cluster bootstrap-t inference."""

from __future__ import annotations

import numpy as np


def _inputs(
    y: np.ndarray, X: np.ndarray, groups: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray, int]:
    y = np.asarray(y, dtype=float)
    X = np.asarray(X, dtype=float)
    groups = np.asarray(groups)
    if y.ndim != 1 or X.ndim != 2 or groups.ndim != 1:
        raise ValueError("y and groups must be one-dimensional and X two-dimensional")
    n, k = X.shape
    if y.size != n or groups.size != n:
        raise ValueError("y, X, and groups must have the same number of observations")
    if n <= k:
        raise ValueError("number of observations must exceed number of columns")
    if not np.isfinite(y).all() or not np.isfinite(X).all():
        raise ValueError("y and X must be finite")
    _, cluster = np.unique(groups, return_inverse=True)
    n_clusters = int(cluster.max()) + 1
    if n_clusters < 2:
        raise ValueError("at least two clusters are required")
    return y, X, cluster, n_clusters


def _scale(n: int, k: int, n_clusters: int) -> float:
    return n_clusters / (n_clusters - 1) * (n - 1) / (n - k)


def ols_cluster(y: np.ndarray, X: np.ndarray, groups: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return OLS coefficients and CR1 cluster-robust standard errors."""
    y, X, cluster, n_clusters = _inputs(y, X, groups)
    n, k = X.shape
    beta = np.linalg.lstsq(X, y, rcond=None)[0]
    scores = np.zeros((n_clusters, k))
    np.add.at(scores, cluster, X * (y - X @ beta)[:, None])
    bread = np.linalg.pinv(X.T @ X)
    covariance = _scale(n, k, n_clusters) * bread @ scores.T @ scores @ bread
    return beta, np.sqrt(np.maximum(np.diag(covariance), 0.0))


def wild_cluster_t(
    y: np.ndarray,
    X: np.ndarray,
    groups: np.ndarray,
    j: int,
    reps: int,
    seed: int,
    level: float = 0.95,
) -> dict[str, float | int]:
    """Return an unrestricted Rademacher wild-cluster bootstrap-t interval."""
    y, X, cluster, n_clusters = _inputs(y, X, groups)
    n, k = X.shape
    if not 0 <= j < k:
        raise ValueError("j must index a column of X")
    if reps < 1:
        raise ValueError("reps must be positive")
    if not 0.0 < level < 1.0:
        raise ValueError("level must be between zero and one")

    beta, se = ols_cluster(y, X, groups)
    residuals = y - X @ beta
    bread = np.linalg.pinv(X.T @ X)
    right_inverse = bread @ X.T
    cluster_x = (cluster[None, :] == np.arange(n_clusters)[:, None])[:, :, None] * X
    scale = _scale(n, k, n_clusters)
    t_star = np.empty(reps)
    rng = np.random.Generator(np.random.PCG64(seed))
    batch_size = 512

    for start in range(0, reps, batch_size):
        stop = min(start + batch_size, reps)
        weights = 2 * rng.integers(0, 2, size=(stop - start, n_clusters)) - 1
        y_star = X @ beta + weights[:, cluster] * residuals
        beta_star = y_star @ right_inverse.T
        residual_star = y_star - beta_star @ X.T
        scores = np.einsum("gnk,bn->bgk", cluster_x, residual_star, optimize=True)
        transformed_scores = np.einsum("bgk,k->bg", scores, bread[:, j], optimize=True)
        variance = scale * np.sum(transformed_scores**2, axis=1)
        se_star = np.sqrt(np.maximum(variance, 0.0))
        t_star[start:stop] = np.divide(
            beta_star[:, j] - beta[j], se_star, out=np.full(stop - start, np.inf), where=se_star > 0
        )

    crit = float(np.quantile(np.abs(t_star), level))
    coef = float(beta[j])
    se_j = float(se[j])
    t_hat = coef / se_j
    return {
        "coef": coef,
        "se": se_j,
        "lo": coef - crit * se_j,
        "hi": coef + crit * se_j,
        "crit": crit,
        "p_boot": float(np.mean(np.abs(t_star) >= abs(t_hat))),
        "reps": reps,
    }


def wild_cluster_t_fast(
    y: np.ndarray,
    X: np.ndarray,
    groups: np.ndarray,
    j: int,
    reps: int,
    seed: int,
    level: float = 0.95,
    weights: str = "rademacher",
    df_absorbed: int = 0,
) -> dict[str, float | int]:
    """Return a memory-efficient unrestricted wild-cluster bootstrap-t interval."""
    y, X, cluster, n_clusters = _inputs(y, X, groups)
    n, k = X.shape
    if not 0 <= j < k:
        raise ValueError("j must index a column of X")
    if reps < 1:
        raise ValueError("reps must be positive")
    if not 0.0 < level < 1.0:
        raise ValueError("level must be between zero and one")
    if weights not in {"rademacher", "webb"}:
        raise ValueError("weights must be 'rademacher' or 'webb'")

    beta = np.linalg.lstsq(X, y, rcond=None)[0]
    residuals = y - X @ beta
    bread = np.linalg.pinv(X.T @ X)
    point_scores = np.zeros((n_clusters, k))
    np.add.at(point_scores, cluster, X * residuals[:, None])
    scale = _scale(n, k + df_absorbed, n_clusters)
    covariance = scale * bread @ point_scores.T @ point_scores @ bread
    se = np.sqrt(np.maximum(np.diag(covariance), 0.0))
    right_inverse = bread @ X.T
    order = np.argsort(cluster, kind="stable")
    sorted_cluster = cluster[order]
    starts = np.flatnonzero(
        np.r_[True, sorted_cluster[1:] != sorted_cluster[:-1]]
    )
    sorted_X = X[order]
    t_star = np.empty(reps)
    rng = np.random.Generator(np.random.PCG64(seed))
    batch_size = 512
    webb_weights = np.array(
        [-np.sqrt(1.5), -1.0, -np.sqrt(0.5), np.sqrt(0.5), 1.0, np.sqrt(1.5)]
    )

    for start in range(0, reps, batch_size):
        stop = min(start + batch_size, reps)
        size = (stop - start, n_clusters)
        if weights == "rademacher":
            bootstrap_weights = 2 * rng.integers(0, 2, size=size) - 1
        else:
            bootstrap_weights = webb_weights[rng.integers(0, 6, size=size)]
        y_star = X @ beta + bootstrap_weights[:, cluster] * residuals
        beta_star = y_star @ right_inverse.T
        residual_star = y_star - beta_star @ X.T
        sorted_residual_star = residual_star[:, order]
        scores = np.empty((stop - start, n_clusters, k))
        for column in range(k):
            scores[:, :, column] = np.add.reduceat(
                sorted_residual_star * sorted_X[:, column], starts, axis=1
            )
        transformed_scores = np.einsum("bgk,k->bg", scores, bread[:, j], optimize=True)
        variance = scale * np.sum(transformed_scores**2, axis=1)
        se_star = np.sqrt(np.maximum(variance, 0.0))
        t_star[start:stop] = np.divide(
            beta_star[:, j] - beta[j], se_star, out=np.full(stop - start, np.inf), where=se_star > 0
        )

    crit = float(np.quantile(np.abs(t_star), level))
    coef = float(beta[j])
    se_j = float(se[j])
    t_hat = coef / se_j
    return {
        "coef": coef,
        "se": se_j,
        "lo": coef - crit * se_j,
        "hi": coef + crit * se_j,
        "crit": crit,
        "p_boot": float(np.mean(np.abs(t_star) >= abs(t_hat))),
        "reps": reps,
    }


def _batch_se_j(res: np.ndarray, sorted_X: np.ndarray, order: np.ndarray, starts: np.ndarray,
                bread_j: np.ndarray, scale: float) -> np.ndarray:
    """CR1 standard error of coefficient j for each row of a (B, n) residual batch."""
    r = res[:, order]
    s = sum(np.add.reduceat(r * sorted_X[:, c], starts, axis=1) * bread_j[c]
            for c in range(sorted_X.shape[1]))
    return np.sqrt(np.maximum(scale * np.sum(s**2, axis=1), 0.0))


def wild_cluster_restricted(
    y: np.ndarray, X: np.ndarray, groups: np.ndarray, j: int, reps: int, seed: int,
    beta0: float = 0.0, weights: str = "webb", df_absorbed: int = 0,
) -> dict[str, float | int]:
    """Null-imposed (WCR) wild cluster bootstrap-t p-value for H0: beta_j = beta0.

    The bootstrap world is fitted under the null, which keeps size much closer to nominal
    when clusters are few or very unequal, or the regressor is concentrated in a few of them.
    """
    y, X, cluster, n_clusters = _inputs(y, X, groups)
    n, k = X.shape
    if weights not in {"rademacher", "webb"}:
        raise ValueError("weights must be 'rademacher' or 'webb'")
    scale = _scale(n, k + df_absorbed, n_clusters)
    bread = np.linalg.pinv(X.T @ X)
    order = np.argsort(cluster, kind="stable")
    srt = cluster[order]
    starts = np.flatnonzero(np.r_[True, srt[1:] != srt[:-1]])
    sorted_X = X[order]
    beta = bread @ X.T @ y
    se = float(_batch_se_j((y - X @ beta)[None, :], sorted_X, order, starts, bread[j], scale)[0])
    t_hat = (beta[j] - beta0) / se
    y0 = y - beta0 * X[:, j]
    Xr = np.delete(X, j, axis=1)
    fit0 = Xr @ np.linalg.lstsq(Xr, y0, rcond=None)[0] if Xr.shape[1] else np.zeros(n)
    u0 = y0 - fit0
    rng = np.random.Generator(np.random.PCG64(seed))
    webb = np.array([-np.sqrt(1.5), -1.0, -np.sqrt(0.5), np.sqrt(0.5), 1.0, np.sqrt(1.5)])
    count, done = 0, 0
    while done < reps:
        b = min(512, reps - done)
        if weights == "rademacher":
            v = 2 * rng.integers(0, 2, size=(b, n_clusters)) - 1.0
        else:
            v = webb[rng.integers(0, 6, size=(b, n_clusters))]
        ys = fit0 + v[:, cluster] * u0
        bs = ys @ (bread @ X.T).T
        se_s = _batch_se_j(ys - bs @ X.T, sorted_X, order, starts, bread[j], scale)
        t_s = np.divide(bs[:, j], se_s, out=np.full(b, np.inf), where=se_s > 0)
        count += int(np.sum(np.abs(t_s) >= abs(t_hat)))
        done += b
    return {"coef": float(beta[j]), "se": se, "t": float(t_hat), "p_boot": count / reps,
            "reps": reps}


def wild_cluster_restricted_ci(
    y: np.ndarray, X: np.ndarray, groups: np.ndarray, j: int, reps: int, seed: int,
    weights: str = "webb", df_absorbed: int = 0, level: float = 0.95, tol: float = 1e-3,
) -> dict[str, float | int]:
    """Interval by inverting the WCR test: the beta0 values with p above 1 - level.

    Bisection on each side, with the same draws for every beta0 (fixed seed). tol is in units
    of the conventional standard error.
    """
    def p(b0: float) -> float:
        return wild_cluster_restricted(y, X, groups, j, reps, seed, b0, weights,
                                       df_absorbed)["p_boot"]

    r0 = wild_cluster_restricted(y, X, groups, j, reps, seed, 0.0, weights, df_absorbed)
    c, se, a = r0["coef"], r0["se"], 1 - level
    ends = []
    for sign in (-1, 1):
        inner, step = c, 2.0 * se
        outer = c + sign * step
        while p(outer) > a:
            inner, step = outer, step * 2
            outer = c + sign * step
            if step > 1e3 * se:
                break
        while abs(outer - inner) > tol * se:
            mid = (inner + outer) / 2
            if p(mid) > a:
                inner = mid
            else:
                outer = mid
        ends.append((inner + outer) / 2)
    return {"coef": c, "se": se, "lo": ends[0], "hi": ends[1], "p_boot": r0["p_boot"],
            "reps": reps}
