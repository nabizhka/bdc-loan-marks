"""Phase 8 section 5: probability and median versions of the pooled implied/realized ratio.

Same borrower multinomial draws as calibration.table (same seed, same chunking), so every draw
matches the Phase 3 pooled ratio draw for draw. Rules: preregistration.md, Phase 8 section 5 and
its 2026-11-26 change-log entry.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def weighted_median(x_sorted: np.ndarray, w: np.ndarray) -> np.ndarray:
    """Lower weighted median of sorted x for each row of weights w (draws x rows)."""
    cw = np.cumsum(w, axis=1)
    half = cw[:, -1:] / 2
    idx = (cw < half).sum(axis=1)
    return x_sorted[idx]


def _stats(lq_sorted: np.ndarray, w_rows: np.ndarray, y: dict[int, np.ndarray],
           lq: np.ndarray, horizons: tuple[int, ...], order: np.ndarray) -> dict[str, np.ndarray]:
    """w_rows: draws x rows (row order of d). Returns per-draw pd ratio and median ratio."""
    out: dict[str, np.ndarray] = {}
    n0 = w_rows.sum(axis=1)
    med = weighted_median(lq_sorted, w_rows[:, order])
    surv = np.ones(len(w_rows))
    for k in horizons:
        obs = ~np.isnan(y[k])
        e = w_rows @ np.nan_to_num(y[k])
        r = w_rows @ obs.astype(float)
        with np.errstate(divide="ignore", invalid="ignore"):
            surv = surv * (1 - e / r)
            lp = np.abs(-(4 / k) * np.log(surv))
            ipd = (w_rows @ (1 - np.exp(-lq * k / 4))) / n0
            out[f"pd_ratio_{k}"] = np.where(surv < 1, ipd / (1 - surv), np.inf)
            out[f"median_ratio_{k}"] = np.where(lp > 0, med / lp, np.inf)
            out[f"implied_pd_{k}"], out[f"realized_pd_{k}"] = ipd, 1 - surv
    out["median_lq"] = med
    return out


def prob_and_median(d: pd.DataFrame, lq: str, horizons: tuple[int, ...], reps: int, seed: int,
                    borrower: str = "borrower_key", chunk: int = 50) -> pd.DataFrame:
    """Pooled probability ratio and median ratio with percentile intervals, one row per k."""
    x = d[lq].to_numpy(float)
    order = np.argsort(x, kind="mergesort")
    xs = x[order]
    y = {k: d[f"y_{k}"].to_numpy(float) for k in horizons}
    b, _ = pd.factorize(d[borrower], sort=True)
    nb = int(b.max()) + 1
    point = _stats(xs, np.ones((1, len(d))), y, x, horizons, order)
    rng = np.random.Generator(np.random.PCG64(seed))
    parts: list[dict[str, np.ndarray]] = []
    for start in range(0, reps, chunk):
        w = rng.multinomial(nb, np.full(nb, 1 / nb), size=min(chunk, reps - start))
        parts.append(_stats(xs, w[:, b].astype(float), y, x, horizons, order))
    draws = {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}
    rows = []
    for k in horizons:
        row = {"k": k, "implied_pd": float(point[f"implied_pd_{k}"][0]),
               "realized_pd": float(point[f"realized_pd_{k}"][0]),
               "median_lq": float(point["median_lq"][0])}
        for name in ("pd_ratio", "median_ratio"):
            dk = draws[f"{name}_{k}"]
            dk = dk[~np.isnan(dk)]
            lo, hi = np.quantile(dk, [0.025, 0.975], method="inverted_cdf")
            row |= {name: float(point[f"{name}_{k}"][0]), f"{name}_lo95": float(lo),
                    f"{name}_hi95": float(hi)}
        rows.append(row)
    return pd.DataFrame(rows)
