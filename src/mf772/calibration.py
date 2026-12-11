"""Implied against realized default by cell: Kaplan-Meier step hazards, borrower bootstrap.

Each row is an at-risk loan-quarter t with its implied intensity and y_1..y_K (see outcomes.py).
Step j hazard in a cell = events at step j / rows observed at step j. Survival S(k) is the
product of (1 - hazard) over steps 1..k, realized intensity lambda-P(k) = -(4/k) ln S(k), and the
ratio is the cell's mean implied intensity at t over lambda-P(k). Intervals resample whole
borrowers (the same company in several funds moves together).
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import sparse


def _sums(d: pd.DataFrame, cell: pd.Series, lq: str, horizons: tuple[int, ...],
          borrower: pd.Series, weight: np.ndarray | None = None
          ) -> tuple[dict[str, sparse.csr_matrix], pd.Index]:
    """Borrower x cell sparse sums of every statistic the ratio needs (row-weighted if given)."""
    cells = pd.Index(sorted(cell.unique()))
    b_codes, _ = pd.factorize(borrower, sort=True)
    c_codes = cells.get_indexer(cell)
    shape = (int(b_codes.max()) + 1, len(cells))
    w = np.ones(len(d)) if weight is None else np.asarray(weight, float)
    cols: dict[str, np.ndarray] = {"n0": w, "slq": w * d[lq].to_numpy(float)}
    for k in horizons:
        y = d[f"y_{k}"].to_numpy(float)
        cols[f"r{k}"] = w * (~np.isnan(y)).astype(float)
        cols[f"e{k}"] = w * np.nan_to_num(y)
        cols[f"spd{k}"] = w * (1 - np.exp(-d[lq].to_numpy(float) * k / 4))
    out = {name: sparse.csr_matrix((v, (b_codes, c_codes)), shape=shape)
           for name, v in cols.items()}
    return out, cells


def _ratios(agg: dict[str, np.ndarray], horizons: tuple[int, ...]) -> dict[str, np.ndarray]:
    """Turn summed statistics (any leading shape) into hazards, survival and ratios."""
    with np.errstate(divide="ignore", invalid="ignore"):
        mean_lq = agg["slq"] / agg["n0"]
        surv, res = np.ones_like(mean_lq), {"mean_lq": mean_lq}
        for k in horizons:
            surv = surv * (1 - agg[f"e{k}"] / agg[f"r{k}"])
            lp = np.abs(-(4 / k) * np.log(surv))        # abs turns -0.0 into 0.0
            res[f"realized_pd_{k}"], res[f"lambda_p_{k}"] = 1 - surv, lp
            res[f"implied_pd_{k}"] = agg[f"spd{k}"] / agg["n0"]
            res[f"ratio_{k}"] = np.where(lp > 0, mean_lq / lp, np.inf)   # no events: unbounded
    return res


def table(d: pd.DataFrame, by: list[str], lq: str, horizons: tuple[int, ...], reps: int,
          seed: int, borrower: str = "borrower_key", chunk: int = 50,
          return_draws: bool = False, weight: str | None = None
          ) -> pd.DataFrame | tuple[pd.DataFrame, dict]:
    """Calibration table by the cells in `by` (empty list = one pooled cell). With
    return_draws, also the bootstrap ratio draws {k: reps x cells} in the table's cell order.
    weight: optional column of row weights (Phase 8 section 10); the count columns are then
    weighted sums cut to integers, so read counts from the unweighted table."""
    cell = d[by].astype(str).agg(" | ".join, axis=1) if by else pd.Series("all", index=d.index)
    sums, cells = _sums(d, cell, lq, horizons, d[borrower],
                        None if weight is None else d[weight].to_numpy(float))
    point = _ratios({k: np.asarray(v.sum(axis=0)).ravel() for k, v in sums.items()}, horizons)
    rng = np.random.Generator(np.random.PCG64(seed))
    nb = next(iter(sums.values())).shape[0]
    draws: dict[str, list[np.ndarray]] = {f"ratio_{k}": [] for k in horizons}
    for start in range(0, reps, chunk):
        w = rng.multinomial(nb, np.full(nb, 1 / nb), size=min(chunk, reps - start))
        agg = {k: np.asarray((v.T @ w.T.astype(float)).T) for k, v in sums.items()}
        r = _ratios(agg, horizons)
        for k in horizons:
            draws[f"ratio_{k}"].append(r[f"ratio_{k}"])
    rows = []
    for i, c in enumerate(cells):
        base = {"cell": c, "rows_t": int(sums["n0"][:, i].sum()), "mean_lq": point["mean_lq"][i]}
        for k in horizons:
            dk = np.concatenate(draws[f"ratio_{k}"])[:, i]
            dk = dk[~np.isnan(dk)]                       # a draw with no rows at that step
            inf = float(np.isinf(dk).mean()) if len(dk) else np.nan
            lo, hi = (np.quantile(dk, [0.025, 0.975], method="inverted_cdf") if len(dk)
                      else (np.nan, np.nan))
            ratio = point[f"ratio_{k}"][i]
            rows.append({**base, "k": k,
                         "at_risk_step_k": int(sums[f"r{k}"][:, i].sum()),
                         "events_step_k": int(sums[f"e{k}"][:, i].sum()),
                         "events_through_k": int(sum(sums[f"e{j}"][:, i].sum()
                                                     for j in horizons if j <= k)),
                         "implied_pd": point[f"implied_pd_{k}"][i],
                         "realized_pd": point[f"realized_pd_{k}"][i],
                         "lambda_p": point[f"lambda_p_{k}"][i],
                         "ratio": ratio if np.isfinite(ratio) else np.nan,
                         "no_events": not np.isfinite(ratio),
                         "ratio_lo95": lo, "ratio_hi95": hi,      # inf = unbounded above
                         "share_draws_no_events": inf})
    out = pd.DataFrame(rows)
    if by:
        parts = out["cell"].str.split(" | ", regex=False, expand=True)
        for j, name in enumerate(by):
            out.insert(j, name, parts[j])
        out = out.drop(columns="cell")
    if return_draws:
        return out, {k: np.concatenate(draws[f"ratio_{k}"]) for k in horizons}
    return out


def model_ratio_table(d: pd.DataFrame, by: list[str], pairs: dict[str, tuple[str, str]],
                      reps: int, seed: int, cluster: str, chunk: int = 50
                      ) -> tuple[pd.DataFrame, dict[str, np.ndarray]]:
    """Ratio of means sum(lq) / sum(lp) per cell for each horizon in `pairs` {name: (lq, lp)},
    with a multinomial bootstrap over whole clusters. Returns the table and the draws."""
    cell = d[by].astype(str).agg(" | ".join, axis=1) if by else pd.Series("all", index=d.index)
    cells = pd.Index(sorted(cell.unique()))
    b_codes, _ = pd.factorize(d[cluster], sort=True)
    c_codes = cells.get_indexer(cell)
    shape = (int(b_codes.max()) + 1, len(cells))
    cols = {"n": np.ones(len(d))}
    for name, (q, p) in pairs.items():
        cols[f"q_{name}"], cols[f"p_{name}"] = d[q].to_numpy(float), d[p].to_numpy(float)
    sums = {k: sparse.csr_matrix((v, (b_codes, c_codes)), shape=shape) for k, v in cols.items()}
    tot = {k: np.asarray(v.sum(axis=0)).ravel() for k, v in sums.items()}
    clusters = np.asarray((sums["n"] > 0).sum(axis=0)).ravel()
    rng = np.random.Generator(np.random.PCG64(seed))
    nb = shape[0]
    draws: dict[str, list[np.ndarray]] = {name: [] for name in pairs}
    for start in range(0, reps, chunk):
        w = rng.multinomial(nb, np.full(nb, 1 / nb), size=min(chunk, reps - start)).astype(float)
        for name in pairs:
            q = np.asarray((sums[f"q_{name}"].T @ w.T).T)
            p = np.asarray((sums[f"p_{name}"].T @ w.T).T)
            with np.errstate(divide="ignore", invalid="ignore"):
                draws[name].append(q / p)
    out_draws = {name: np.concatenate(v) for name, v in draws.items()}
    rows = []
    for i, c in enumerate(cells):
        for name in pairs:
            dk = out_draws[name][:, i]
            dk = dk[~np.isnan(dk)]
            lo, hi = np.quantile(dk, [0.025, 0.975], method="inverted_cdf")
            n = tot["n"][i]
            rows.append({"cell": c, "horizon": name, "rows": int(n), "clusters": int(clusters[i]),
                         "mean_lq": tot[f"q_{name}"][i] / n, "mean_lp": tot[f"p_{name}"][i] / n,
                         "ratio": tot[f"q_{name}"][i] / tot[f"p_{name}"][i],
                         "ratio_lo95": lo, "ratio_hi95": hi})
    out = pd.DataFrame(rows)
    if by:
        parts = out["cell"].str.split(" | ", regex=False, expand=True)
        for j, name in enumerate(by):
            out.insert(j, name, parts[j])
        out = out.drop(columns="cell")
    return out, out_draws
