"""Rank agreement between two fund measures over quarters (H5, test A).

quarter_spearman()  Spearman rho across funds each quarter (average ranks for ties)
mean_rho()          the statistic: mean of the quarterly rhos
perm_test()         one-sided p from fund-label permutations, one permutation for all quarters,
                    so each fund's persistence survives the shuffle
cluster_boot_ci()   percentile interval from resampling whole funds
Input is long: columns 'ticker', 'quarter' and the two measures.
"""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd


def _wide(df: pd.DataFrame, a: str, b: str) -> tuple[np.ndarray, np.ndarray, list]:
    """funds x quarters arrays of a and b (NaN where missing), and the quarter labels."""
    d = df[["ticker", "quarter", a, b]]
    qs = sorted(d["quarter"].unique())
    pa = d.pivot_table(index="ticker", columns="quarter", values=a, aggfunc="first", dropna=False)
    pb = d.pivot_table(index="ticker", columns="quarter", values=b, aggfunc="first", dropna=False)
    funds = sorted(d["ticker"].unique())
    pa, pb = pa.reindex(index=funds, columns=qs), pb.reindex(index=funds, columns=qs)
    return pa.to_numpy(float), pb.to_numpy(float), qs


def _avg_rank(x: np.ndarray) -> np.ndarray:
    """Average ranks down axis 0 over the finite entries of each column; NaN stays NaN."""
    return pd.DataFrame(x).rank(axis=0, method="average").to_numpy(float)


def _rhos(xa: np.ndarray, xb: np.ndarray, min_n: int) -> tuple[np.ndarray, np.ndarray]:
    """Per-column Spearman rho over rows where both are finite; NaN where n < min_n or a
    ranked column is constant. Returns (rho, n)."""
    both = np.isfinite(xa) & np.isfinite(xb)
    ra = _avg_rank(np.where(both, xa, np.nan))
    rb = _avg_rank(np.where(both, xb, np.nan))
    n = both.sum(axis=0)
    with np.errstate(invalid="ignore", divide="ignore"), warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)  # quarters with no pairs
        ma = np.nanmean(np.where(both, ra, np.nan), axis=0)
        mb = np.nanmean(np.where(both, rb, np.nan), axis=0)
        da = np.where(both, ra - ma, 0.0)
        db = np.where(both, rb - mb, 0.0)
        rho = (da * db).sum(0) / np.sqrt((da * da).sum(0) * (db * db).sum(0))
    rho = np.where((n >= min_n) & np.isfinite(rho), rho, np.nan)
    return rho, n


def quarter_spearman(df: pd.DataFrame, a: str, b: str, min_n: int = 8) -> pd.DataFrame:
    xa, xb, qs = _wide(df, a, b)
    rho, n = _rhos(xa, xb, min_n)
    out = pd.DataFrame({"quarter": qs, "n": n.astype(int), "rho": rho})
    return out.dropna(subset=["rho"]).sort_values("quarter").reset_index(drop=True)


def mean_rho(df: pd.DataFrame, a: str, b: str, min_n: int = 8) -> float:
    r = quarter_spearman(df, a, b, min_n)["rho"]
    return float(r.mean()) if len(r) else float("nan")


def _stat(xa: np.ndarray, xb: np.ndarray, min_n: int) -> float:
    rho, _ = _rhos(xa, xb, min_n)
    return float(np.nanmean(rho)) if np.isfinite(rho).any() else float("nan")


def perm_test(df: pd.DataFrame, a: str, b: str, reps: int, seed: int,
              min_n: int = 8) -> dict:
    xa, xb, _ = _wide(df, a, b)
    rng = np.random.Generator(np.random.PCG64(seed))
    stat = _stat(xa, xb, min_n)
    sims = np.array([_stat(xa, xb[rng.permutation(xb.shape[0])], min_n) for _ in range(reps)])
    count = int(np.sum(np.nan_to_num(sims, nan=-np.inf) >= stat))
    return {"stat": stat, "p": (1 + count) / (reps + 1), "reps": reps}


def cluster_boot_ci(df: pd.DataFrame, a: str, b: str, reps: int, seed: int, min_n: int = 8,
                    level: float = 0.95) -> dict:
    xa, xb, _ = _wide(df, a, b)
    rng = np.random.Generator(np.random.PCG64(seed))
    k = xa.shape[0]
    draws = []
    for _ in range(reps):
        i = rng.integers(0, k, size=k)
        draws.append(_stat(xa[i], xb[i], min_n))
    d = np.array(draws)
    d = d[np.isfinite(d)]
    lo, hi = np.quantile(d, [(1 - level) / 2, (1 + level) / 2]) if len(d) else (np.nan, np.nan)
    return {"lo": float(lo), "hi": float(hi), "reps": reps}
