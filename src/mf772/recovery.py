"""Phase 8 section 12: the recovery the marks imply, read at each loan's first non-accrual.

at_flag()  one row per counted event: the fund's mark in the flagged quarter, by lien
summary()  count, mean, median, quartiles and a borrower-bootstrap interval for the mean
Rules: docs/preregistration.md, Phase 8 section 12, and its change-log entry
of 2026-11-26. Exploratory: the recovery comes from the events the ratio counts.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

KEY = ["ticker", "borrower_key"]


def at_flag(q: pd.DataFrame, base: pd.DataFrame, liens: tuple[str, ...]) -> pd.DataFrame:
    """q: loan_quarter; base: the Phase 3 sample. Events are first flags of loans in base."""
    counted = base.loc[base["steps_to_na"].notna(), KEY].drop_duplicates()
    f = q[q["first_na"].astype(bool) & q["lien_main"].isin(liens)].merge(
        counted, on=KEY, how="inner", validate="one_to_one")
    f = f[f["principal"].gt(0)].copy()
    f["rec_par"] = f["fair_value"] / f["principal"]
    f["rec_cost"] = (f["fair_value"] / f["cost"]).where(f["cost"].gt(0))
    return f[[*KEY, "period", "lien_main", "fair_value", "principal", "cost", "rec_par",
              "rec_cost"]].reset_index(drop=True)


def _boot_mean(x: np.ndarray, borrower: np.ndarray, reps: int, seed: int,
               chunk: int = 50) -> tuple[float, float]:
    """95% percentile interval of the mean, resampling whole borrowers (multinomial weights)."""
    b, _ = pd.factorize(borrower, sort=True)
    nb = int(b.max()) + 1
    rng = np.random.Generator(np.random.PCG64(seed))
    draws = []
    for start in range(0, reps, chunk):
        w = rng.multinomial(nb, np.full(nb, 1 / nb), size=min(chunk, reps - start))[:, b]
        draws.append((w @ x) / w.sum(axis=1))
    lo, hi = np.quantile(np.concatenate(draws), [0.025, 0.975], method="inverted_cdf")
    return float(lo), float(hi)


def summary(f: pd.DataFrame, reps: int, seed: int) -> pd.DataFrame:
    """By lien and pooled, for recovery on par and on cost."""
    rows = []
    groups = [("all liens", f), *((lien, g) for lien, g in f.groupby("lien_main", sort=True))]
    for name, g in groups:
        for col in ("rec_par", "rec_cost"):
            s = g.dropna(subset=[col])
            x = s[col].to_numpy(float)
            lo, hi = _boot_mean(x, s["borrower_key"].to_numpy(), reps, seed)
            rows.append({"lien": name, "measure": col, "flags": len(s),
                         "borrowers": s["borrower_key"].nunique(), "mean": float(x.mean()),
                         "mean_lo95": lo, "mean_hi95": hi, "median": float(np.median(x)),
                         "q25": float(np.quantile(x, 0.25)), "q75": float(np.quantile(x, 0.75)),
                         "share_above_1": float((x > 1).mean())})
    return pd.DataFrame(rows)
