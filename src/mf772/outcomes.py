"""First non-accrual events k filings ahead, with the censoring rules in prereg.py.

Step k is the fund's k-th next filing. A loan's row at filing f is at risk if it is accruing and
has never been on non-accrual in that fund. For horizon k (the proposal's NA_{i,t+k}):
  y = 1    the loan's first non-accrual is at filing f+k, after k-1 accruing filings
  y = 0    the loan is on the schedule and accruing at every filing through f+k
  y = NaN  the event came earlier (no longer at risk at f+k-1), or the loan dropped off the
           schedule (or the fund stopped filing) before f+k: censored, as in a hazard
So y_k is a one-step hazard with the covariate measured k-1 steps earlier, and cumulative
default over k steps is the product of the step survivals (Kaplan-Meier), with exits censored.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

KEY = ["ticker", "borrower_key"]


def filing_index(periods: pd.DataFrame) -> pd.DataFrame:
    """Number each fund's filings 0, 1, 2, ... in date order."""
    p = periods[["ticker", "period"]].drop_duplicates().sort_values(["ticker", "period"])
    p["fidx"] = p.groupby("ticker").cumcount()
    return p.reset_index(drop=True)


def events(q: pd.DataFrame, filings: pd.DataFrame, horizons: tuple[int, ...]) -> pd.DataFrame:
    """One row per loan_quarter row: at_risk, vintage, steps_to_na and y_k for each horizon."""
    d = q[[*KEY, "period", "non_accrual", "first_na"]].merge(
        filings, on=["ticker", "period"], how="left", validate="many_to_one")
    if d["fidx"].isna().any():
        raise ValueError("a loan_quarter period is missing from its fund's filing list")
    d = d.sort_values([*KEY, "fidx"], kind="mergesort").reset_index(drop=True)
    g = d.groupby(KEY, sort=False)
    prior_na = g["non_accrual"].cummax().groupby([d["ticker"], d["borrower_key"]]).shift(
        fill_value=False).astype(bool)
    d["at_risk"] = ~d["non_accrual"].astype(bool) & ~prior_na
    # Consecutive runs on the schedule: a gap in filings ends the run.
    new_run = g["fidx"].diff().ne(1)
    d["run"] = new_run.cumsum()
    d["run_last"] = d.groupby("run")["fidx"].transform("max")
    na_at = d["fidx"].where(d["first_na"].astype(bool))
    d["na_fidx"] = na_at.groupby([d["ticker"], d["borrower_key"]]).transform("min")
    first_seen = g["fidx"].transform("min")
    first_year = d["period"].str[:4].where(first_seen == d["fidx"])
    d["vintage"] = first_year.groupby([d["ticker"], d["borrower_key"]]).transform("first")
    d.loc[first_seen == 0, "vintage"] = "on book at start"
    steps = d["na_fidx"] - d["fidx"]
    in_run = d["na_fidx"] <= d["run_last"]
    d["steps_to_na"] = steps.where(in_run & (steps > 0) & d["at_risk"])
    for k in horizons:
        hit = d["steps_to_na"] == k
        later = d["steps_to_na"].isna() | (d["steps_to_na"] > k)
        seen = d["run_last"] >= d["fidx"] + k
        y = pd.Series(np.nan, index=d.index)
        y[seen & later] = 0.0
        y[hit] = 1.0
        d[f"y_{k}"] = y.where(d["at_risk"])
    return d.drop(columns=["run", "non_accrual", "first_na"])
