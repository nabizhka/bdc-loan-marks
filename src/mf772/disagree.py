"""Phase 8: does disagreement among managers about one borrower predict its default?

manager_marks()    one row per borrower x quarter x manager: principal-weighted mark (points of
                   face) and log mark-implied intensity over the manager's own funds
panel()            borrower x quarter held by >= H8_MIN_MANAGERS managers: D (SD of the manager
                   marks), range, mean log intensity, controls from the largest holding
events_borrower()  first non-accrual by ANY holder k quarter ends ahead, at borrower level
Rules: docs/preregistration.md, "Phase 8", section 1.

Event timing (calendar quarter ends, every period is one):
  at risk at t   no fund holding the borrower shows non-accrual at t or at any earlier quarter
  y_k = 1        the first quarter any holder shows non-accrual is t+k, and some fund holds the
                 borrower at every quarter t+1 .. t+k
  y_k = 0        held at every quarter t+1 .. t+k and no flag through t+k
  y_k = NaN      not at risk, the event came before t+k, or a quarter t+1 .. t+k with no holder
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import prereg

BQ = ["borrower_key", "period"]


def manager_marks(lq: pd.DataFrame) -> pd.DataFrame:
    """lq: derived loan rows with ticker, manager, borrower_key, period, principal, mark,
    lq_base, lien_main, sector. Collapses a manager's funds to one principal-weighted mark."""
    d = lq[lq["lien_main"].isin(prereg.LIENS_IN) & lq["principal"].gt(0)
           & lq["mark"].notna() & lq["lq_base"].notna()].copy()
    d["period"] = d["period"].astype(str)
    d["pts"] = 100 * d["mark"]
    d["x"] = np.log(np.maximum(d["lq_base"], prereg.LQ_FLOOR))
    d["w_pts"] = d["principal"] * d["pts"]
    d["w_x"] = d["principal"] * d["x"]
    key = [*BQ, "manager"]
    g = d.groupby(key, sort=True)
    out = g[["principal", "w_pts", "w_x"]].sum()
    out["pts"] = out["w_pts"] / out["principal"]
    out["x"] = out["w_x"] / out["principal"]
    out["funds"] = g["ticker"].nunique()
    top = d.sort_values([*key, "principal", "ticker"], ascending=[True] * 3 + [False, True],
                        kind="mergesort").groupby(key, sort=True).head(1).set_index(key)
    out["lien_main"] = top["lien_main"]
    out["sector"] = top["sector"]
    return out.drop(columns=["w_pts", "w_x"]).reset_index()


def panel(mm: pd.DataFrame, drop_manager: str | None = None) -> pd.DataFrame:
    """Borrower-quarters with >= H8_MIN_MANAGERS managers (after `drop_manager` is removed)."""
    if drop_manager is not None:
        mm = mm[mm["manager"] != drop_manager]
    g = mm.groupby(BQ, sort=True)
    n = g["manager"].transform("size")
    mm = mm[n >= prereg.H8_MIN_MANAGERS]
    g = mm.groupby(BQ, sort=True)
    out = pd.DataFrame({
        "n_managers": g.size(),
        "D": g["pts"].std(ddof=1),
        "range": g["pts"].max() - g["pts"].min(),
        "mean_pts": g["pts"].mean(),
        "min_pts": g["pts"].min(),
        "mean_x": g["x"].mean(),
        "principal_total": g["principal"].sum(),
    })
    top = mm.sort_values([*BQ, "principal", "manager"], ascending=[True, True, False, True],
                         kind="mergesort").groupby(BQ, sort=True).head(1).set_index(BQ)
    out["largest_holder"] = top["manager"]
    out["lien_main"] = top["lien_main"]
    out["sector"] = top["sector"]
    out["log_principal"] = np.log(top["principal"])
    out["D_pos"] = (out["D"] > 1e-9).astype(float)
    out["all_high"] = out["min_pts"] >= 100 * prereg.H8_HIGH_MARK
    return out.reset_index()


def quarter_index(periods: pd.Series) -> pd.Series:
    p = pd.PeriodIndex(pd.to_datetime(periods.astype(str)), freq="Q")
    if not (pd.to_datetime(periods.astype(str)).dt.is_quarter_end).all():
        raise ValueError("a period is not a calendar quarter end")
    return pd.Series(p.year * 4 + p.quarter - 1, index=periods.index)


def events_borrower(q: pd.DataFrame, horizons: tuple[int, ...] = prereg.H8_HORIZONS_Q
                    ) -> pd.DataFrame:
    """q: every loan_quarter row (borrower_key, period, non_accrual). One row per borrower x
    held quarter with at_risk, steps_to_na and y_k."""
    d = q[["borrower_key", "period", "non_accrual"]].copy()
    d["period"] = d["period"].astype(str)
    d["qi"] = quarter_index(d["period"])
    b = (d.groupby(BQ, sort=True).agg(qi=("qi", "first"), na=("non_accrual", "any"))
         .reset_index())
    na_q = b["qi"].where(b["na"]).groupby(b["borrower_key"]).transform("min")
    b["at_risk"] = na_q.isna() | (b["qi"] < na_q)
    # Runs of consecutive held quarters; a quarter with no holder ends the run.
    new_run = b.groupby("borrower_key")["qi"].diff().ne(1)
    run = new_run.cumsum()
    run_last = b.groupby(run)["qi"].transform("max")
    steps = na_q - b["qi"]
    b["steps_to_na"] = steps.where(b["at_risk"] & (na_q <= run_last))
    for k in horizons:
        y = pd.Series(np.nan, index=b.index)
        seen = run_last >= b["qi"] + k
        later = b["steps_to_na"].isna() | (b["steps_to_na"] > k)
        y[seen & later] = 0.0
        y[b["steps_to_na"] == k] = 1.0
        b[f"y_{k}"] = y.where(b["at_risk"])
    b["held_next"] = run_last >= b["qi"] + 1
    return b.drop(columns=["na"])
