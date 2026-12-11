"""H4 panel: breach probability and controls at filing t, loan-schedule outcomes at t + 1.

design()   right-hand side only (breach, controls, skew, quarter), plus the count of matched
           loans. It never reads a mark change or a non-accrual flag, so the simulation check
           can run on it before any outcome is joined.
outcomes() per fund-filing, over loans at risk at t (accruing, never on non-accrual in that
           fund) and on the schedule at t + 1:
             writedown_pts  minus the principal-weighted mean mark change, points of par
             new_na_rate    principal with first non-accrual at t + 1 over at-risk principal
Rules: docs/preregistration.md, "Does the breach probability predict losses?"
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.mf772 import outcomes, prereg

KEY = ["ticker", "borrower_key"]


def matched_loans(q: pd.DataFrame, pos: pd.DataFrame) -> pd.DataFrame:
    """Loan rows at risk at filing t that are on the same fund's schedule at filing t + 1."""
    q = q[q["lien_main"].isin(prereg.LIENS_IN)]
    ev = outcomes.events(q, outcomes.filing_index(pos), (1,))
    cols = [*KEY, "period", "principal", "mark"]
    d = q[cols].merge(ev[[*KEY, "period", "fidx", "at_risk", "y_1"]], on=[*KEY, "period"],
                      how="inner", validate="one_to_one")
    nxt = d[[*KEY, "fidx", "mark"]].rename(columns={"mark": "mark_next"})
    nxt["fidx"] -= 1
    d = d.merge(nxt, on=[*KEY, "fidx"], how="inner", validate="one_to_one")
    return d[d["at_risk"] & d["principal"].gt(0)]


def counts(m: pd.DataFrame) -> pd.DataFrame:
    return m.groupby(["ticker", "period"]).size().rename("matched_loans").reset_index()


def design(breach: pd.DataFrame, fq: pd.DataFrame, n: pd.DataFrame) -> pd.DataFrame:
    """Estimation rows: breach and controls at t, quarter label, matched-loan count."""
    b = breach[breach["status"].isin(["ok", "at or below barrier"])].copy()
    b["at_barrier"] = (b["status"] == "at or below barrier").astype(float)
    f = fq.assign(period=pd.to_datetime(fq["date"]).dt.strftime("%Y-%m-%d"))
    f["leverage"] = f["debt"] / f["assets"]
    # SEC distributions per share first; Bloomberg regular plus special cash dividends by
    # ex-date where the SEC field is missing (change log, 2026-11-24).
    bbg = f["dps_regular_bbg"] + f["dps_special_bbg"].fillna(0.0)
    f["dps_used"] = f["dps"].fillna(bbg)
    f["div_coverage"] = f["nii_per_share"] / f["dps_used"].where(f["dps_used"] > 0)
    # Put skew is dated with the breach file's market inputs when it carries them (filing date).
    own = all(c in b for c in prereg.H4_SKEW)
    src = b if own else f
    src["put_skew"] = src[prereg.H4_SKEW[0]] - src[prereg.H4_SKEW[1]]
    cols = ["ticker", "period", "leverage", "div_coverage", *(() if own else ("put_skew",))]
    b = b.rename(columns={"date": "period"}).merge(
        f[cols], on=["ticker", "period"], how="left", validate="one_to_one")
    b = b.merge(n, on=["ticker", "period"], how="left")
    b["matched_loans"] = b["matched_loans"].fillna(0).astype(int)
    b["quarter"] = b["period"]
    b["breach_rank"] = b.groupby("quarter")["breach_1y"].rank(pct=True)
    keep = (b["matched_loans"] >= prereg.H4_MIN_LOANS) & b[list(prereg.H4_CONTROLS)].notna().all(1)
    return b[keep].reset_index(drop=True)


def outcomes_by_filing(m: pd.DataFrame) -> pd.DataFrame:
    """The two H4 outcomes per fund-filing (raw, before winsorizing)."""
    w = m.dropna(subset=["mark", "mark_next"])
    wd = w.groupby(["ticker", "period"]).apply(
        lambda g: -100.0 * np.average(g["mark_next"] - g["mark"], weights=g["principal"]),
        include_groups=False).rename("writedown_pts")
    s = m.dropna(subset=["y_1"])
    na = s.groupby(["ticker", "period"]).apply(
        lambda g: float((g["principal"] * g["y_1"]).sum() / g["principal"].sum()),
        include_groups=False).rename("new_na_rate")
    return pd.concat([wd, na], axis=1).reset_index()


def winsor(x: pd.Series) -> pd.Series:
    lo, hi = x.quantile(list(prereg.H4_WINSOR))
    return x.clip(lo, hi)


def matrix(d: pd.DataFrame, regressor: str, extra: tuple[str, ...] = (),
           fund_effects: bool = False) -> tuple[np.ndarray, list[str]]:
    """[regressor, controls, extra, at_barrier, quarter dummies (+ fund dummies), constant]."""
    cols = [regressor, *prereg.H4_CONTROLS, *extra]
    parts = [d[cols].astype(float)]
    if d["at_barrier"].any():
        parts.append(d[["at_barrier"]])
    parts.append(pd.get_dummies(d["quarter"], prefix="q", drop_first=True, dtype=float))
    if fund_effects:
        parts.append(pd.get_dummies(d["ticker"], prefix="f", drop_first=True, dtype=float))
    x = pd.concat(parts, axis=1)
    x.insert(len(x.columns), "const", 1.0)
    return x.to_numpy(float), list(x.columns)
