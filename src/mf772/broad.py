"""Phase 8 section 2: broader default events for a loan in a fund, and a competing-risk curve.

Kinds of event (a loan is ticker x borrower_key, steps are the fund's filings, as in Phase 3):
  non_accrual  the first non-accrual flag (the Phase 3 event)
  pik_switch   the first quarter paying in kind after a cash-pay quarter, mark < mark_min then
  exit         absent from the fund's next filing while the fund files, last mark < mark_min;
               dated at the first missing filing, one step after the loan's last row
exits="final" counts only an exit the loan never comes back from; a return is then a gap that
censors. A loan is at risk until its first event of the kinds in use. y_k as in outcomes.py.
Rules: docs/preregistration.md, Phase 8 section 2 and the change log.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import sparse

from .outcomes import KEY

KINDS = ("non_accrual", "pik_switch", "exit")


def events(q: pd.DataFrame, filings: pd.DataFrame, horizons: tuple[int, ...], mark_min: float,
           kinds: tuple[str, ...] = KINDS, exits: str = "any") -> pd.DataFrame:
    """One row per loan_quarter row: at_risk, vintage, steps_to_ev, ev_kind, y_k, and the
    run's exit (exit_step from this row, exit_distressed) for the competing-risk curve."""
    if "non_accrual" not in kinds or not set(kinds) <= set(KINDS) or exits not in ("any", "final"):
        raise ValueError(f"bad kinds {kinds} or exits {exits}")
    cols = [*KEY, "period", "non_accrual", "first_na", "first_pik", "mark", "exit_next"]
    d = q[cols].merge(filings, on=["ticker", "period"], how="left", validate="many_to_one")
    if d["fidx"].isna().any():
        raise ValueError("a loan_quarter period is missing from its fund's filing list")
    d = d.sort_values([*KEY, "fidx"], kind="mergesort").reset_index(drop=True)
    loan = [d["ticker"], d["borrower_key"]]
    g = d.groupby(KEY, sort=False)
    prior_na = g["non_accrual"].cummax().groupby(loan).shift(fill_value=False).astype(bool)
    run = g["fidx"].diff().ne(1).cumsum()
    run_last = d.groupby(run)["fidx"].transform("max")
    distressed = (d["mark"] < mark_min).astype(float)
    exit_row = d["exit_next"].fillna(False).astype(bool)
    cand = {"non_accrual": d["fidx"].where(d["first_na"].astype(bool))}
    if "pik_switch" in kinds:
        cand["pik_switch"] = d["fidx"].where(d["first_pik"].astype(bool) & distressed.astype(bool))
    if "exit" in kinds:
        ok = exit_row & distressed.astype(bool)
        if exits == "final":
            ok &= d["fidx"] == g["fidx"].transform("max")
        cand["exit"] = (d["fidx"] + 1).where(ok)
    first = pd.DataFrame({k: v.groupby(loan).transform("min") for k, v in cand.items()})
    ev_fidx = first.min(axis=1)
    ev_kind = first.fillna(np.inf).idxmin(axis=1).where(ev_fidx.notna())   # tie: earlier kind
    d["at_risk"] = ~d["non_accrual"].astype(bool) & ~prior_na & ~(d["fidx"] >= ev_fidx)
    reach = run_last + (ev_kind == "exit").astype(int)      # an exit sits one past the run
    steps = ev_fidx - d["fidx"]
    d["steps_to_ev"] = steps.where((ev_fidx <= reach) & (steps > 0) & d["at_risk"])
    d["ev_kind"] = ev_kind.where(d["steps_to_ev"].notna())
    first_seen = g["fidx"].transform("min")
    first_year = d["period"].str[:4].where(first_seen == d["fidx"])
    d["vintage"] = first_year.groupby(loan).transform("first")
    d.loc[first_seen == 0, "vintage"] = "on book at start"
    for k in horizons:
        y = pd.Series(np.nan, index=d.index)
        later = d["steps_to_ev"].isna() | (d["steps_to_ev"] > k)
        y[(run_last >= d["fidx"] + k) & later] = 0.0
        y[d["steps_to_ev"] == k] = 1.0
        d[f"y_{k}"] = y.where(d["at_risk"])
    end = d["fidx"] == run_last
    run_exit = exit_row.astype(float).where(end).groupby(run).transform("max").eq(1)
    d["exit_step"] = (run_last + 1 - d["fidx"]).where(run_exit & d["at_risk"])
    d["exit_distressed"] = distressed.where(end).groupby(run).transform("max").eq(1)
    keep = [*KEY, "period", "fidx", "at_risk", "vintage", "steps_to_ev", "ev_kind",
            *[f"y_{k}" for k in horizons], "exit_step", "exit_distressed"]
    return d[keep]


def _curves(e: np.ndarray, r: np.ndarray, c: np.ndarray) -> dict[str, np.ndarray]:
    """Step sums (..., K) -> Kaplan-Meier (competing exits censored) and Aalen-Johansen."""
    with np.errstate(divide="ignore", invalid="ignore"):
        km = 1 - np.cumprod(1 - e / r, axis=-1)
        n = r + c
        he, hc = e / n, c / n
        s = np.cumprod(1 - he - hc, axis=-1)
        s_prev = np.concatenate([np.ones_like(s[..., :1]), s[..., :-1]], axis=-1)
        return {"km": km, "aj": np.cumsum(s_prev * he, axis=-1),
                "aj_competing": np.cumsum(s_prev * hc, axis=-1)}


def cif(d: pd.DataFrame, horizons: tuple[int, ...], compete: pd.Series, reps: int, seed: int,
        borrower: str = "borrower_key") -> pd.DataFrame:
    """Pooled non-accrual curve over at-risk rows d (y_k from the non_accrual-only events).
    compete: per row, True if the run's exit (exit_step) is a competing event, else censoring.
    Intervals: multinomial resamples of whole borrowers."""
    b, _ = pd.factorize(d[borrower], sort=True)
    nb = int(b.max()) + 1
    mats = {}
    for name in ("e", "r", "c"):
        cols = []
        for k in horizons:
            y = d[f"y_{k}"].to_numpy(float)
            v = {"e": np.nan_to_num(y), "r": (~np.isnan(y)).astype(float),
                 "c": ((d["exit_step"] == k) & compete).to_numpy(float)}[name]
            cols.append(sparse.csr_matrix((v, (b, np.zeros(len(d), int))), shape=(nb, 1)))
        mats[name] = sparse.hstack(cols).tocsr()
    tot = {k: np.asarray(v.sum(axis=0)).ravel() for k, v in mats.items()}
    point = _curves(tot["e"], tot["r"], tot["c"])
    rng = np.random.Generator(np.random.PCG64(seed))
    w = rng.multinomial(nb, np.full(nb, 1 / nb), size=reps).astype(float)
    draws = _curves(*(np.asarray(w @ mats[k].toarray()) for k in ("e", "r", "c")))
    rows = []
    for i, k in enumerate(horizons):
        row = {"k": k, "rows_step_k": int(tot["r"][i]), "events_step_k": int(tot["e"][i]),
               "competing_step_k": int(tot["c"][i])}
        for m in ("km", "aj", "aj_competing"):
            lo, hi = np.quantile(draws[m][:, i], [0.025, 0.975], method="inverted_cdf")
            row |= {m: float(point[m][i]), f"{m}_lo95": float(lo), f"{m}_hi95": float(hi)}
        rows.append(row)
    return pd.DataFrame(rows)
