"""Phase 8 section 11, fund side: the fund that listed, randomization inference for the
across-manager fund-type gap, and the count that decides the bond timing test.

    python scripts/mf772_phase8_rest_funds.py

Rules: preregistration.md, Phase 8 section 11 and its change-log entry of 2026-11-26 ("the rest"),
items (2) to (4). Description and inference only; the Phase 7 verdicts stand. Writes aggregates
to outputs/survival-corps/phase8/:
  rest_listing.csv        MSDL's mark minus other managers' marks, before and after listing
  rest_ri.csv             randomization inference over manager sides
  rest_timing_names.csv   every borrower whose key matches a TRACE issuer, and why it counts
  rest_funds_summary.json
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm

ANALYSIS = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ANALYSIS))
from src.mf772 import absorb, outcomes, prereg  # noqa: E402
from src.mf772 import crossmarks as cm  # noqa: E402
from src.mf772db import borrower as br  # noqa: E402
from src.mf772db.io import PANELS  # noqa: E402

OUT = ANALYSIS / "outputs" / "survival-corps" / "phase8"
FMT = {"index": False, "float_format": "%.10g", "lineterminator": "\n"}
BQ = ["borrower_key", "period"]


def _ols(y: np.ndarray, X: np.ndarray, groups: np.ndarray) -> dict:
    r = sm.OLS(y, X).fit(cov_type="cluster", cov_kwds={"groups": pd.factorize(groups)[0]})
    lo, hi = r.conf_int()[-1]
    return {"coef": float(r.params[-1]), "se": float(r.bse[-1]), "lo95": float(lo),
            "hi95": float(hi), "p": float(r.pvalues[-1])}


def listing(d: pd.DataFrame) -> pd.DataFrame:
    flips = d.groupby("ticker")["traded"].nunique()
    fund = flips[flips > 1].index.tolist()
    rows = []
    for t in fund:
        own = d[d["ticker"] == t]
        mgr = own["manager"].iloc[0]
        oth = d[d["manager"] != mgr].groupby(BQ)["pts"].agg(["mean", "size"]).reset_index()
        x = own.merge(oth, on=BQ, how="inner")
        x["gap"] = x["pts"] - x["mean"]
        x["after"] = x["traded"].astype(float)
        listed = x.loc[x["after"] == 1, "period"].min()
        for label, part in (("before", x[x["after"] == 0]), ("after", x[x["after"] == 1])):
            rows.append({"ticker": t, "spec": f"mean gap {label}", "rows": len(part),
                         "borrowers": part["borrower_key"].nunique(), "listed_from": listed,
                         **_ols(part["gap"].to_numpy(), np.ones((len(part), 1)),
                                part["borrower_key"].to_numpy())})
        rows.append({"ticker": t, "spec": "after minus before", "rows": len(x),
                     "borrowers": x["borrower_key"].nunique(), "listed_from": listed,
                     **_ols(x["gap"].to_numpy(), sm.add_constant(x["after"].to_numpy()),
                            x["borrower_key"].to_numpy())})
        both = x.groupby("borrower_key")["after"].transform("nunique") == 2
        b = x[both]
        z = absorb.demean(b[["gap", "after"]].to_numpy(float), b["borrower_key"].to_numpy())
        rows.append({"ticker": t, "spec": "after minus before, borrower effects", "rows": len(b),
                     "borrowers": b["borrower_key"].nunique(), "listed_from": listed,
                     **_ols(z[:, 0], z[:, 1:], b["borrower_key"].to_numpy())})
    return pd.DataFrame(rows)


def ri(a: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    a = a.reset_index(drop=True)
    cell = pd.factorize(a["cell"])[0]
    unit_of_row = a["manager"].astype(str) + " | " + a["nt"].astype(int).astype(str)
    units, uidx = np.unique(unit_of_row, return_inverse=True)
    lab = np.array([float(u.endswith("| 1")) for u in units])
    n_cell = np.bincount(cell)
    y = a["pts"].to_numpy(float)
    yd = y - (np.bincount(cell, y) / n_cell)[cell]

    def beta(x: np.ndarray) -> float:
        xd = x - (np.bincount(cell, x) / n_cell)[cell]
        ss = float(xd @ xd)
        return float(xd @ yd / ss) if ss > 0 else np.nan

    obs = beta(lab[uidx])
    rng = np.random.Generator(np.random.PCG64(prereg.SEED_RI))
    draws = np.array([beta(rng.permutation(lab)[uidx]) for _ in range(prereg.RI_REPS)])
    ok = draws[~np.isnan(draws)]
    p1 = (1 + int((ok >= obs).sum())) / (len(ok) + 1)
    p2 = (1 + int((np.abs(ok) >= abs(obs)).sum())) / (len(ok) + 1)
    out = {"statistic": "OLS non-traded coefficient, borrower-quarter effects", "observed": obs,
           "units": len(units), "non_traded_units": int(lab.sum()), "draws": len(ok),
           "p_one_sided": p1, "p_two_sided": p2, "draw_q025": float(np.quantile(ok, 0.025)),
           "draw_q975": float(np.quantile(ok, 0.975)), "rows": len(a),
           "cells": int(a["cell"].nunique())}
    return pd.DataFrame([out]), {"units": units.tolist()}


def timing_names() -> pd.DataFrame:
    q = pd.read_parquet(PANELS / "loan_quarter.parquet",
                        columns=["ticker", "borrower_key", "period", "lien_main", "principal",
                                 "mark"])
    q["period"] = q["period"].astype(str)
    b = pd.read_parquet(PANELS / "bond_week.parquet", columns=["issuer", "week",
                                                                "spread_gsw_bp"])
    b = b.dropna(subset=["spread_gsw_bp"])
    b["key"] = b["issuer"].map(br._norm)
    b = b[b["key"].isin(set(q["borrower_key"]))]
    b["qi"] = pd.PeriodIndex(pd.to_datetime(b["week"]), freq="Q").asi8
    bq = set(zip(b["key"], b["qi"], strict=True))
    names = b.groupby("key")["issuer"].agg(lambda s: "; ".join(sorted(set(s))))
    pos = pd.read_parquet(PANELS / "loan_position.parquet", columns=["ticker", "period"])
    fidx = outcomes.filing_index(pos)[["ticker", "period", "fidx"]].drop_duplicates()
    fidx["period"] = fidx["period"].astype(str)
    s = q[q["borrower_key"].isin(names.index) & q["lien_main"].isin(prereg.LIENS_IN)
          & q["principal"].gt(0) & q["mark"].notna()]
    s = s.merge(fidx, on=["ticker", "period"], how="left", validate="many_to_one")
    s["qi"] = pd.PeriodIndex(s["period"], freq="Q").asi8
    s = s.sort_values(["ticker", "borrower_key", "fidx"])
    prev = s.groupby(["ticker", "borrower_key"])["fidx"].shift(1)
    prev_qi = s.groupby(["ticker", "borrower_key"])["qi"].shift(1)
    s["pair"] = (s["fidx"] - prev) == 1
    s["lead_ok"] = s["pair"].to_numpy() & np.array(
        [pd.notna(p) and (k, int(p)) in bq and (k, int(p) - 1) in bq
         for k, p in zip(s["borrower_key"], prev_qi, strict=True)])
    s["same_q"] = [(k, p) in bq for k, p in zip(s["borrower_key"], s["qi"], strict=True)]
    g = s.groupby("borrower_key").agg(funds=("ticker", lambda t: ", ".join(sorted(set(t)))),
                                      rows=("period", "size"), lien=("lien_main", "first"),
                                      quarters_with_bond=("same_q", "sum"),
                                      lead_pairs=("lead_ok", "sum"))
    g = g.join(names.rename("trace_issuer"))
    g["plain_match"] = g["quarters_with_bond"] > 0
    g["counts"] = g["lead_pairs"] > 0
    return g.reset_index()


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    q = pd.read_parquet(PANELS / "loan_quarter.parquet",
                        columns=["ticker", "manager", "traded", "borrower_key", "period",
                                 "principal", "non_accrual", "mark", "lien_main", "tranches"])
    d = cm.sample(q)
    li = listing(d)
    print(li.to_string(), flush=True)
    rt, units = ri(cm.across(d))
    saved = json.loads((ANALYSIS / "outputs" / "survival-corps" / "phase7" /
                        "marks_summary.json").read_text())
    ref = next(r for r in saved["rows"] if r["spec"] == "base" and r["sample"] == "across")
    if not np.isclose(rt.at[0, "observed"], ref["coef"], rtol=1e-8):
        raise ValueError("observed coefficient differs from Phase 7")
    rt["phase7_wild_p"] = ref["p"]
    print(rt.T.to_string(), flush=True)
    tn = timing_names()
    print(tn.to_string(), flush=True)
    n_plain, n_count = int(tn["plain_match"].sum()), int(tn["counts"].sum())
    for name, t in (("rest_listing", li), ("rest_ri", rt), ("rest_timing_names", tn)):
        t.to_csv(OUT / f"{name}.csv", **FMT)
    summary = {"listing_funds": sorted(li["ticker"].unique().tolist()),
               "listing_is_test": li["ticker"].nunique() >= prereg.LISTING_MIN_FUNDS,
               "listing": li.to_dict("records"), "ri": rt.to_dict("records")[0], **units,
               "timing_plain_matches": n_plain, "timing_usable_borrowers": n_count,
               "timing_test_runs": n_count >= prereg.TIMING_MIN_BORROWERS}
    (OUT / "rest_funds_summary.json").write_text(json.dumps(summary, indent=2, default=float)
                                                 + "\n")
    print(json.dumps({k: v for k, v in summary.items() if k != "listing"}, indent=2,
                     default=float))


if __name__ == "__main__":
    main()
