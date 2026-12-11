"""Phase 3: do loan marks predict non-accrual (H1), and is the implied default right (H2)?

    python scripts/mf772_phase3_loans.py --tag 2026-11-21

Inputs: data/csv/mf772/derived/loan_quarter_lq.csv (from mf772_derive.py) and the panels.
Settings: src/mf772/prereg.py (fixed before this script first ran).
Writes aggregates only, to outputs/survival-corps/phase3/:
  h1_logit.csv          slope on log lambda-Q by spec and horizon, borrower-clustered SE
  h2_by_bucket.csv      implied vs realized by lambda-Q bucket and horizon, bootstrap CI
  h2_by_lien.csv, h2_by_quarter.csv, h2_pooled_by_recovery.csv
  h2_late_test.csv      buckets >= 16%: is the ratio below 1?
  h2_predefault.csv     loans that later default, 1-4 filings before the flag (description)
  sample.csv, summary.json
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ANALYSIS = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ANALYSIS))
from src.mf772 import calibration, hazard, outcomes, prereg  # noqa: E402
from src.mf772db.io import PANELS  # noqa: E402

LQ = ANALYSIS / "data" / "csv" / "mf772" / "derived" / "loan_quarter_lq.csv"
OUT = ANALYSIS / "outputs" / "survival-corps" / "phase3"
FMT = {"index": False, "float_format": "%.10g", "lineterminator": "\n"}
K = prereg.HORIZONS_Q


def build(ev: pd.DataFrame | None = None) -> tuple[pd.DataFrame, pd.DataFrame]:
    """At-risk loan-quarters with lambda-Q, controls and y_1..y_4; plus the sample funnel.
    `ev` replaces the non-accrual events (Phase 8 broader events reuse this build)."""
    q = pd.read_parquet(PANELS / "loan_quarter.parquet")
    if ev is None:
        pos = pd.read_parquet(PANELS / "loan_position.parquet", columns=["ticker", "period"])
        ev = outcomes.events(q, outcomes.filing_index(pos), K)
    lq = pd.read_csv(LQ, dtype={"borrower_key": str, "period": str})
    key = ["ticker", "borrower_key", "period"]
    d = lq.merge(q[[*key, "principal"]], on=key, how="left", validate="one_to_one")
    d = d.merge(ev.drop(columns=["fidx"]), on=key, how="left", validate="one_to_one")
    funnel = [("derived lambda-Q rows", len(d)), ("never on non-accrual before", 0),
              ("observed at least one step", 0)]
    d = d[d["at_risk"].astype(bool)]
    funnel[1] = (funnel[1][0], len(d))
    d = d[d["y_1"].notna()]
    funnel[2] = (funnel[2][0], len(d))
    d["log_principal"] = np.log(d["principal"])
    d["pik"] = d["pik"].astype(bool)
    for tag in ["base", *[f"r{round(r * 100)}" for r in prereg.RECOVERY_GRID]]:
        d[f"x_{tag}"] = np.log(np.maximum(d[f"lq_{tag}"], prereg.LQ_FLOOR))
        for f in ("censored", "capped"):
            d[f"{f}_{tag}"] = d[f"{f}_{tag}"].astype(bool)
    d = d.merge(index_return(), on="period", how="left", validate="many_to_one")
    rows = [{"step": s, "rows": n} for s, n in funnel]
    for k in K:
        rows.append({"step": f"horizon {k}: observed at step {k}",
                     "rows": int(d[f"y_{k}"].notna().sum())})
    return d.reset_index(drop=True), pd.DataFrame(rows)


def index_return() -> pd.DataFrame:
    """Loan-index total return over each quarter ending on a filing period."""
    m = pd.read_parquet(PANELS / "market_daily.parquet", columns=["date", prereg.LOAN_INDEX])
    m = m.dropna().sort_values("date")
    m["date"] = pd.to_datetime(m["date"]).astype("datetime64[ns]")
    ends = pd.DataFrame({"period": pd.date_range("2022-06-30", "2026-09-30", freq="QE")})
    ends["period"] = ends["period"].astype("datetime64[ns]")
    lvl = pd.merge_asof(ends, m, left_on="period", right_on="date", direction="backward")
    lvl["index_return_q"] = lvl[prereg.LOAN_INDEX].pct_change() * 100   # percent
    lvl["period"] = lvl["period"].dt.strftime("%Y-%m-%d")
    return lvl[["period", "index_return_q"]].dropna()


def h1(d: pd.DataFrame, cluster: str | list[str] = prereg.CLUSTER) -> pd.DataFrame:
    specs = {"base": ("base", True, d),
             "loan index instead of quarter effects": ("base", False, d),
             "maturity not filled": ("base", True, d[~d["ttm_any_filled"].astype(bool)])}
    for r in prereg.RECOVERY_GRID:
        specs[f"recovery {r:.0%} for every lien"] = (f"r{round(r * 100)}", True, d)
    out = []
    for name, (tag, qfe, data) in specs.items():
        cats = ["ticker", "lien_main", "sector", "vintage"] + (["period"] if qfe else [])
        numeric = ["log_principal"] + ([] if qfe else ["index_return_q"])
        for k in K:
            s = data[data[f"y_{k}"].notna()]
            res = hazard.fit(s, f"y_{k}", f"x_{tag}", cats,
                             ["pik", f"censored_{tag}", f"capped_{tag}"], numeric,
                             cluster, bases={"lien_main": prereg.H1_BASE_LIEN})
            out.append({"spec": name, "k": k, **res})
            print(f"H1 {name} k={k}: beta {res['beta']:.3f} (se {res['se']:.3f}), "
                  f"{res['events']} events", flush=True)
    return pd.DataFrame(out)


def h2(d: pd.DataFrame) -> dict[str, pd.DataFrame]:
    edges = [*prereg.LQ_BUCKETS, np.inf]
    d = d.assign(bucket=pd.cut(d["lq_base"], edges, right=False).astype(str),
                 bucket_lo=pd.cut(d["lq_base"], edges, right=False).map(lambda b: b.left)
                 .astype(float))
    t = {}
    run = {"h2_by_bucket": ["bucket_lo", "bucket"], "h2_by_lien": ["lien_main"],
           "h2_by_quarter": ["period"]}
    for name, by in run.items():
        t[name] = calibration.table(d, by, "lq_base", K, prereg.BOOT_REPS, prereg.SEED_BOOT)
        print(f"{name} done", flush=True)
    t["h2_by_bucket"]["bucket_lo"] = t["h2_by_bucket"]["bucket_lo"].astype(float)
    t["h2_by_bucket"] = t["h2_by_bucket"].sort_values(["bucket_lo", "k"]).reset_index(drop=True)
    pooled = []
    for tag in ["base", *[f"r{round(r * 100)}" for r in prereg.RECOVERY_GRID]]:
        p = calibration.table(d, [], f"lq_{tag}", K, prereg.BOOT_REPS, prereg.SEED_BOOT)
        pooled.append(p.assign(recovery=tag).drop(columns="cell"))
    t["h2_pooled_by_recovery"] = pd.concat(pooled, ignore_index=True)
    b = t["h2_by_bucket"]
    late = b[b["bucket_lo"] >= prereg.LATE_BUCKET_MIN].copy()
    late["below_1"] = late["ratio_hi95"] < 1
    t["h2_late_test"] = late
    t["h2_predefault"] = predefault(d)
    return t


def predefault(d: pd.DataFrame) -> pd.DataFrame:
    """Rows j filings before a loan's first non-accrual. Conditioned on default: description."""
    rows = [{"group": "all at-risk rows", "j": np.nan, "rows": len(d),
             "median_mark": d["mark"].median(), "median_lq": d["lq_base"].median(),
             "mean_implied_pd_j": np.nan}]
    for j in K:
        s = d[d["steps_to_na"] == j]
        rows.append({"group": "later default", "j": j, "rows": len(s),
                     "median_mark": s["mark"].median(), "median_lq": s["lq_base"].median(),
                     "mean_implied_pd_j": float((1 - np.exp(-s["lq_base"] * j / 4)).mean())})
    return pd.DataFrame(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tag", required=True, help="database build tag the inputs come from")
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    d, funnel = build()
    funnel.to_csv(OUT / "sample.csv", **FMT)
    h1t = h1(d)
    h1t.to_csv(OUT / "h1_logit.csv", **FMT)
    tables = h2(d)
    for name, t in tables.items():
        t.to_csv(OUT / f"{name}.csv", **FMT)
    base = h1t[h1t["spec"] == "base"].set_index("k")
    pooled = tables["h2_pooled_by_recovery"]
    pooled = pooled[pooled["recovery"] == "base"].set_index("k")
    summary = {"tag": args.tag, "rows": len(d),
               "h1_base": {int(k): {c: float(base.at[k, c]) for c in ("beta", "se", "p")}
                           for k in K},
               "h2_pooled_base": {int(k): {c: float(pooled.at[k, c])
                                           for c in ("ratio", "ratio_lo95", "ratio_hi95")}
                                  for k in K},
               "late_test_cells_below_1": int(tables["h2_late_test"]["below_1"].sum()),
               "late_test_cells": len(tables["h2_late_test"])}
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
