"""Phase 8 section 2: broader default events (distressed exits and switches to payment in kind).

    python scripts/mf772_phase8_broad.py

Inputs: the Phase 3 build (loan_quarter_lq.csv and the panels). Rules: preregistration.md,
Phase 8 section 2 and its change-log entry of 2026-11-26. Settings: prereg.py ALT_*.
Everything here is a description; no verdict changes. Writes aggregates only, to
outputs/survival-corps/phase8/:
  broad_events.csv        rows and events by event set, horizon and kind of first event
  broad_logit.csv         Phase 3 base model with each event set (slope on log lambda-Q)
  broad_ratio_pooled.csv  implied over realized, pooled, every event set (seed as Phase 3)
  broad_ratio_bucket.csv  the same by lambda-Q bucket, broad event sets
  broad_cif.csv           non-accrual: Kaplan-Meier (exits censored) vs Aalen-Johansen
  broad_summary.json
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ANALYSIS = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ANALYSIS))
from scripts import mf772_phase3_loans as ph3  # noqa: E402
from src.mf772 import broad, calibration, hazard, outcomes, prereg  # noqa: E402
from src.mf772db.io import PANELS  # noqa: E402

OUT = ANALYSIS / "outputs" / "survival-corps" / "phase8"
FMT = ph3.FMT
K = prereg.HORIZONS_Q
NA, NA_PIK = ("non_accrual",), prereg.ALT_K1_EVENTS
CATS = ["ticker", "lien_main", "sector", "vintage", "period"]
DUMMIES = ["pik", "censored_base", "capped_base"]
BASES = {"lien_main": prereg.H1_BASE_LIEN}
MARKS = (prereg.ALT_DISTRESS_MARK, prereg.ALT_DISTRESS_MARK_ALT)


def event_sets() -> list[dict]:
    """(name, kinds, threshold, exit rule, horizons used in the logit)."""
    sets = [{"events": "non-accrual (Phase 3)", "kinds": NA, "mark_min": MARKS[0],
             "exits": "any", "k_logit": K}]
    for m in MARKS:
        sets.append({"events": "non-accrual + PIK switch", "kinds": NA_PIK, "mark_min": m,
                     "exits": "any", "k_logit": K})
    for ex in prereg.ALT_EXIT_RULES:
        for m in MARKS:   # k = 1 left out: a distressed exit is defined by the regressor's mark
            sets.append({"events": "broad", "kinds": broad.KINDS, "mark_min": m, "exits": ex,
                         "k_logit": K[1:]})
    return sets


def label(s: dict) -> dict:
    return {"event_set": s["events"], "mark_below": s["mark_min"], "exits": s["exits"]}


def counts(d: pd.DataFrame, s: dict) -> list[dict]:
    rows = []
    for k in K:
        y = d[f"y_{k}"]
        row = {**label(s), "k": k, "rows": int(y.notna().sum()), "events": int((y == 1).sum())}
        for kind in broad.KINDS:
            row[f"first_{kind}"] = int(((y == 1) & (d["ev_kind"] == kind)).sum())
        rows.append(row)
    return rows


def logit(d: pd.DataFrame, s: dict) -> list[dict]:
    out = []
    for k in s["k_logit"]:
        sub = d[d[f"y_{k}"].notna()]
        res = hazard.fit(sub, f"y_{k}", "x_base", CATS, DUMMIES, ["log_principal"],
                         prereg.CLUSTER, BASES)
        out.append({**label(s), "k": k, **res})
        print(f"{s['events']} {s['mark_min']} {s['exits']} k={k}: beta {res['beta']:.3f} "
              f"(se {res['se']:.3f}), {res['events']} events", flush=True)
    return out


def ratios(d: pd.DataFrame, s: dict, by_bucket: bool) -> pd.DataFrame:
    if not by_bucket:
        t = calibration.table(d, [], "lq_base", K, prereg.BOOT_REPS, prereg.SEED_BOOT)
        return t.drop(columns="cell").assign(**label(s))
    edges = [*prereg.LQ_BUCKETS, np.inf]
    cut = pd.cut(d["lq_base"], edges, right=False)
    d = d.assign(bucket=cut.astype(str), bucket_lo=cut.map(lambda b: b.left).astype(float))
    t = calibration.table(d, ["bucket_lo", "bucket"], "lq_base", K, prereg.BOOT_REPS,
                          prereg.SEED_BOOT)
    t["bucket_lo"] = t["bucket_lo"].astype(float)
    return t.sort_values(["bucket_lo", "k"]).reset_index(drop=True).assign(**label(s))


def cif_table(q: pd.DataFrame, filings: pd.DataFrame) -> pd.DataFrame:
    """Non-accrual among the Phase 3 loan rows at risk, keeping rows that exit at step 1 (the
    Phase 3 sample drops them, which is right for Kaplan-Meier, not for competing risks)."""
    lq = pd.read_csv(ph3.LQ, dtype={"borrower_key": str, "period": str},
                     usecols=["ticker", "borrower_key", "period"])
    key = ["ticker", "borrower_key", "period"]
    tabs = []
    for m in MARKS:
        ev = broad.events(q, filings, K, m, NA)
        d = lq.merge(ev, on=key, how="left", validate="one_to_one")
        d = d[d["at_risk"].astype(bool) & (d["y_1"].notna() | (d["exit_step"] == 1))]
        rules = {f"exits with last mark at or above {m:.2f}": ~d["exit_distressed"]}
        if m == MARKS[0]:
            rules["every exit"] = pd.Series(True, index=d.index)
        for name, comp in rules.items():
            t = broad.cif(d, K, comp, prereg.ALT_AJ_REPS, prereg.SEED_ALT_AJ)
            tabs.append(t.assign(competing=name, rows_t=len(d)))
    return pd.concat(tabs, ignore_index=True)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    q = pd.read_parquet(PANELS / "loan_quarter.parquet")
    pos = pd.read_parquet(PANELS / "loan_position.parquet", columns=["ticker", "period"])
    filings = outcomes.filing_index(pos)
    cnt, lg, pooled, bucket = [], [], [], []
    for s in event_sets():
        ev = broad.events(q, filings, K, s["mark_min"], s["kinds"], s["exits"])
        d, _ = ph3.build(ev)
        cnt += counts(d, s)
        lg += logit(d, s)
        pooled.append(ratios(d, s, by_bucket=False))
        if s["events"] == "broad":
            bucket.append(ratios(d, s, by_bucket=True))
    tables = {"broad_events": pd.DataFrame(cnt), "broad_logit": pd.DataFrame(lg),
              "broad_ratio_pooled": pd.concat(pooled, ignore_index=True),
              "broad_ratio_bucket": pd.concat(bucket, ignore_index=True),
              "broad_cif": cif_table(q, filings)}
    for name, t in tables.items():
        t.to_csv(OUT / f"{name}.csv", **FMT)
    lgt, pl, cf = tables["broad_logit"], tables["broad_ratio_pooled"], tables["broad_cif"]
    summary = {
        "logit_beta": {f"{r['event_set']} | {r['mark_below']} | {r['exits']} | k={r['k']}":
                       {"beta": float(r["beta"]), "ci_lo": float(r["ci_lo"]),
                        "ci_hi": float(r["ci_hi"]), "events": int(r["events"])}
                       for r in lgt.to_dict("records")},
        "pooled_ratio_k4": {f"{r['event_set']} | {r['mark_below']} | {r['exits']}":
                            [float(r["ratio"]), float(r["ratio_lo95"]), float(r["ratio_hi95"])]
                            for r in pl[pl["k"] == 4].to_dict("records")},
        "nonaccrual_k4": {r["competing"]: {"km": float(r["km"]), "aj": float(r["aj"])}
                          for r in cf[cf["k"] == 4].to_dict("records")},
    }
    (OUT / "broad_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
