"""Phase 8 section 4: loan inference (two-way clusters and the 2024 batch).

    python scripts/mf772_phase8_inference.py

Rules: preregistration.md, Phase 8 section 4 and its change-log entry of 2026-11-26.
Settings: prereg.py TWO_WAY, BATCH_QUARTER. Description only; no verdict changes. Writes
aggregates to outputs/survival-corps/phase8/:
  inference_two_way.csv     every Phase 3 slope spec at one to four filings: borrower-clustered
                            SE (Phase 3) next to borrower and fund-quarter two-way SE
  inference_disagree.csv    the disagreement slope, one-way and two-way rows (from disagree.csv)
  inference_batch_funds.csv one-filing events of the batch quarter's rows, by fund
  inference_drop_quarter.csv one-filing slope and pooled ratio, all rows / batch quarter out /
                            each row date out in turn
  inference_summary.json
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd

ANALYSIS = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ANALYSIS))
from scripts import mf772_phase3_loans as ph3  # noqa: E402
from src.mf772 import calibration, hazard, prereg  # noqa: E402

OUT = ANALYSIS / "outputs" / "survival-corps" / "phase8"
PH3 = ANALYSIS / "outputs" / "survival-corps" / "phase3" / "h1_logit.csv"
K = prereg.HORIZONS_Q
CATS = ["ticker", "lien_main", "sector", "vintage", "period"]
DUMMIES = ["pik", "censored_base", "capped_base"]


def two_way(d: pd.DataFrame) -> pd.DataFrame:
    tw = ph3.h1(d, cluster=list(prereg.TWO_WAY))
    one = pd.read_csv(PH3)[["spec", "k", "beta", "se", "p", "clusters"]]
    m = tw.merge(one, on=["spec", "k"], suffixes=("", "_borrower"), validate="one_to_one")
    if (m["beta"] - m["beta_borrower"]).abs().max() > 1e-8:
        raise ValueError("two-way fit moved the slope; it should only move the SE")
    m["se_ratio"] = m["se"] / m["se_borrower"]
    keep = ["spec", "k", "beta", "se_borrower", "p_borrower", "se", "p", "ci_lo", "ci_hi",
            "se_ratio", "rows", "events", "clusters_borrower"]
    return m[keep].rename(columns={"se": "se_two_way", "p": "p_two_way"})


def k1_and_ratio(d: pd.DataFrame, label: dict) -> dict:
    s = d[d["y_1"].notna()]
    res = hazard.fit(s, "y_1", "x_base", CATS, DUMMIES, ["log_principal"], prereg.CLUSTER,
                     {"lien_main": prereg.H1_BASE_LIEN})
    t = calibration.table(d, [], "lq_base", K, prereg.BOOT_REPS, prereg.SEED_BOOT)
    row = {**label, "rows_k1": res["rows"], "events_k1": res["events"], "beta_k1": res["beta"],
           "se_k1": res["se"], "ci_lo_k1": res["ci_lo"], "ci_hi_k1": res["ci_hi"]}
    for r in t.to_dict("records"):
        k = int(r["k"])
        row |= {f"ratio_k{k}": r["ratio"], f"ratio_k{k}_lo95": r["ratio_lo95"],
                f"ratio_k{k}_hi95": r["ratio_hi95"]}
    return row


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    d, _ = ph3.build()
    d["fund_quarter"] = d["ticker"] + "|" + d["period"]
    tw = two_way(d)
    dis = pd.read_csv(OUT / "disagree.csv")
    dis = dis[dis["spec"].str.startswith("ordinary logit")][
        ["spec", "k", "beta", "se", "ci_lo", "ci_hi", "p", "rows", "events", "clusters"]]
    ev = d[(d["period"] == prereg.BATCH_QUARTER) & (d["y_1"] == 1)]
    bf = ev.groupby("ticker").size().rename("events").reset_index()
    bf = bf.sort_values(["events", "ticker"], ascending=[False, True]).reset_index(drop=True)
    bf["share"] = bf["events"] / bf["events"].sum()
    rows = [k1_and_ratio(d, {"left_out": "none"})]
    rows.append(k1_and_ratio(d[d["period"] != prereg.BATCH_QUARTER],
                             {"left_out": f"{prereg.BATCH_QUARTER} (batch)"}))
    for p in sorted(d["period"].unique()):
        rows.append(k1_and_ratio(d[d["period"] != p], {"left_out": p}))
        print(f"left out {p}: beta {rows[-1]['beta_k1']:.4f}, ratio k4 "
              f"{rows[-1]['ratio_k4']:.3f}", flush=True)
    dq = pd.DataFrame(rows)
    tables = {"inference_two_way": tw, "inference_disagree": dis,
              "inference_batch_funds": bf, "inference_drop_quarter": dq}
    for name, t in tables.items():
        t.to_csv(OUT / f"{name}.csv", **ph3.FMT)
    loo = dq.iloc[2:]
    base_tw = tw[tw["spec"] == "base"].set_index("k")
    summary = {
        "two_way_base": {int(k): {c: float(base_tw.at[k, c]) for c in
                                  ("beta", "se_borrower", "se_two_way", "se_ratio", "p_two_way")}
                         for k in K},
        "two_way_se_ratio_range": [float(tw["se_ratio"].min()), float(tw["se_ratio"].max())],
        "batch_events_k1": int(bf["events"].sum()),
        "batch_top_fund": {"ticker": bf.at[0, "ticker"], "events": int(bf.at[0, "events"])},
        "all_rows": {c: float(dq.at[0, c]) for c in ("beta_k1", "ratio_k4")},
        "batch_out": {c: float(dq.at[1, c]) for c in ("beta_k1", "ci_lo_k1", "ci_hi_k1",
                                                       "ratio_k4", "ratio_k4_lo95",
                                                       "ratio_k4_hi95")},
        "leave_one_out_range": {c: [float(loo[c].min()), float(loo[c].max())]
                                for c in ("beta_k1", "ratio_k4")},
    }
    (OUT / "inference_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
