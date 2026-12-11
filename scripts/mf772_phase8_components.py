"""Phase 8 section 5: what the loan ratio is made of.

    python scripts/mf772_phase8_components.py

Variants next to the Phase 3 pooled ratio (7.0 at four filings): repayment in the solve, fair
value over cost, a loan's first two quarters out, capped rows out, probabilities and the median
in place of mean intensities, and the log intensity split into a spread part and a mark part in
the Phase 3 logit. Rules: preregistration.md, Phase 8 section 5 and its change-log entry of
2026-11-26. Description only. Writes aggregates to outputs/survival-corps/phase8/:
  components_ratio_pooled.csv  pooled implied over realized, one to four filings, per variant
  components_ratio_bucket.csv  by implied bucket at four filings, per variant
  components_logit.csv         one-filing slope per variant; spread and mark parts at 1 to 4
  components_prob_median.csv   probability ratio and median ratio, one to four filings
  components_summary.json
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
from src.mf772 import (  # noqa: E402
    calibration,
    components,
    hazard,
    intensity,
    maturity,
    outcomes,
    prereg,
)
from src.mf772.curves import zero_rows  # noqa: E402
from src.mf772db.io import PANELS  # noqa: E402

OUT = ANALYSIS / "outputs" / "survival-corps" / "phase8"
K = prereg.HORIZONS_Q
KEY = ["ticker", "borrower_key", "period"]
CATS = ["ticker", "lien_main", "sector", "vintage", "period"]
DUMMIES = ["pik", "censored_base", "capped_base"]
EDGES = [*prereg.LQ_BUCKETS, np.inf]


def prepay_rate() -> dict:
    """Exits at the next filing of at-risk loans marked at PREPAY_MARK_MIN or above."""
    q = pd.read_parquet(PANELS / "loan_quarter.parquet")
    pos = pd.read_parquet(PANELS / "loan_position.parquet", columns=["ticker", "period"])
    ev = outcomes.events(q, outcomes.filing_index(pos), K)
    lq = pd.read_csv(ph3.LQ, dtype={"borrower_key": str, "period": str},
                     usecols=[*KEY, "mark"])
    d = lq.merge(q[[*KEY, "exit_next"]], on=KEY, validate="one_to_one").merge(
        ev[[*KEY, "at_risk"]], on=KEY, validate="one_to_one")
    h = d[d["at_risk"].astype(bool) & (d["mark"] >= prereg.PREPAY_MARK_MIN)
          & d["exit_next"].notna()]
    share = float(h["exit_next"].astype(float).mean())
    return {"rows": len(h), "exits": int(h["exit_next"].sum()), "per_filing": share,
            "per_year": float(-4 * np.log(1 - share))}


def resolve(base: pd.DataFrame, mark_col: str, prepay: float,
            rec_by_lien: dict[str, float] | None = None) -> pd.DataFrame:
    """Solve lambda-Q again on the Phase 3 rows with another mark and/or a repayment rate.
    rec_by_lien replaces the assumed recovery by lien (Phase 8 section 12)."""
    lq = pd.read_csv(ph3.LQ, dtype={"borrower_key": str, "period": str},
                     usecols=[*KEY, "mark", "spread", "ttm_years", "recovery_base"])
    d = base[KEY].merge(lq, on=KEY, how="left", validate="one_to_one")
    # full-precision maturity from the tranches: the CSV's rounded one can cross a grid step
    pos = pd.read_parquet(PANELS / "loan_position.parquet",
                          columns=[*KEY, "funded", "principal", "ttm_years_filled",
                                   "ttm_filled_flag"])
    d = d.merge(maturity.shift_ttm(pos, 0.0, "filled"), on=KEY, how="left",
                validate="one_to_one", suffixes=("_csv", ""))
    if mark_col != "mark":
        q = pd.read_parquet(PANELS / "loan_quarter.parquet", columns=[*KEY, "fair_value", "cost"])
        d = d.merge(q, on=KEY, how="left", validate="one_to_one")
        d["mark"] = d["fair_value"] / d["cost"]
    if rec_by_lien is not None:
        d["recovery_base"] = base["lien_main"].map(rec_by_lien).to_numpy(float)
    z = zero_rows(pd.read_parquet(PANELS / "market_daily.parquet"), pd.to_datetime(d["period"]))
    h, cens, cap = intensity.solve_blocks(z, d["ttm_years"].to_numpy(float),
                                          d["mark"].to_numpy(float), d["spread"].to_numpy(float),
                                          d["recovery_base"].to_numpy(float), prepay=prepay)
    out = base.copy()
    out["lq_base"], out["censored_base"], out["capped_base"] = h, cens, cap
    out["mark"] = d["mark"].to_numpy(float)
    out["x_base"] = np.log(np.maximum(h, prereg.LQ_FLOOR))
    return out


def bucket(d: pd.DataFrame) -> pd.Series:
    return pd.cut(d["lq_base"], EDGES, right=False).map(lambda b: b.left).astype(float)


def k1(d: pd.DataFrame) -> dict:
    s = d[d["y_1"].notna()]
    return hazard.fit(s, "y_1", "x_base", CATS, DUMMIES, ["log_principal"], prereg.CLUSTER,
                      {"lien_main": prereg.H1_BASE_LIEN})


def split_logit(d: pd.DataFrame) -> list[dict]:
    d = d.copy()
    d["x_spread"] = np.log(d["spread"] / (1 - d["recovery_base"]))
    d["x_mark"] = d["x_base"] - d["x_spread"]
    rows = []
    for k in K:
        s = d[d[f"y_{k}"].notna()]
        for part, other in (("x_spread", "x_mark"), ("x_mark", "x_spread")):
            r = hazard.fit(s, f"y_{k}", part, CATS, DUMMIES, ["log_principal", other],
                           prereg.CLUSTER, {"lien_main": prereg.H1_BASE_LIEN})
            rows.append({"variant": "spread and mark parts", "term": part, "k": k, **r})
    return rows


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    base, _ = ph3.build()
    q = pd.read_parquet(PANELS / "loan_quarter.parquet", columns=[*KEY, "q"])
    base = base.merge(q, on=KEY, how="left", validate="one_to_one")
    check = resolve(base, "mark", 0.0)
    gap = float(np.abs(check["lq_base"] - base["lq_base"]).max())
    if gap > 1e-7:                      # bisection and CSV digits; maturity check gave 1.5e-8
        raise ValueError(f"re-solve at zero repayment moved lambda-Q by {gap}")
    pr = prepay_rate()
    early = base["q"] < prereg.RATIO_DROP_FIRST_Q
    variants = {
        "base (Phase 3)": base,
        f"repayment {pr['per_year']:.3f} a year in the solve": resolve(base, "mark",
                                                                        pr["per_year"]),
        "fair value over cost": resolve(base, "fair_value_over_cost", 0.0),
        "first two quarters out": base[~(early & (base["vintage"] != "on book at start"))],
        "first two quarters out, literal": base[~early],
        "capped rows out": base[~base["capped_base"]],
    }
    pooled, buckets, logits = [], [], []
    for name, d in variants.items():
        d = d.reset_index(drop=True)
        t = calibration.table(d, [], "lq_base", K, prereg.BOOT_REPS, prereg.SEED_BOOT)
        pooled.append(t.drop(columns="cell").assign(variant=name,
                                                    mean_mark=float(d["mark"].mean())))
        d["bucket_lo"] = bucket(d)
        b = calibration.table(d, ["bucket_lo"], "lq_base", K, prereg.BOOT_REPS, prereg.SEED_BOOT)
        buckets.append(b[b["k"] == 4].assign(variant=name))
        logits.append({"variant": name, "term": "x_base", "k": 1, **k1(d)})
        r4 = t.loc[t["k"] == 4].iloc[0]
        print(f"{name}: rows {len(d)}, mean lq {r4['mean_lq']:.4f}, ratio k4 {r4['ratio']:.3f} "
              f"({r4['ratio_lo95']:.2f} to {r4['ratio_hi95']:.2f}), beta {logits[-1]['beta']:.3f}",
              flush=True)
    logits += split_logit(base)
    pm = components.prob_and_median(base, "lq_base", K, prereg.BOOT_REPS, prereg.SEED_BOOT)
    t0 = pooled[0].set_index("k")
    if not np.allclose(pm["realized_pd"], t0.loc[list(K), "realized_pd"], rtol=1e-12):
        raise ValueError("probability table's realized default differs from calibration.table")
    tables = {"components_ratio_pooled": pd.concat(pooled, ignore_index=True),
              "components_ratio_bucket": pd.concat(buckets, ignore_index=True),
              "components_logit": pd.DataFrame(logits).drop(columns=["params"], errors="ignore"),
              "components_prob_median": pm}
    for name, t in tables.items():
        t.to_csv(OUT / f"{name}.csv", **ph3.FMT)
    rp = tables["components_ratio_pooled"]
    r4 = rp[rp["k"] == 4].set_index("variant")
    summary = {"repayment_rate": pr, "zero_repayment_max_gap": gap,
               "ratio_k4": {v: [float(r4.at[v, c]) for c in ("ratio", "ratio_lo95", "ratio_hi95")]
                            for v in r4.index},
               "mean_lq_k4": {v: float(r4.at[v, "mean_lq"]) for v in r4.index},
               "beta_k1": {r["variant"]: float(r["beta"]) for r in logits if r["k"] == 1
                           and r["term"] == "x_base"},
               "split_k1": {r["term"]: [float(r["beta"]), float(r["ci_lo"]), float(r["ci_hi"])]
                            for r in logits if r["k"] == 1 and r["variant"].startswith("spread")},
               "prob_median_k4": pm[pm["k"] == 4].iloc[0].to_dict()}
    (OUT / "components_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
