"""Phase 8 section 6: loans against bonds at the same risk (decides how the headline is worded).

    python scripts/mf772_phase8_riskmatch.py

Loans at four filings against bonds at 1 year, within implied-intensity buckets where both
markets have at least prereg.RISK_MATCH_MIN_ROWS rows. Bonds scored by the stock-market default
model (Phase 4 draws, model refitted in each) and by S&P average default rates by rating.
Rules: preregistration.md, Phase 8 section 6 and its change-log entry of 2026-11-26.
Writes aggregates to outputs/survival-corps/phase8/:
  riskmatch.csv          loan and bond ratios and the loan-minus-bond log ratio, by bucket,
                         scoring; bucket_in marks the buckets the rule reads
  riskmatch_spread_el.csv loans: mean spread / (1 - R) over the realized 1-year intensity
  riskmatch_summary.json the headline rule's counts and wording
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
from scripts import mf772_phase4_bonds as ph4  # noqa: E402
from scripts.mf772_phase4_rating_check import GROUPS, sp_intensity  # noqa: E402
from src.mf772 import calibration, prereg  # noqa: E402
from src.mf772db.io import PANELS  # noqa: E402

OUT = ANALYSIS / "outputs" / "survival-corps" / "phase8"
PH4 = ANALYSIS / "outputs" / "survival-corps" / "phase4" / "h3_by_bucket.csv"
EDGES = [*prereg.LQ_BUCKETS, np.inf]
N_MIN = prereg.RISK_MATCH_MIN_ROWS


def bucket(x: pd.Series) -> pd.Series:
    return pd.cut(x, EDGES, right=False).map(lambda b: b.left).astype(float)


def ci(x: np.ndarray) -> tuple[float, float, int]:
    """Percentile interval keeping +inf draws; NaN draws are dropped and counted."""
    bad = int(np.isnan(x).sum())
    x = np.sort(x[~np.isnan(x)])
    n = len(x)
    if n == 0:
        return float("nan"), float("nan"), bad
    lo = x[int(np.ceil(0.025 * n)) - 1]          # inverted_cdf, written out so inf stays in
    hi = x[int(np.ceil(0.975 * n)) - 1]
    return float(lo), float(hi), bad


def loans() -> tuple[pd.DataFrame, dict, pd.DataFrame]:
    d, _ = ph3.build()
    d["bucket_lo"] = bucket(d["lq_base"])
    t, draws = calibration.table(d, ["bucket_lo"], "lq_base", prereg.HORIZONS_Q,
                                 prereg.BOOT_REPS, prereg.SEED_BOOT, return_draws=True)
    t["bucket_lo"] = t["bucket_lo"].astype(float)
    d["spread_lgd"] = d["spread"] / (1 - d["recovery_base"])
    tabs = []
    for by in ([], ["bucket_lo"]):
        s = calibration.table(d, by, "spread_lgd", prereg.HORIZONS_Q, prereg.BOOT_REPS,
                              prereg.SEED_BOOT)
        s = s[s["k"] == 4].drop(columns=[c for c in ("cell",) if c in s])
        tabs.append(s.assign(bucket_lo=s["bucket_lo"].astype(float) if by else np.nan))
    sel = pd.concat(tabs, ignore_index=True).rename(columns={
        "mean_lq": "mean_spread_over_lgd", "ratio": "spread_over_el",
        "ratio_lo95": "spread_over_el_lo95", "ratio_hi95": "spread_over_el_hi95"})
    keep = ["bucket_lo", "rows_t", "events_through_k", "mean_spread_over_lgd", "lambda_p",
            "spread_over_el", "spread_over_el_lo95", "spread_over_el_hi95"]
    return t[t["k"] == 4].reset_index(drop=True), {"draws": draws[4]}, sel[keep]


def bonds() -> dict[str, tuple[pd.DataFrame, np.ndarray]]:
    p = pd.read_csv(ph4.DERIVED)
    p["month"] = pd.to_datetime(p["month"]).astype("datetime64[ns]")
    base = p[p["recovery"] == prereg.BOND_RECOVERY_BASE].reset_index(drop=True)
    base["bucket_lo"] = bucket(base["lq_1y"])
    m = pd.read_parquet(PANELS / "issuer_month.parquet")
    m["month_end"] = pd.to_datetime(m["month_end"]).astype("datetime64[ns]")
    _, _, model = ph4.lambda_p(m, prereg.LP_EVENT)
    tab, dr = ph4.ratios(base, ["bucket_lo"], model)
    tab["bucket_lo"] = tab["bucket_lo"].astype(float)
    tab = tab[tab["horizon"] == "1y"].reset_index(drop=True)
    old = pd.read_csv(PH4)
    old = old[old["horizon"] == "1y"].reset_index(drop=True)
    if not np.allclose(tab["ratio"], old["ratio"], rtol=1e-9):
        raise ValueError("rebuilt stock-model bucket ratios differ from the Phase 4 table")
    rated = base[base["rating_group"].isin(list(GROUPS))].copy()
    rated["sp_1y"] = rated["rating_group"].map({g: sp_intensity(g, "1y") for g in GROUPS})
    sp, sd = calibration.model_ratio_table(rated, ["bucket_lo"], {"1y": ("lq_1y", "sp_1y")},
                                           prereg.BOOT_REPS, prereg.SEED_BOND_BOOT, "permno")
    sp["bucket_lo"] = sp["bucket_lo"].astype(float)
    return {"stock-market model": (tab, dr["1y"]),
            "S&P rates by rating": (sp[sp["horizon"] == "1y"].reset_index(drop=True), sd["1y"])}


def compare(lt: pd.DataFrame, ld: np.ndarray, bt: pd.DataFrame, bd: np.ndarray,
            scoring: str) -> list[dict]:
    rows = []
    for i, r in lt.iterrows():
        j = bt.index[bt["bucket_lo"] == r["bucket_lo"]]
        if len(j) == 0:
            continue
        j = int(j[0])
        with np.errstate(divide="ignore", invalid="ignore"):
            diff = np.log(ld[:, i]) - np.log(bd[:, j])
        lo, hi, bad = ci(diff)
        lo4, hi4, _ = ci(diff[np.isfinite(diff)])          # Phase 4 handling, for reference
        b = bt.loc[j]
        lr = r["ratio"] if np.isfinite(r["ratio"]) else np.inf
        rows.append({"scoring": scoring, "bucket_lo": r["bucket_lo"],
                     "loan_rows": int(r["rows_t"]), "loan_events_1y": int(r["events_through_k"]),
                     "loan_ratio_1y": r["ratio"], "loan_ratio_lo95": r["ratio_lo95"],
                     "loan_ratio_hi95": r["ratio_hi95"],
                     "loan_draws_no_event": float(np.isinf(ld[:, i]).mean()),
                     "bond_rows": int(b["rows"]), "bond_issuers": int(b["clusters"]),
                     "bond_ratio_1y": b["ratio"], "bond_ratio_lo95": b["ratio_lo95"],
                     "bond_ratio_hi95": b["ratio_hi95"],
                     "log_diff": float(np.log(lr / b["ratio"])), "log_diff_lo95": lo,
                     "log_diff_hi95": hi, "draws_undefined": bad,
                     "log_diff_lo95_inf_dropped": lo4, "log_diff_hi95_inf_dropped": hi4,
                     "bucket_in": bool(r["rows_t"] >= N_MIN and b["rows"] >= N_MIN),
                     "loan_below_bond": bool(hi < 0)})
    return rows


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    lt, ld, sel = loans()
    rows = []
    for scoring, (bt, bd) in bonds().items():
        rows += compare(lt, ld["draws"], bt, bd, scoring)
    rm = pd.DataFrame(rows)
    rm.to_csv(OUT / "riskmatch.csv", **ph3.FMT)
    sel.to_csv(OUT / "riskmatch_spread_el.csv", **ph3.FMT)
    rule = {}
    for scoring, g in rm[rm["bucket_in"]].groupby("scoring", sort=False):
        n, below = len(g), int(g["loan_below_bond"].sum())
        rule[scoring] = {"buckets_in": [float(x) for x in g["bucket_lo"]], "buckets": n,
                         "below_0": below, "majority": bool(below > n / 2),
                         "below_0_if_inf_dropped": int((g["log_diff_hi95_inf_dropped"] < 0).sum())}
    passed = bool(rule) and all(v["majority"] for v in rule.values())
    summary = {"rule_by_scoring": rule, "rule_met": passed,
               "headline": ("loans are priced closer to their realized default than bonds"
                            if passed else "the loan-bond gap can't be told apart from zero "
                            "once risk is matched")}
    (OUT / "riskmatch_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    cols = ["scoring", "bucket_lo", "loan_rows", "loan_events_1y", "loan_ratio_1y", "bond_rows",
            "bond_ratio_1y", "log_diff", "log_diff_lo95", "log_diff_hi95", "bucket_in"]
    print(rm[cols].to_string())
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
