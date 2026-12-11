"""Phase 8 section 11, pooled loan curves: one intensity curve per lien and quarter.

    python scripts/mf772_phase8_rest_curves.py

Rules: preregistration.md, Phase 8 section 11 and its change-log entry of 2026-11-26 ("the rest"),
item (1). Description only. Writes aggregates to outputs/survival-corps/phase8/:
  rest_curves.csv          one row per lien and quarter: pieces, loans, fit
  rest_curves_ratio.csv    pooled implied/realized ratio at each k on the pooled intensity
  rest_curves_logit.csv    k = 1 Phase 3 logit with the pooled intensity, next to the base
  rest_curves_summary.json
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
from src.mf772 import calibration, hazard, intensity, maturity, poolcurve, prereg  # noqa: E402
from src.mf772.curves import zero_rows  # noqa: E402
from src.mf772db.io import PANELS  # noqa: E402

OUT = ANALYSIS / "outputs" / "survival-corps" / "phase8"
K = prereg.HORIZONS_Q
KEY = ["ticker", "borrower_key", "period"]
CATS = ["ticker", "lien_main", "sector", "vintage", "period"]
DUMMIES = ["pik", "censored_base", "capped_base"]
LOGIT_COLS = ("beta", "se", "ci_lo", "ci_hi", "p", "odds_ratio_per_sd", "sd_x", "auc_x_alone",
              "rows", "events")


def inputs(base: pd.DataFrame) -> pd.DataFrame:
    """Mark, spread, recovery and full-precision maturity for the Phase 3 rows."""
    lq = pd.read_csv(ph3.LQ, dtype={"borrower_key": str, "period": str},
                     usecols=[*KEY, "mark", "spread", "recovery_base"])
    d = base[[*KEY, "lien_main", "lq_base"]].merge(lq, on=KEY, how="left",
                                                   validate="one_to_one")
    pos = pd.read_parquet(PANELS / "loan_position.parquet",
                          columns=[*KEY, "funded", "principal", "ttm_years_filled",
                                   "ttm_filled_flag"])
    return d.merge(maturity.shift_ttm(pos, 0.0, "filled"), on=KEY, how="left",
                   validate="one_to_one")


WEIGHTS = {"as written": "own", "annuity at zero intensity": "zero"}


def curves(d: pd.DataFrame) -> pd.DataFrame:
    market = pd.read_parquet(PANELS / "market_daily.parquet")
    rows = []
    for (lien, period), g in d.groupby(["lien_main", "period"], sort=True):
        z = zero_rows(market, pd.to_datetime(g["period"]))
        lg = intensity.legs(z, g["ttm_years"].to_numpy(float))
        own = g["lq_base"].to_numpy(float)
        for label, w in WEIGHTS.items():
            f = poolcurve.fit(lg, g["mark"].to_numpy(float), g["spread"].to_numpy(float),
                              g["recovery_base"].to_numpy(float),
                              own if w == "own" else np.zeros_like(own))
            h = np.array([f["h1"], f["h2"], f["h3"]])
            rows.append({"weighting": label, "lien_main": lien, "period": period, **f,
                         "max_ttm": float(g["ttm_years"].max()), "mean_own_lq": float(own.mean()),
                         **{f"lq_pool_{k}": poolcurve.average(h, k) for k in K}})
            print(label, lien, period, {k: round(v, 4) for k, v in rows[-1].items()
                                        if k in ("h1", "h2", "h3", "rmse_pts", "mean_err_pts")},
                  flush=True)
    return pd.DataFrame(rows)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    base, _ = ph3.build()
    d = inputs(base)
    if d[["mark", "spread", "recovery_base", "ttm_years"]].isna().any().any():
        raise ValueError("a Phase 3 row lacks a pricing input")
    cv = curves(d)
    s = base[base["y_1"].notna()]
    ratios = [calibration.table(base, [], "lq_base", K, prereg.BOOT_REPS, prereg.SEED_BOOT)
              .assign(intensity="own (Phase 3)")]
    f = hazard.fit(s, "y_1", "x_base", CATS, DUMMIES, ["log_principal"], prereg.CLUSTER,
                   {"lien_main": prereg.H1_BASE_LIEN})
    logit = [{"intensity": "own (Phase 3 base)", "k": 1, **{c: f[c] for c in LOGIT_COLS}}]
    for label in WEIGHTS:
        c = cv[cv["weighting"] == label]
        b = base.merge(c[["lien_main", "period", *[f"lq_pool_{k}" for k in K]]],
                       on=["lien_main", "period"], how="left", validate="many_to_one")
        for k in K:
            t = calibration.table(b, [], f"lq_pool_{k}", K, prereg.BOOT_REPS, prereg.SEED_BOOT)
            ratios.append(t[t["k"] == k].assign(intensity=f"pooled curve, {label}"))
        b["x_pool"] = np.log(np.maximum(b["lq_pool_1"], prereg.LQ_FLOOR))
        f = hazard.fit(b[b["y_1"].notna()], "y_1", "x_pool", CATS, ["pik"], ["log_principal"],
                       prereg.CLUSTER, {"lien_main": prereg.H1_BASE_LIEN})
        logit.append({"intensity": f"pooled curve, {label}", "k": 1,
                      **{c: f[c] for c in LOGIT_COLS}})
    ratio = pd.concat(ratios, ignore_index=True).drop(columns="cell")
    logit = pd.DataFrame(logit)
    saved = pd.read_csv(ANALYSIS / "outputs" / "survival-corps" / "phase3" / "h1_logit.csv")
    ref = float(saved.loc[(saved["spec"] == "base") & (saved["k"] == 1), "beta"].iloc[0])
    if not np.isclose(logit.at[0, "beta"], ref, rtol=1e-9):
        raise ValueError("own-intensity row differs from Phase 3")
    for name, t in (("rest_curves", cv), ("rest_curves_ratio", ratio),
                    ("rest_curves_logit", logit)):
        t.to_csv(OUT / f"{name}.csv", **ph3.FMT)
    fit = cv.groupby("weighting").agg(cells=("loans", "size"), at_bound=("at_bound", "sum"),
                                      not_converged=("success", lambda x: int((~x).sum())),
                                      median_rmse_pts=("rmse_pts", "median"),
                                      median_mean_err_pts=("mean_err_pts", "median"),
                                      three_free=("n_free", lambda x: int((x == 3).sum())))
    summary = {"fit": fit.reset_index().to_dict("records"),
               "ratio": ratio[["intensity", "k", "ratio", "ratio_lo95", "ratio_hi95"]]
               .to_dict("records"),
               "logit_k1": logit.to_dict("records")}
    (OUT / "rest_curves_summary.json").write_text(json.dumps(summary, indent=2, default=float)
                                                  + "\n")
    print(json.dumps(summary, indent=2, default=float))


if __name__ == "__main__":
    main()
