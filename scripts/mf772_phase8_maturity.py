"""Phase 8 section 3: maturity sensitivity of the mark-implied intensity.

    python scripts/mf772_phase8_maturity.py

Filled tranche maturities (as written), or every maturity (added, change log 2026-11-26), move
1 year shorter or longer; the intensity is solved again with the Phase 3 recovery, curve and
solver, on the Phase 3 sample. Description only. Writes aggregates to
outputs/survival-corps/phase8/:
  maturity_shift.csv          rows moved, rows floored at one quarter, mean maturity and intensity
  maturity_logit.csv          one-filing slope on log intensity, Phase 3 base model
  maturity_ratio_pooled.csv   pooled implied over realized, one to four filings (Phase 3 seed)
  maturity_summary.json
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
from src.mf772 import calibration, hazard, intensity, maturity, prereg  # noqa: E402
from src.mf772.curves import zero_rows  # noqa: E402
from src.mf772db.io import PANELS  # noqa: E402

OUT = ANALYSIS / "outputs" / "survival-corps" / "phase8"
K = prereg.HORIZONS_Q
KEY = maturity.KEY
CATS = ["ticker", "lien_main", "sector", "vintage", "period"]
DUMMIES = ["pik", "censored_base", "capped_base"]


def variants() -> list[tuple[str, float]]:
    out = [("all", 0.0)]                                   # check: must give Phase 3
    for which in prereg.MAT_SHIFT_WHICH:
        out += [(which, s) for s in prereg.MAT_SHIFT_Y]
    return out


def solve(lq: pd.DataFrame, pos: pd.DataFrame, z: np.ndarray, which: str, shift: float
          ) -> tuple[pd.DataFrame, dict]:
    m = maturity.shift_ttm(pos, shift, which)
    d = lq.merge(m, on=KEY, how="left", validate="one_to_one", suffixes=("_db", ""))
    if d["ttm_years"].isna().any():
        raise ValueError("a loan-quarter has no rebuilt maturity")
    h, cens, cap = intensity.solve_blocks(z, d["ttm_years"].to_numpy(float),
                                          d["mark"].to_numpy(float), d["spread"].to_numpy(float),
                                          d["recovery_base"].to_numpy(float))
    new = pd.DataFrame({**{c: d[c] for c in KEY}, "lq_base": h, "censored_base": cens,
                        "capped_base": cap})
    stats = {"maturities": which, "shift_years": shift,
             "rows_moved": int(((d["ttm_years"] - d["ttm_years_db"]).abs() > 1e-6).sum()),
             "rows_floored": int(d["floored"].sum()), "mean_ttm": float(d["ttm_years"].mean()),
             "mean_lq": float(h.mean()),
             "max_abs_lq_change": float(np.abs(h - d["lq_base"].to_numpy(float)).max())}
    return new, stats


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    lq = pd.read_csv(ph3.LQ, dtype={"borrower_key": str, "period": str},
                     usecols=[*KEY, "mark", "spread", "ttm_years", "recovery_base", "lq_base"])
    pos = pd.read_parquet(PANELS / "loan_position.parquet",
                          columns=[*KEY, "funded", "principal", "ttm_years_filled",
                                   "ttm_filled_flag"])
    z = zero_rows(pd.read_parquet(PANELS / "market_daily.parquet"), pd.to_datetime(lq["period"]))
    base, _ = ph3.build()
    shift_rows, logit_rows, ratio_tabs = [], [], []
    for which, shift in variants():
        new, stats = solve(lq, pos, z, which, shift)
        d = base.drop(columns=["lq_base", "censored_base", "capped_base", "x_base"]).merge(
            new, on=KEY, how="left", validate="one_to_one")
        d["x_base"] = np.log(np.maximum(d["lq_base"], prereg.LQ_FLOOR))
        for c in ("censored_base", "capped_base"):
            d[c] = d[c].astype(bool)
        label = {"maturities": which, "shift_years": shift}
        s = d[d["y_1"].notna()]
        res = hazard.fit(s, "y_1", "x_base", CATS, DUMMIES, ["log_principal"], prereg.CLUSTER,
                         {"lien_main": prereg.H1_BASE_LIEN})
        logit_rows.append({**label, "k": 1, **res})
        t = calibration.table(d, [], "lq_base", K, prereg.BOOT_REPS, prereg.SEED_BOOT)
        ratio_tabs.append(t.drop(columns="cell").assign(**label))
        stats["sample_mean_lq"] = float(d["lq_base"].mean())
        shift_rows.append(stats)
        print(f"{which} {shift:+.0f}y: beta {res['beta']:.4f}, ratio k4 "
              f"{t.loc[t['k'] == 4, 'ratio'].iloc[0]:.3f}", flush=True)
    tables = {"maturity_shift": pd.DataFrame(shift_rows),
              "maturity_logit": pd.DataFrame(logit_rows),
              "maturity_ratio_pooled": pd.concat(ratio_tabs, ignore_index=True)}
    for name, t in tables.items():
        t.to_csv(OUT / f"{name}.csv", **ph3.FMT)
    lg, rt = tables["maturity_logit"], tables["maturity_ratio_pooled"]
    summary = {f"{r['maturities']} {r['shift_years']:+.0f}y": {
        "beta_k1": float(r["beta"]), "ci_k1": [float(r["ci_lo"]), float(r["ci_hi"])],
        "ratio_k4": [float(x) for x in rt[(rt["maturities"] == r["maturities"])
                                          & (rt["shift_years"] == r["shift_years"])
                                          & (rt["k"] == 4)][["ratio", "ratio_lo95",
                                                             "ratio_hi95"]].iloc[0]]}
        for r in lg.to_dict("records")}
    (OUT / "maturity_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
