"""Cross-check the model-based realized intensity against S&P's rating-based default rates.

Source of the published rates: S&P Global Ratings, "Default, Transition, and Recovery: 2024
Annual Global Corporate Default And Rating Transition Study," March 27, 2025, table "Global
corporate average cumulative default rates, 1981-2024," p. 55
(raw/quant/survival-corp/FTS20250331162126.pdf). Values are typed from that table.

Input: outputs/survival-corps/phase4/h3_by_rating.csv (Phase 4). Output:
outputs/survival-corps/phase4/lambda_p_vs_sp.csv. Deterministic, no data pull.
Run: python scripts/mf772_phase4_rating_check.py
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

OUT = Path(__file__).resolve().parents[1] / "outputs" / "survival-corps" / "phase4"

# Cumulative default rate in percent, years 1, 3, 5 (S&P 2024 study, p. 55).
SP_CUM = {
    "AAA": (0.00, 0.13, 0.34), "AA": (0.02, 0.11, 0.28), "A": (0.05, 0.19, 0.39),
    "BBB": (0.14, 0.67, 1.36), "BB": (0.56, 3.12, 5.75), "B": (2.93, 10.46, 15.60),
    "CCC/C": (26.12, 41.32, 46.53),
}
# Our rating groups. Two-grade groups take the simple average of the grades' rates, a
# stated simplification (we don't have S&P's issuer counts by grade).
GROUPS = {"AAA to AA": ("AAA", "AA"), "A": ("A",), "BBB": ("BBB",), "BB": ("BB",),
          "B and below": ("B", "CCC/C")}
HORIZONS = {"1y": (0, 1), "3y": (1, 3), "5y": (2, 5)}


def sp_intensity(group: str, horizon: str) -> float:
    i, t = HORIZONS[horizon]
    pd_cum = np.mean([SP_CUM[g][i] for g in GROUPS[group]]) / 100.0
    return float(-np.log1p(-pd_cum) / t)


def main() -> None:
    d = pd.read_csv(OUT / "h3_by_rating.csv")
    d = d[d["rating_group"].isin(list(GROUPS))].copy()
    d["sp_lp"] = [sp_intensity(g, h) for g, h in zip(d["rating_group"], d["horizon"], strict=True)]
    d["model_over_sp"] = d["mean_lp"] / d["sp_lp"].replace(0.0, np.nan)
    d["lq_over_sp_lp"] = d["mean_lq"] / d["sp_lp"].replace(0.0, np.nan)
    cols = ["rating_group", "horizon", "rows", "mean_lq", "mean_lp", "sp_lp", "model_over_sp",
            "ratio", "lq_over_sp_lp"]
    pooled = []
    # Rated issuer-months, ratio of means as in Phase 4. "ex B and below" drops the six-issuer
    # cell, whose S&P rate mixes B with CCC/C and swings the pooled 1-year figure.
    for label, keep in (("pooled rated", list(GROUPS)),
                        ("pooled rated ex B and below", [g for g in GROUPS if g != "B and below"])):
        for h, g in d[d["rating_group"].isin(keep)].groupby("horizon"):
            w = g["rows"]
            lq, lp, sp = (float(np.average(g[c], weights=w))
                          for c in ("mean_lq", "mean_lp", "sp_lp"))
            pooled.append({"rating_group": label, "horizon": h, "rows": int(w.sum()),
                           "mean_lq": lq, "mean_lp": lp, "sp_lp": sp, "model_over_sp": lp / sp,
                           "ratio": lq / lp, "lq_over_sp_lp": lq / sp})
    d = pd.concat([d, pd.DataFrame(pooled)], ignore_index=True)
    d[cols].to_csv(OUT / "lambda_p_vs_sp.csv", index=False, float_format="%.6g")
    print(d[cols].to_string(index=False))


if __name__ == "__main__":
    main()
