"""Phase 8 section 12, first item: the recovery the marks imply, and the loan ratio on it.

    python scripts/mf772_phase8_recovery.py

For each counted first non-accrual, the fund's mark in the flagged quarter (fair value over
principal, and over cost) is a recovery. Its mean by lien replaces the assumed recovery, the
Phase 3 rows are solved again, and the pooled and by-lien ratios are rebuilt with the Phase 3
bootstrap. Rules: preregistration.md, Phase 8 section 12, and its change-log entry of
2026-11-26. Exploratory. Writes aggregates to outputs/survival-corps/phase8/:
  recovery_at_flag.csv       by lien and pooled: flags, mean (95% interval), median, quartiles
  recovery_ratio_pooled.csv  pooled ratio, one to four filings, per recovery version
  recovery_ratio_lien.csv    ratio by lien at four filings, per recovery version
  recovery_summary.json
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
from scripts.mf772_phase8_components import resolve  # noqa: E402
from src.mf772 import calibration, prereg, recovery  # noqa: E402
from src.mf772db.io import PANELS  # noqa: E402

OUT = ANALYSIS / "outputs" / "survival-corps" / "phase8"
K = prereg.HORIZONS_Q


def measured(s: pd.DataFrame, col: str) -> dict[str, dict[str, float]]:
    """Recovery by lien from the summary: mean, lower and upper bound; assumed if few flags."""
    out: dict[str, dict[str, float]] = {}
    for lien, assumed in prereg.RECOVERY_BASE.items():
        r = s[(s["lien"] == lien) & (s["measure"] == col)]
        if r.empty or int(r["flags"].iloc[0]) < prereg.RECOVERY_MIN_FLAGS:
            out[lien] = {"mean": assumed, "lo": assumed, "hi": assumed, "measured": 0.0}
        else:
            # a recovery of par above 1 would make default a gain; the solve needs it below 1
            cap = 0.99
            out[lien] = {"mean": min(float(r["mean"].iloc[0]), cap),
                         "lo": min(float(r["mean_lo95"].iloc[0]), cap),
                         "hi": min(float(r["mean_hi95"].iloc[0]), cap), "measured": 1.0}
    return out


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    base, _ = ph3.build()
    q = pd.read_parquet(PANELS / "loan_quarter.parquet")
    flags = recovery.at_flag(q, base, prereg.LIENS_IN)
    s = recovery.summary(flags, prereg.BOOT_REPS, prereg.SEED_BOOT)
    s.to_csv(OUT / "recovery_at_flag.csv", **ph3.FMT)
    print(s.to_string(index=False), flush=True)

    check = resolve(base, "mark", 0.0, dict(prereg.RECOVERY_BASE))
    gap = float(np.abs(check["lq_base"] - base["lq_base"]).max())
    if gap > 1e-7:
        raise ValueError(f"re-solve at the assumed recovery moved lambda-Q by {gap}")

    versions: dict[str, dict[str, float]] = {"assumed (Phase 3)": dict(prereg.RECOVERY_BASE)}
    rec = {"par": measured(s, "rec_par"), "cost": measured(s, "rec_cost")}
    for m, label in (("par", "mark at the flag"), ("cost", "fair value over cost at the flag")):
        for b, suffix in (("mean", ""), ("lo", ", lower bound"), ("hi", ", upper bound")):
            versions[label + suffix] = {lien: v[b] for lien, v in rec[m].items()}

    pooled, by_lien = [], []
    for name, r in versions.items():
        d = base if name.startswith("assumed") else resolve(base, "mark", 0.0, r)
        t = calibration.table(d, [], "lq_base", K, prereg.BOOT_REPS, prereg.SEED_BOOT)
        pooled.append(t.drop(columns="cell").assign(
            version=name, share_capped=float(d["capped_base"].mean()),
            share_censored=float(d["censored_base"].mean())))
        b = calibration.table(d, ["lien_main"], "lq_base", K, prereg.BOOT_REPS,
                              prereg.SEED_BOOT)
        by_lien.append(b[b["k"] == 4].assign(version=name,
                                             recovery=b["lien_main"].map(r)))
        r4 = t[t["k"] == 4].iloc[0]
        print(f"{name}: mean lq {r4['mean_lq']:.4f}, ratio k4 {r4['ratio']:.3f} "
              f"({r4['ratio_lo95']:.2f} to {r4['ratio_hi95']:.2f})", flush=True)
    pooled_t = pd.concat(pooled, ignore_index=True)
    p0 = pooled_t[(pooled_t["version"] == "assumed (Phase 3)") & (pooled_t["k"] == 4)].iloc[0]
    ref = pd.read_csv(ANALYSIS / "outputs" / "survival-corps" / "phase3" /
                      "h2_pooled_by_recovery.csv")
    ref4 = ref[(ref["recovery"] == "base") & (ref["k"] == 4)].iloc[0]
    if not np.isclose(p0["ratio"], ref4["ratio"], rtol=1e-9):
        raise ValueError(f"assumed-recovery ratio {p0['ratio']} is not Phase 3's {ref4['ratio']}")
    pooled_t.to_csv(OUT / "recovery_ratio_pooled.csv", **ph3.FMT)
    pd.concat(by_lien, ignore_index=True).to_csv(OUT / "recovery_ratio_lien.csv", **ph3.FMT)

    r4 = pooled_t[pooled_t["k"] == 4].set_index("version")
    summary = {"assumed_resolve_max_gap": gap, "flags": int(len(flags)),
               "recovery_used": {k: v for k, v in rec["par"].items()},
               "recovery_used_cost": {k: v for k, v in rec["cost"].items()},
               "ratio_k4": {v: [float(r4.at[v, c]) for c in ("ratio", "ratio_lo95", "ratio_hi95")]
                            for v in r4.index},
               "mean_lq_k4": {v: float(r4.at[v, "mean_lq"]) for v in r4.index}}
    (OUT / "recovery_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
