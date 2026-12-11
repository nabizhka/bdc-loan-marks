"""Phase 7b: do non-traded funds mark the same loan higher than listed funds (H7)?

    python scripts/mf772_phase7_marks.py --tag 2026-11-21 --sim   # gate, no outcomes
    python scripts/mf772_phase7_marks.py --tag 2026-11-21         # the tests

Inputs: the loan_quarter panel. Settings: src/mf772/prereg.py, H7 block (fixed 2026-11-25).
Writes aggregates only, to outputs/survival-corps/phase7/:
  marks_sim_checks.csv, marks_sample.csv, h7_marks.csv, marks_summary.json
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
from src.mf772 import absorb, prereg, wildboot  # noqa: E402
from src.mf772 import crossmarks as cm  # noqa: E402
from src.mf772db.io import PANELS  # noqa: E402

OUT = ANALYSIS / "outputs" / "survival-corps" / "phase7"
FMT = {"index": False, "float_format": "%.10g", "lineterminator": "\n"}
BETA_SIM = 1.0                                   # planted gap, points of face


def load() -> dict:
    q = pd.read_parquet(PANELS / "loan_quarter.parquet",
                        columns=["ticker", "manager", "traded", "borrower_key", "period",
                                 "principal", "non_accrual", "mark", "lien_main", "tranches"])
    d = cm.sample(q)
    a, w = cm.across(d), cm.within(d)
    funnel = [("loan-quarters", len(q)), ("accruing, Phase 3 classes, with a mark", len(d)),
              ("across: rows", len(a)), ("across: borrower-quarters", a["cell"].nunique()),
              ("across: managers", a["manager"].nunique()),
              ("within: rows", len(w)), ("within: manager-borrower-quarters", w["cell"].nunique()),
              ("within: managers", w["manager"].nunique())]
    return {"d": d, "a": a, "w": w, "funnel": funnel}


def boot(z: dict, j: int, reps: int, seed: int, weights: str) -> dict:
    return wildboot.wild_cluster_t_fast(z["y"], z["X"], z["groups"], j, reps, seed,
                                        weights=weights, df_absorbed=z["df_absorbed"])


def _sim_one(x: pd.DataFrame, weights: str, restricted: bool,
             rng: np.random.Generator) -> tuple[int, int]:
    z = cm.design(x)
    cell = pd.factorize(x["cell"])[0]
    mgr = pd.factorize(x["manager"])[0]
    fund = pd.factorize(x["ticker"])[0]
    rej = cover = 0
    for _ in range(prereg.H7_SIM_REPS):
        y = (rng.normal(0, 5, cell.max() + 1)[cell] + rng.normal(0, 1, mgr.max() + 1)[mgr]
             + rng.normal(0, 0.5, fund.max() + 1)[fund] + rng.normal(0, 3, len(x)))
        yd = absorb.demean(y, x["cell"].to_numpy())
        seed = int(rng.integers(2**31))
        args = (z["X"], z["groups"], 0, prereg.H7_SIM_BOOT, seed)
        if restricted:   # null-imposed: size from p at 0, coverage from p at the planted value
            kw = {"weights": weights, "df_absorbed": z["df_absorbed"]}
            rej += wildboot.wild_cluster_restricted(yd, *args, 0.0, **kw)["p_boot"] < 0.05
            cover += wildboot.wild_cluster_restricted(yd + BETA_SIM * z["X"][:, 0], *args,
                                                      BETA_SIM, **kw)["p_boot"] >= 0.05
            continue
        r0 = wildboot.wild_cluster_t_fast(yd, *args, weights=weights,
                                          df_absorbed=z["df_absorbed"])
        r1 = wildboot.wild_cluster_t_fast(yd + BETA_SIM * z["X"][:, 0], *args, weights=weights,
                                          df_absorbed=z["df_absorbed"])
        rej += not (r0["lo"] <= 0 <= r0["hi"])
        cover += r1["lo"] <= BETA_SIM <= r1["hi"]
    return rej, cover


def simulate(x: dict) -> pd.DataFrame:
    """No non-traded effect; borrower-quarter, manager and fund styles on the real holdings."""
    rng = np.random.Generator(np.random.PCG64(prereg.SEED_H7))
    lo, hi = prereg.H4_SIM_SIZE
    n = prereg.H7_SIM_REPS
    rows = []
    for label, s, wts, rst in [("across managers", x["a"], "webb", True),
                               ("within managers", x["w"], "webb", False)]:
        rej, cover = _sim_one(s, wts, rst, rng)
        rows += [{"check": f"{label} size", "planted": 0.0, "datasets": n, "rate": rej / n,
                  "passes": lo <= rej / n <= hi},
                 {"check": f"{label} coverage", "planted": BETA_SIM, "datasets": n,
                  "rate": cover / n, "passes": cover / n >= prereg.H4_SIM_COVER}]
        print(rows[-2], rows[-1], flush=True)
    return pd.DataFrame(rows)


def row(label: str, sample: str, role: str, x: pd.DataFrame, weights: str,
        flag: str | None = None, y: str = "pts") -> dict:
    z = cm.design(x, y, flag)
    j = 1 if flag else 0
    if sample == "across":   # null-imposed, interval by test inversion (change log 2026-11-25)
        r = wildboot.wild_cluster_restricted_ci(z["y"], z["X"], z["groups"], j,
                                                prereg.H7_BOOT_REPS, prereg.SEED_H7, weights,
                                                z["df_absorbed"])
    else:
        r = boot(z, j, prereg.H7_BOOT_REPS, prereg.SEED_H7, weights)
    if sample == "within" and not flag:
        ok = r["lo"] <= 0 <= r["hi"] and -prereg.H7_EQUIV <= r["lo"] and r["hi"] <= prereg.H7_EQUIV
    else:
        ok = r["lo"] > 0
    return {"spec": label, "sample": sample, "role": role,
            "term": f"non-traded x {flag}" if flag else "non-traded",
            "coef": r["coef"], "se": r["se"], "lo": r["lo"], "hi": r["hi"], "p": r["p_boot"],
            "n": z["n"], "cells": z["cells"], "managers": z["managers"], "funds": z["funds"],
            "raw_gap": z["raw_gap"], "weights": weights,
            "supported": bool(ok) if role == "test" else np.nan}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--tag", required=True, help="database build tag the inputs come from")
    ap.add_argument("--sim", action="store_true", help="run only the simulation gate")
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    x = load()
    pd.DataFrame(x["funnel"], columns=["step", "rows"]).to_csv(OUT / "marks_sample.csv", **FMT)
    if args.sim:
        sim = simulate(x)
        sim.to_csv(OUT / "marks_sim_checks.csv", **FMT)
        print(sim.to_string(index=False))
        sys.exit(0 if sim["passes"].all() else 1)
    sim = pd.read_csv(OUT / "marks_sim_checks.csv")
    across_ok = bool(sim.loc[sim["check"].str.startswith("across"), "passes"].all())
    within_ok = bool(sim.loc[sim["check"].str.startswith("within"), "passes"].all())
    a, w = x["a"], x["w"]
    big = a["manager"].value_counts().index[0]
    lo, hi = a["pts"].quantile(list(prereg.H7_WINSOR))
    aw = a.assign(pts_w=a["pts"].clip(lo, hi))
    wrole = "test" if within_ok else "description"
    arole = "test" if across_ok else "description"
    rows = [row("base", "across", arole, a, "webb"),
            row("stressed loans", "across", arole, a, "webb", "stress"),
            row("2026 redemption wave", "across", arole, a, "webb", "wave"),
            row("base", "within", wrole, w, "webb"),
            row("single tranche, same lien", "across", "robustness", cm.single_tranche(a),
                "webb"),
            row(f"largest manager dropped ({big})", "across", "robustness",
                a[a["manager"] != big], "webb"),
            row("marks winsorized 1/99", "across", "robustness", aw, "webb", y="pts_w"),
            row("single tranche, same lien", "within", "robustness", cm.single_tranche(w),
                "webb")]
    out = pd.DataFrame(rows)
    out.to_csv(OUT / "h7_marks.csv", **FMT)
    print(out[["spec", "sample", "term", "coef", "lo", "hi", "p", "raw_gap"]].to_string())
    summ = {"tag": args.tag, "across_gate_passed": across_ok, "within_gate_passed": within_ok,
            "largest_manager": str(big),
            "rows": out.to_dict(orient="records")}
    (OUT / "marks_summary.json").write_text(json.dumps(summ, indent=2, default=float) + "\n")


if __name__ == "__main__":
    main()
