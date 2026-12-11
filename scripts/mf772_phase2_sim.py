"""Phase 2: every MF772 solver recovers a known answer on simulated data, before real data.

    python scripts/mf772_phase2_sim.py [--reps 200]

Writes outputs/survival-corps/phase2/ (synthetic numbers only, safe to commit):
  lq_roundtrip.csv   intensity solver: planted h vs recovered, plus cases that must flag
  breach_check.csv   Black-Cox formula vs Monte Carlo, with and without the payout rate
  merton_check.csv   Merton solve recovers planted assets and asset vol
  hazard_power.csv   logit default model: rejection rate at planted betas (size at beta = 0)
  summary.json       pass/fail per check
Exits 1 if any check fails.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm

ANALYSIS = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ANALYSIS))
from src.mf772 import intensity, prereg, structural  # noqa: E402
from src.mf772.curves import TENORS  # noqa: E402
from src.mf772db.io import PANELS  # noqa: E402

OUT = ANALYSIS / "outputs" / "survival-corps" / "phase2"
BGK = 0.5826  # Broadie-Glasserman-Kou continuity correction for discrete monitoring


def lq_roundtrip(n: int = 20000) -> tuple[pd.DataFrame, dict]:
    rng = np.random.Generator(np.random.PCG64(prereg.SEED_LQ))
    level = rng.uniform(0.005, 0.06, n)
    slope = rng.uniform(-0.01, 0.02, n)
    z = level[:, None] + slope[:, None] * np.log(TENORS)[None, :] / np.log(30)
    ttm = rng.uniform(prereg.TTM_MIN, 10.0, n)
    spread = rng.uniform(prereg.SPREAD_MIN, prereg.SPREAD_MAX, n)
    rec = rng.choice(prereg.RECOVERY_GRID, n)
    h = rng.uniform(0.0, 0.5, n)
    lg = intensity.legs(z, ttm)
    mark = intensity.value(lg, h, spread, rec)
    got, cens, cap = intensity.solve(lg, mark, spread, rec)
    err = np.abs(got - h)
    frame = pd.DataFrame({"ttm": ttm, "spread": spread, "recovery": rec, "h_true": h,
                          "h_solved": got, "abs_error": err, "censored": cens, "capped": cap})
    # Cases that must flag: marks above the default-free value, marks below recovery.
    v0 = intensity.value(lg, np.zeros(n), spread, rec)
    _, c_hi, _ = intensity.solve(lg, v0 + 0.01, spread, rec)
    _, _, c_lo = intensity.solve(lg, rec - 0.01, spread, rec)
    res = {"max_abs_error": float(err[~cens].max()), "censored_planted": int(cens.sum()),
           "flags_above_default_free": float(c_hi.mean()),
           "flags_below_recovery": float(c_lo.mean())}
    res["pass"] = bool(res["max_abs_error"] < 1e-8 and res["flags_above_default_free"] == 1.0
                       and res["flags_below_recovery"] == 1.0)
    return frame, res


def breach_check(paths: int = 200_000, steps: int = 252) -> tuple[pd.DataFrame, dict]:
    rng = np.random.Generator(np.random.PCG64(prereg.SEED_BREACH))
    t, rows = prereg.BREACH_T, []
    for a_over_b in (1.10, 1.25, 1.50):
        for sa in (0.05, 0.10, 0.20):
            for delta in (0.0, 0.10):
                r, b = 0.04, 1.0
                a = a_over_b * b
                exact = structural.breach_probability(a, b, sa, r, delta, t)
                no_delta = structural.breach_probability(a, b, sa, r, 0.0, t)
                shift = b * np.exp(BGK * sa * np.sqrt(t / steps))   # moved toward the path
                mc, se = structural.breach_monte_carlo(a, shift, sa, r, delta, t, paths, steps, rng)
                rows.append({"a_over_b": a_over_b, "sigma_a": sa, "delta": delta,
                             "formula": exact, "formula_without_delta": no_delta,
                             "mc_bgk": mc, "mc_se": se,
                             "z_formula": (exact - mc) / max(se, 1e-12),
                             "z_without_delta": (no_delta - mc) / max(se, 1e-12)})
    frame = pd.DataFrame(rows)
    tol = 4.0
    informative = frame[frame["mc_bgk"] > 0.001]
    paid = informative[informative["delta"] > 0]
    res = {"max_abs_z_formula": float(informative["z_formula"].abs().max()),
           "share_rejected_without_delta": float((paid["z_without_delta"].abs() > tol).mean()),
           "cases": len(frame), "informative_cases": len(informative)}
    res["pass"] = bool(res["max_abs_z_formula"] < tol and res["share_rejected_without_delta"] > 0.5)
    return frame, res


def merton_check() -> tuple[pd.DataFrame, dict]:
    rows = []
    for a in (1.6, 2.0, 3.0):
        for sa in (0.05, 0.10, 0.20):
            liab, r, t = 1.0, 0.04, prereg.MERTON_T
            e, se = structural.merton_equity(a, sa, liab, r, t)
            ga, gsa, ok = structural.merton_solve(e, se, liab, r, t)
            rows.append({"a_true": a, "sa_true": sa, "a_solved": ga, "sa_solved": gsa, "ok": ok,
                         "rel_error_a": abs(ga / a - 1), "rel_error_sa": abs(gsa / sa - 1)})
    frame = pd.DataFrame(rows)
    worst = float(frame[["rel_error_a", "rel_error_sa"]].max().max())
    return frame, {"max_rel_error": worst, "pass": bool(frame["ok"].all() and worst < 1e-6)}


def panel_shape() -> tuple[int, int, float]:
    """Rows that pass the pre-registered filters, funds, and the per-row event rate."""
    q = pd.read_parquet(PANELS / "loan_quarter.parquet",
                        columns=["ticker", "lien_main", "spread", "ttm_years", "non_accrual",
                                 "first_na"])
    keep = (~q["non_accrual"] & q["lien_main"].isin(prereg.LIENS_IN)
            & q["spread"].between(prereg.SPREAD_MIN, prereg.SPREAD_MAX)
            & (q["ttm_years"] >= prereg.TTM_MIN))
    rate = float(q["first_na"].sum() / len(q))   # 470 events over all rows, a known total
    return int(keep.sum()), int(q.loc[keep, "ticker"].nunique()), rate


def hazard_power(reps: int) -> tuple[pd.DataFrame, dict]:
    n, funds, rate = panel_shape()
    rng = np.random.Generator(np.random.PCG64(prereg.SEED_POWER))
    quarters = 17
    rows = []
    for beta in (0.0, 0.1, 0.2, 0.3, 0.5):
        reject, est = 0, []
        for _ in range(reps):
            fund = rng.integers(0, funds, n)
            qtr = rng.integers(0, quarters, n)
            x = rng.standard_normal(n)                      # log lambda-Q, standardized
            eta = (np.log(rate / (1 - rate)) + rng.normal(0, 0.3, funds)[fund]
                   + rng.normal(0, 0.3, quarters)[qtr] + beta * x)
            y = rng.random(n) < 1 / (1 + np.exp(-eta))
            dummies = pd.get_dummies(pd.DataFrame({"f": fund, "q": qtr}).astype(str),
                                     drop_first=True, dtype=float)
            design = np.column_stack([np.ones(n), x, dummies.to_numpy()])
            fit = sm.Logit(y.astype(float), design).fit(disp=0, method="newton", maxiter=50)
            est.append(fit.params[1])
            reject += abs(fit.tvalues[1]) > 1.96
        rows.append({"beta_per_sd": beta, "reps": reps, "rejection_rate": reject / reps,
                     "mean_beta_hat": float(np.mean(est)), "sd_beta_hat": float(np.std(est)),
                     "rows": n, "funds": funds, "event_rate": rate})
        print(f"power beta={beta}: {reject / reps:.3f}", flush=True)
    frame = pd.DataFrame(rows)
    size = float(frame.loc[frame["beta_per_sd"] == 0, "rejection_rate"].iloc[0])
    bias = float((frame["mean_beta_hat"] - frame["beta_per_sd"]).abs().max())
    size_band = 1.96 * np.sqrt(0.05 * 0.95 / reps) + 0.01
    res = {"size_at_beta0": size, "max_abs_bias": bias,
           "power": dict(zip(frame["beta_per_sd"].astype(str), frame["rejection_rate"],
                             strict=True)),
           "pass": bool(abs(size - 0.05) < size_band and bias < 0.05)}
    return frame, res


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reps", type=int, default=200)
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    summary = {}
    for name, fn in (("lq_roundtrip", lq_roundtrip), ("breach_check", breach_check),
                     ("merton_check", merton_check),
                     ("hazard_power", lambda: hazard_power(args.reps))):
        frame, res = fn()
        frame.to_csv(OUT / f"{name}.csv", index=False, float_format="%.10g")
        summary[name] = res
        print(name, json.dumps(res), flush=True)
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    if not all(v["pass"] for v in summary.values()):
        raise SystemExit("a phase-2 check failed; see summary.json")


if __name__ == "__main__":
    main()
