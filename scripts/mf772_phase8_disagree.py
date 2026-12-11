"""Phase 8: does disagreement among managers about one borrower predict its default?

    python scripts/mf772_phase8_disagree.py --sim   # gate, no outcome joined
    python scripts/mf772_phase8_disagree.py --sim-re  # gate rerun, borrower effect
                                                              # in the coverage draw too
    python scripts/mf772_phase8_disagree.py         # the test (description only if
                                                              # the gate failed; change log)

Inputs: data/csv/mf772/derived/loan_quarter_lq.csv and the loan_quarter panel.
Rules: docs/preregistration.md, "Phase 8", section 1. Settings: prereg.py H8_*.
Writes aggregates only, to outputs/survival-corps/phase8/:
  disagree_sim_checks.csv   size, coverage and smallest detectable slope (the gate; Firth,
                            warp-speed borrower resample, plus a full-bootstrap cross-check)
  disagree_sim_checks_borrower_effect.csv  the same gate with the borrower effect (sd 0.5) in
                            the coverage draw as well as the size draw (change log 2026-11-26,
                            after the code audit); the original file stays on record
  disagree.csv              slope on disagreement by spec and horizon
  disagree_sample.csv       funnel and the shape of D
  disagree_summary.json     verdict from the k = 1 base row
"""
from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ANALYSIS = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ANALYSIS))
from src.mf772 import disagree, firth, hazard, prereg  # noqa: E402
from src.mf772db.io import PANELS  # noqa: E402

LQ = ANALYSIS / "data" / "csv" / "mf772" / "derived" / "loan_quarter_lq.csv"
OUT = ANALYSIS / "outputs" / "survival-corps" / "phase8"
PH3 = ANALYSIS / "outputs" / "survival-corps" / "phase3" / "h1_logit.csv"
FMT = {"index": False, "float_format": "%.10g", "lineterminator": "\n"}
CATS = ["lien_main", "sector", "period"]
NUM = ["mean_x", "n_managers", "log_principal"]
BASES = {"lien_main": prereg.H1_BASE_LIEN}
KEY = ["borrower_key", "period"]


def load(with_outcome: bool) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Returns the at-risk panel (y_k only if with_outcome), the manager marks, the funnel."""
    q = pd.read_parquet(PANELS / "loan_quarter.parquet")
    lq = pd.read_csv(LQ, dtype={"borrower_key": str, "period": str})
    k = ["ticker", "borrower_key", "period"]
    lq = lq.merge(q[[*k, "principal"]], on=k, how="left", validate="one_to_one")
    mm = disagree.manager_marks(lq)
    p = disagree.panel(mm)
    ev = disagree.events_borrower(q)
    cols = [*KEY, "at_risk", "held_next"] + ([f"y_{j}" for j in prereg.H8_HORIZONS_Q]
                                             if with_outcome else [])
    d = p.merge(ev[cols], on=KEY, how="left", validate="one_to_one")
    funnel = [("borrower-quarters held by 2 or more managers", len(d))]
    d = d[d["at_risk"].fillna(False).astype(bool)]
    funnel.append(("no holder flagged at or before the quarter", len(d)))
    d = d[d["held_next"].fillna(False).astype(bool)]
    funnel.append(("held by some fund the next quarter", len(d)))
    f = pd.DataFrame(funnel, columns=["step", "rows"])
    return d.reset_index(drop=True), mm, f


def fit(d: pd.DataFrame, y: str, x: str = "D", cluster: str | list[str] = "borrower_key"
        ) -> dict:
    return hazard.fit(d, y, x, CATS, [], NUM, cluster, BASES)


def phase3_rate() -> tuple[float, float]:
    """Phase 3 base k = 1 event rate and slope on log intensity (published aggregates)."""
    h = pd.read_csv(PH3)
    r = h[(h["spec"] == "base") & (h["k"] == 1)].iloc[0]
    return float(r["events"] / r["rows"]), float(r["beta"])


def _draw(d: pd.DataFrame, b: float, re_sd: float, rate: float, slope_x: float,
          rng: np.random.Generator) -> np.ndarray:
    qi = pd.factorize(d["period"])[0]
    bi = pd.factorize(d["borrower_key"])[0]
    eta = (slope_x * (d["mean_x"] - d["mean_x"].mean()).to_numpy()
           + rng.normal(0, 0.3, qi.max() + 1)[qi] + b * d["D"].to_numpy())
    if re_sd > 0:
        eta = eta + rng.normal(0, re_sd, bi.max() + 1)[bi]
    lo, hi = -20.0, 5.0
    for _ in range(60):                     # intercept so the mean hazard is the Phase 3 rate
        a = (lo + hi) / 2
        m = (1 / (1 + np.exp(-(a + eta)))).mean()
        lo, hi = (a, hi) if m < rate else (lo, a)
    return (rng.random(len(d)) < 1 / (1 + np.exp(-(a + eta)))).astype(float)


_SIM: dict = {}


def _init(d: pd.DataFrame, rate: float, slope_x: float, planted: float,
          cover_re: float = 0.0) -> None:
    _SIM.update(d=d, rate=rate, slope_x=slope_x, planted=planted, cover_re=cover_re)


def _firth_draw(s: pd.DataFrame, reps: int, rng: np.random.Generator
                ) -> tuple[float, np.ndarray, int]:
    X, yy, g, j, _ = firth.prepare(s, "y", "D", CATS, NUM, "borrower_key", BASES)
    b = firth.fit_firth(X, yy)[0][j]
    return float(b), firth.boot_slopes(X, yy, g, j, reps, rng), int(yy.sum())


def _one(task: tuple[int, np.random.SeedSequence, int]) -> dict:
    """One simulated dataset: Firth estimate and `reps` borrower resamples, under slope 0 with a
    borrower effect (size) and under the planted slope (coverage)."""
    i, seed, reps = task
    d = _SIM["d"]
    rng = np.random.Generator(np.random.PCG64(seed))
    s = d.copy()
    try:
        s["y"] = _draw(d, 0.0, 0.5, _SIM["rate"], _SIM["slope_x"], rng)
        b0, s0, ev = _firth_draw(s, reps, rng)
        s["y"] = _draw(d, _SIM["planted"], _SIM["cover_re"], _SIM["rate"], _SIM["slope_x"],
                       rng)
        b1, s1, _ = _firth_draw(s, reps, rng)
    except Exception:                       # a degenerate draw counts against the gate
        return {"i": i, "failed": True}
    return {"i": i, "failed": False, "b0": b0, "s0": s0, "b1": b1, "s1": s1, "events": ev}


def simulate(d: pd.DataFrame, workers: int, cover_re: float = 0.0) -> pd.DataFrame:
    """Real holdings and controls; outcomes drawn from a logit with known slope on D. The gate
    uses the warp-speed method: one borrower resample per dataset, the resample-minus-estimate
    quantiles pooled over datasets. A full bootstrap on fewer datasets is a cross-check."""
    rate, slope_x = phase3_rate()
    planted = float(np.log(1.5) / d["D"].std())        # odds ratio 1.5 per SD of D
    n = prereg.H8_SIM_REPS
    n_chk, b_chk = prereg.H8_BOOT_CHECK
    kids = np.random.SeedSequence(prereg.SEED_H8).spawn(n + n_chk)
    tasks = [(i, kids[i], 1) for i in range(n)] + [(n + i, kids[n + i], b_chk)
                                                   for i in range(n_chk)]
    init = (d, rate, slope_x, planted, cover_re)
    with mp.get_context("spawn").Pool(workers, _init, init) as pool:
        out = pool.map(_one, tasks, chunksize=4)
    main = [r for r in out[:n] if not r["failed"]]
    chk = [r for r in out[n:] if not r["failed"]]
    failed = n - len(main)
    b0 = np.array([r["b0"] for r in main])
    b1 = np.array([r["b1"] for r in main])
    d0 = np.array([r["s0"][0] for r in main]) - b0
    d1 = np.array([r["s1"][0] for r in main]) - b1
    q0 = np.nanquantile(d0, [0.025, 0.975])
    q1 = np.nanquantile(d1, [0.025, 0.975])
    rej = int((~((b0 + q0[0] <= 0) & (0 <= b0 + q0[1]))).sum())
    cover = int(((b1 + q1[0] <= planted) & (planted <= b1 + q1[1])).sum())
    rej_c = cov_c = 0
    for r in chk:
        lo0, hi0 = np.nanquantile(r["s0"], [0.025, 0.975])
        lo1, hi1 = np.nanquantile(r["s1"], [0.025, 0.975])
        rej_c += not (lo0 <= 0 <= hi0)
        cov_c += lo1 <= planted <= hi1
    lo, hi = prereg.H8_SIM_SIZE
    mde = prereg.MDE_MULT * float(np.nanstd(d0, ddof=1))
    w, fc = "firth, warp-speed borrower resample", "firth, full bootstrap (cross-check)"
    rows = [
        (w, "size (slope 0, borrower effect)", 0.0, n, rej / n, lo <= rej / n <= hi, failed),
        (w, "coverage (planted slope)", planted, n, cover / n,
         cover / n >= prereg.H8_SIM_COVER, failed),
        (w, "smallest detectable slope, per point of D", np.nan, n, mde, True, failed),
        (w, "smallest detectable odds ratio per SD of D", np.nan, n,
         float(np.exp(mde * d["D"].std())), True, failed),
        (w, "mean simulated events", np.nan, n, float(np.mean([r["events"] for r in main])),
         True, failed),
        (w, "mean slope under the planted slope", planted, n, float(b1.mean()), True, failed),
        (w, "resamples with no event", np.nan, n,
         float(np.isnan(d0).sum() + np.isnan(d1).sum()), True, failed),
        (fc, "size (slope 0, borrower effect)", 0.0, len(chk), rej_c / len(chk), True,
         n_chk - len(chk)),
        (fc, "coverage (planted slope)", planted, len(chk), cov_c / len(chk), True,
         n_chk - len(chk)),
    ]
    cols = ["method", "check", "planted", "datasets", "rate", "passes", "failed_fits"]
    return pd.DataFrame(rows, columns=cols)


def _firth_spec(task: tuple[str, int, pd.DataFrame, str, str, np.random.SeedSequence]) -> dict:
    spec, k, d, y, x, seed = task
    rng = np.random.Generator(np.random.PCG64(seed))
    r = firth.fit(d, y, x, CATS, NUM, "borrower_key", BASES, prereg.H8_BOOT_REPS, rng)
    return {"spec": spec, "k": k, **r}


def run(d: pd.DataFrame, mm: pd.DataFrame, workers: int) -> pd.DataFrame:
    """Firth slope with a borrower-resample interval for the test and its robustness rows; the
    ordinary logit (original rule) and two-way clusters as extra rows."""
    big = d["largest_holder"].value_counts().index[0]
    dl = disagree.panel(mm, drop_manager=big)
    dl = dl.merge(d[[*KEY, "y_1"]], on=KEY, how="inner", validate="one_to_one")
    specs = [("base", k, d, f"y_{k}", "D") for k in prereg.H8_HORIZONS_Q]
    specs += [("range in place of SD", 1, d, "y_1", "range"),
              ("indicator for D above 0", 1, d, "y_1", "D_pos"),
              (f"largest manager left out ({big})", 1, dl, "y_1", "D"),
              ("every manager's mark at least 0.90", 1, d[d["all_high"]], "y_1", "D")]
    kids = np.random.SeedSequence(prereg.SEED_H8_BOOT).spawn(len(specs))
    tasks = [(*sp, kids[i]) for i, sp in enumerate(specs)]
    with mp.get_context("spawn").Pool(min(workers, len(tasks))) as pool:
        rows = pool.map(_firth_spec, tasks, chunksize=1)
    rows.append({"spec": "ordinary logit, clustered by borrower (original rule)", "k": 1,
                 **fit(d, "y_1"), "method": "logit, clustered SE"})
    rows.append({"spec": "ordinary logit, two-way clusters, borrower and quarter", "k": 1,
                 **fit(d, "y_1", cluster=["borrower_key", "period"]),
                 "method": "logit, two-way clustered SE"})
    out = pd.DataFrame(rows)
    out["supported_rule"] = (out["spec"] == "base") & (out["k"] == 1)
    return out


def sample(d: pd.DataFrame, funnel: pd.DataFrame) -> pd.DataFrame:
    extra = [("borrowers", d["borrower_key"].nunique()),
             ("share of rows with D = 0", float(1 - d["D_pos"].mean())),
             ("D mean, points", float(d["D"].mean())),
             ("D median, points", float(d["D"].median())),
             ("D 90th percentile, points", float(d["D"].quantile(0.9))),
             ("D SD, points", float(d["D"].std())),
             ("rows with 2 managers", int((d["n_managers"] == 2).sum())),
             ("rows with 3 or more managers", int((d["n_managers"] >= 3).sum())),
             ("rows where every mark >= 0.90", int(d["all_high"].sum()))]
    return pd.concat([funnel, pd.DataFrame(extra, columns=["step", "rows"])], ignore_index=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sim", action="store_true", help="run only the simulation gate")
    ap.add_argument("--sim-re", action="store_true",
                    help="rerun the gate with the borrower effect in the coverage draw too")
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 2))
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    if args.sim_re:
        d, _, _ = load(with_outcome=False)
        sim = simulate(d, args.workers, cover_re=0.5)
        sim.to_csv(OUT / "disagree_sim_checks_borrower_effect.csv", **FMT)
        print(sim.to_string(index=False))
        sys.exit(0 if sim["passes"].all() else 1)
    if args.sim:
        d, _, _ = load(with_outcome=False)
        sim = simulate(d, args.workers)
        sim.to_csv(OUT / "disagree_sim_checks.csv", **FMT)
        print(sim.to_string(index=False))
        sys.exit(0 if sim["passes"].all() else 1)
    sim = pd.read_csv(OUT / "disagree_sim_checks.csv")
    gate = bool(sim["passes"].all())
    d, mm, funnel = load(with_outcome=True)
    res = run(d, mm, args.workers)
    res.to_csv(OUT / "disagree.csv", **FMT)
    sample(d, funnel).to_csv(OUT / "disagree_sample.csv", **FMT)
    b = res[res["supported_rule"]].iloc[0]
    summary = {"rule": "supported if the k = 1 Firth slope on D has its 95% borrower-resample "
                       "interval above 0; a description only if the simulation gate failed",
               "gate_passed": gate, "method": prereg.H8_INFERENCE,
               "beta": b["beta"], "ci_lo": b["ci_lo"], "ci_hi": b["ci_hi"], "p": b["p"],
               "odds_ratio_per_sd": b["odds_ratio_per_sd"],
               "rows": int(b["rows"]), "events": int(b["events"]),
               "supported": bool(gate and b["ci_lo"] > 0)}
    (OUT / "disagree_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(res[["spec", "k", "beta", "se", "ci_lo", "ci_hi", "p", "rows", "events"]]
          .to_string(index=False))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
