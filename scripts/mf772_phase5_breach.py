"""Phase 5: does the one-year breach probability predict next-filing losses beyond P/NAV (H4)?

    python scripts/mf772_phase5_breach.py --tag 2026-11-21 --sim   # gate, no outcomes
    python scripts/mf772_phase5_breach.py --tag 2026-11-21         # the test

Inputs: data/csv/mf772/derived/fund_quarter_breach.csv (mf772_derive.py) and the panels.
Settings: src/mf772/prereg.py, H4 block (fixed 2026-11-24, before any outcome was joined).
Writes aggregates only, to outputs/survival-corps/phase5/:
  sim_checks.csv   bootstrap size under a planted zero and coverage of a planted effect
  sample.csv       funnel from breach rows to estimation rows
  h4.csv           breach coefficient by outcome and spec, wild cluster bootstrap-t interval
  h4_controls.csv  every coefficient of the base specs
  summary.json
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
from src.mf772 import fundoutcomes as fo  # noqa: E402
from src.mf772 import prereg, wildboot  # noqa: E402
from src.mf772db.io import PANELS  # noqa: E402

BREACH = ANALYSIS / "data" / "csv" / "mf772" / "derived" / "fund_quarter_breach.csv"
BREACH_QE = BREACH.with_name("fund_quarter_breach_qe.csv")    # quarter-end dating, first run
OUT = ANALYSIS / "outputs" / "survival-corps" / "phase5"
FMT = {"index": False, "float_format": "%.10g", "lineterminator": "\n"}
OUTCOMES = ("writedown_pts", "new_na_rate")


def load() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    q = pd.read_parquet(PANELS / "loan_quarter.parquet")
    pos = pd.read_parquet(PANELS / "loan_position.parquet", columns=["ticker", "period"])
    m = fo.matched_loans(q, pos)
    breach = pd.read_csv(BREACH)
    fq = pd.read_parquet(PANELS / "fund_quarter.parquet")
    d = fo.design(breach, fq, fo.counts(m))
    d_qe = fo.design(pd.read_csv(BREACH_QE), fq, fo.counts(m))
    funnel = pd.DataFrame([
        {"step": "breach rows", "rows": len(breach), "funds": breach["ticker"].nunique()},
        {"step": "solved or at barrier",
         "rows": int(breach["status"].isin(["ok", "at or below barrier"]).sum()),
         "funds": breach.loc[breach["status"].isin(["ok", "at or below barrier"]),
                             "ticker"].nunique()},
        {"step": f">= {prereg.H4_MIN_LOANS} matched loans, controls present", "rows": len(d),
         "funds": d["ticker"].nunique()}])
    return d, m, funnel, d_qe


def simulate(d: pd.DataFrame) -> pd.DataFrame:
    """Planted-zero size and planted-effect coverage on the real right-hand side."""
    x, _ = fo.matrix(d, "breach_1y")
    g = pd.factorize(d["ticker"])[0]
    rng = np.random.Generator(np.random.PCG64(prereg.SEED_H4))
    rows = []
    for planted in (0.0, 1.0):
        hits = []
        for i in range(prereg.H4_SIM_REPS):
            y = planted * x[:, 0] + rng.normal(size=g.max() + 1)[g] + rng.normal(size=len(g))
            r = wildboot.wild_cluster_t(y, x, g, 0, reps=999, seed=prereg.SEED_H4 + i + 1)
            hits.append(r["lo"] <= planted <= r["hi"])
        rate = 1.0 - float(np.mean(hits))
        rows.append({"planted": planted, "datasets": prereg.H4_SIM_REPS, "boot_reps": 999,
                     "miss_rate": rate,
                     "passes": (prereg.H4_SIM_SIZE[0] <= rate <= prereg.H4_SIM_SIZE[1])
                     if planted == 0.0 else (1.0 - rate) >= prereg.H4_SIM_COVER})
    return pd.DataFrame(rows)


def fit(d: pd.DataFrame, y: str, regressor: str, label: str, extra: tuple[str, ...] = (),
        fund_effects: bool = False) -> tuple[dict, pd.DataFrame]:
    s = d.dropna(subset=[y, *extra])
    x, names = fo.matrix(s, regressor, extra, fund_effects)
    g = pd.factorize(s["ticker"])[0]
    yy = s[y].to_numpy(float)
    r = wildboot.wild_cluster_t(yy, x, g, 0, reps=prereg.H4_BOOT_REPS, seed=prereg.SEED_H4)
    b, se = wildboot.ols_cluster(yy, x, g)
    x0 = np.delete(x, 0, axis=1)
    b0 = np.linalg.lstsq(x0, yy, rcond=None)[0]
    tss = float(((yy - yy.mean()) ** 2).sum())
    r2 = 1 - float(((yy - x @ b) ** 2).sum()) / tss
    r2_0 = 1 - float(((yy - x0 @ b0) ** 2).sum()) / tss
    iqr = float(s[regressor].quantile(0.75) - s[regressor].quantile(0.25))
    row = {"outcome": y, "spec": label, "regressor": regressor, "rows": len(s),
           "funds": s["ticker"].nunique(), "outcome_mean": float(yy.mean()),
           "coef": r["coef"], "se": r["se"], "lo95": r["lo"],
           "hi95": r["hi"], "p_boot": r["p_boot"], "crit": r["crit"],
           "effect_p25_p75": r["coef"] * iqr, "r2": r2, "r2_gain": r2 - r2_0,
           "mde_80": 2.8 * r["se"], "supported": bool(r["lo"] > 0)}
    coefs = pd.DataFrame({"outcome": y, "spec": label, "term": names, "coef": b, "se": se})
    return row, coefs[~coefs["term"].str.match(r"^(q|f)_")]


def run(d: pd.DataFrame, m: pd.DataFrame, d_qe: pd.DataFrame
        ) -> tuple[pd.DataFrame, pd.DataFrame]:
    o = fo.outcomes_by_filing(m)
    d = d.merge(o, on=["ticker", "period"], how="left", validate="one_to_one")
    d_qe = d_qe.merge(o, on=["ticker", "period"], how="left", validate="one_to_one")
    rows, coefs = [], []
    for y in OUTCOMES:
        d[f"{y}_raw"] = d[y]
        d[y] = fo.winsor(d[y])
        specs = [("base", "breach_1y", (), False), ("rank", "breach_rank", (), False),
                 ("fund effects", "breach_1y", (), True),
                 ("put skew", "breach_1y", ("put_skew",), False)]
        for label, reg, extra, fe in specs:
            r, c = fit(d, y, reg, label, extra, fe)
            rows.append(r)
            if label in ("base", "put skew"):
                coefs.append(c)
        r, _ = fit(d[d["at_barrier"] == 0], y, "breach_1y", "drop at barrier")
        rows.append(r)
        r, _ = fit(d.assign(**{y: d[f"{y}_raw"]}), y, "breach_1y", "raw outcome")
        rows.append(r)
        r, _ = fit(d_qe.assign(**{y: fo.winsor(d_qe[y])}), y, "breach_1y",
                   "dated at quarter end (first rule)")
        rows.append(r)
    return pd.DataFrame(rows), pd.concat(coefs, ignore_index=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tag", required=True, help="database build tag the inputs come from")
    parser.add_argument("--sim", action="store_true", help="run only the simulation gate")
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    d, m, funnel, d_qe = load()
    funnel.to_csv(OUT / "sample.csv", **FMT)
    if args.sim:
        sim = simulate(d)
        sim.to_csv(OUT / "sim_checks.csv", **FMT)
        print(sim.to_string(index=False))
        sys.exit(0 if sim["passes"].all() else 1)
    sim = pd.read_csv(OUT / "sim_checks.csv")
    if not sim["passes"].all():
        sys.exit("simulation gate has not passed; run with --sim first")
    h4, coefs = run(d, m, d_qe)
    h4.to_csv(OUT / "h4.csv", **FMT)
    coefs.to_csv(OUT / "h4_controls.csv", **FMT)
    base = h4[h4["spec"] == "base"].set_index("outcome")
    summary = {"tag": args.tag, "rows": int(len(d)), "funds": int(d["ticker"].nunique()),
               "base": {k: {c: (bool(v) if c == "supported" else float(v))
                            for c, v in base.loc[k, ["coef", "lo95", "hi95", "p_boot",
                                                     "supported"]].items()}
                        for k in base.index}}
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(h4[["outcome", "spec", "rows", "coef", "lo95", "hi95", "p_boot", "supported"]]
          .to_string(index=False))


if __name__ == "__main__":
    main()
