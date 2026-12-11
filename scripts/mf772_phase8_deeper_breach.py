"""Phase 8 section 10, breach side: the barrier checks and a block-residual simulation.

    python scripts/mf772_phase8_deeper_breach.py

Rules: preregistration.md, Phase 8 section 10 and its change-log entry of 2026-11-26 ("deeper
checks"), items (3) and (5). Robustness and a check only; the Phase 5 verdicts stand. Writes
aggregates to outputs/survival-corps/phase8/:
  deeper_breach.csv        Phase 5 base design with the breach probability replaced, both outcomes
  deeper_breach_funds.csv  funds whose reported asset coverage is never below 2.0
  deeper_breach_sim.csv    size and coverage with fund-block residuals
  deeper_breach_summary.json

The block simulation draws y = planted * x0 + e and leaves out the fitted controls X @ b (auditaudit, 2026-11-26). That changes no result. The fit is OLS and the interval is a wild cluster
bootstrap, so adding X @ c with c[0] = 0 shifts the estimate by c and leaves every residual,
restricted or not, unchanged: the t statistic and the interval move with the estimate, and each
hit is the same. Documented in the change log of 2026-11-26; not rerun.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ANALYSIS = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ANALYSIS))
from scripts import mf772_phase5_breach as ph5  # noqa: E402
from src.mf772 import fundoutcomes as fo  # noqa: E402
from src.mf772 import prereg, structural, wildboot  # noqa: E402
from src.mf772db.io import PANELS  # noqa: E402

OUT = ANALYSIS / "outputs" / "survival-corps" / "phase8"
SIM_BOOT = 999


def naive_breach(d: pd.DataFrame) -> pd.Series:
    """Bharath-Shumway style inputs in the same first-passage formula."""
    e, liab, se = d["mktcap_usd"], d["liabilities"], d["sigma_e"]
    a = e + liab
    sd_debt = prereg.NAIVE_DD_VOL_WEIGHTS[0] + prereg.NAIVE_DD_VOL_WEIGHTS[1] * se
    sa = (e * se + liab * sd_debt) / a
    delta = d["div_yield"] * e / a
    return pd.Series([structural.breach_probability(*v, prereg.BREACH_T) for v in
                      zip(a, d["barrier"], sa, d["r_1y"], delta, strict=True)], index=d.index)


def prepared() -> tuple[pd.DataFrame, list[str]]:
    d, m, _, _ = ph5.load()
    d = d.merge(fo.outcomes_by_filing(m), on=["ticker", "period"], how="left",
                validate="one_to_one")
    for y in ph5.OUTCOMES:
        d[y] = fo.winsor(d[y])
    d["ac_margin"] = d["asset_coverage"] - prereg.COVERAGE_LIMIT
    d["breach_naive"] = naive_breach(d)
    fq = pd.read_parquet(PANELS / "fund_quarter.parquet", columns=["ticker", "asset_coverage"])
    low = fq.dropna().groupby("ticker")["asset_coverage"].min()
    never = sorted(low[low >= prereg.ELECTION_CHECK_AC].index)
    return d, never


def checks(d: pd.DataFrame, never: list[str]) -> pd.DataFrame:
    rows = []
    for y in ph5.OUTCOMES:
        specs = [("base (Phase 5)", d, "breach_1y", 1),
                 ("asset coverage minus 1.5", d, "ac_margin", -1),
                 ("naive breach probability", d, "breach_naive", 1),
                 ("modeled implied vol out", d[d["sigma_e_source"] != "iv3m_100_model"],
                  "breach_1y", 1),
                 ("funds never below 2.0 coverage out", d[~d["ticker"].isin(never)],
                  "breach_1y", 1),
                 # chosen after seeing the data, so a diagnostic: one row at coverage 70.5
                 ("diagnostic: asset coverage minus 1.5, largest-coverage row out",
                  d.drop(index=d["ac_margin"].idxmax()), "ac_margin", -1)]
        for label, v, reg, sign in specs:
            r, _ = ph5.fit(v.reset_index(drop=True), y, reg, label)
            r["expected_sign"] = sign
            r["supported"] = bool(r["lo95"] > 0) if sign > 0 else bool(r["hi95"] < 0)
            r["corr_with_breach_1y"] = float(v[reg].corr(v["breach_1y"]))
            rows.append(r)
            print(f"{y} {label}: {r['coef']:.4g} [{r['lo95']:.4g}, {r['hi95']:.4g}] "
                  f"n={r['rows']}", flush=True)
    return pd.DataFrame(rows)


def block_sim(d: pd.DataFrame, mde: dict[str, float]) -> pd.DataFrame:
    rows = []
    for y in ph5.OUTCOMES:
        s = d.dropna(subset=[y]).sort_values(["ticker", "period"]).reset_index(drop=True)
        x, _ = fo.matrix(s, "breach_1y")
        yy = s[y].to_numpy(float)
        b = np.linalg.lstsq(x, yy, rcond=None)[0]
        res = yy - x @ b
        g = pd.factorize(s["ticker"])[0]
        blocks = [res[g == i] for i in range(g.max() + 1)]
        sizes = [len(bl) for bl in blocks]
        rng = np.random.Generator(np.random.PCG64(prereg.SEED_BLOCK_SIM))
        for planted in (0.0, mde[y]):
            hits = []
            for i in range(prereg.H4_SIM_REPS):
                pick = rng.integers(0, len(blocks), len(blocks))
                e = np.concatenate([np.resize(blocks[j], n) for j, n in
                                    zip(pick, sizes, strict=True)])
                ysim = planted * x[:, 0] + e
                r = wildboot.wild_cluster_t(ysim, x, g, 0, reps=SIM_BOOT,
                                            seed=prereg.SEED_BLOCK_SIM + i + 1)
                hits.append(r["lo"] <= planted <= r["hi"])
            miss = 1.0 - float(np.mean(hits))
            ok = (prereg.H4_SIM_SIZE[0] <= miss <= prereg.H4_SIM_SIZE[1]) if planted == 0 \
                else (1 - miss) >= prereg.H4_SIM_COVER
            rows.append({"outcome": y, "planted": planted, "datasets": prereg.H4_SIM_REPS,
                         "boot_reps": SIM_BOOT, "miss_rate": miss, "passes": bool(ok)})
            print(rows[-1], flush=True)
    return pd.DataFrame(rows)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    d, never = prepared()
    ch = checks(d, never)
    base = ch[ch["spec"] == "base (Phase 5)"].set_index("outcome")
    h4 = pd.read_csv(ANALYSIS / "outputs" / "survival-corps" / "phase5" / "h4.csv")
    h4 = h4[h4["spec"] == "base"].set_index("outcome")
    for y in ph5.OUTCOMES:
        if not np.isclose(base.at[y, "coef"], h4.at[y, "coef"], rtol=1e-9):
            raise ValueError(f"{y}: base row differs from Phase 5")
    sim = block_sim(d, {y: float(h4.at[y, "mde_80"]) for y in ph5.OUTCOMES})
    fl = pd.DataFrame({"ticker": never, "rows_in_phase5": [int((d["ticker"] == t).sum())
                                                           for t in never]})
    for name, t in (("deeper_breach", ch), ("deeper_breach_funds", fl),
                    ("deeper_breach_sim", sim)):
        t.to_csv(OUT / f"{name}.csv", **ph5.FMT)
    summary = {"never_below_2": never, "sim_passes": bool(sim["passes"].all()),
               "rows": ch[["outcome", "spec", "rows", "coef", "lo95", "hi95", "p_boot",
                           "supported"]].to_dict("records"),
               "sim": sim.to_dict("records")}
    (OUT / "deeper_breach_summary.json").write_text(json.dumps(summary, indent=2, default=float)
                                                    + "\n")
    print(json.dumps(summary, indent=2, default=float))


if __name__ == "__main__":
    main()
