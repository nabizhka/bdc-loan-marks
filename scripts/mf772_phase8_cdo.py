"""Phase 8 section 12, second item: each fund read as a two-tranche structure.

    python scripts/mf772_phase8_cdo.py

Equity takes the first loss and all liabilities sit above it, so the debt is the tranche
[net assets / assets, 1] of a pool of loans. With the large-pool Gaussian copula (src/mf772/lhp.py)
and the fund's mark-implied intensity, the debt tranche's five-year expected loss becomes a loss
rate per year, set against the fund's own notes (Phase 6 five-year intensity times 1 - 0.40).
Correlation is assumed on a grid; the correlation matching the notes is solved where one exists.
Rules: preregistration.md, Phase 8 section 12, and its change-log entry of 2026-11-26. A
calibration with an assumed input, not a test. Inputs: phase8/recovery_summary.json (run
mf772_phase8_recovery.py first), the panels and the gitignored derived
data/csv/mf772/derived/{loan_quarter_lq,fund_quarter_h5}.csv. Writes aggregates only, to
outputs/survival-corps/phase8/ (no fund is named next to its balance sheet):
  cdo_sim_check.csv     large-pool formulas against a simulated finite pool (known answer)
  cdo_inputs.csv        distribution of attachment, pool default, loss given default, notes
  cdo_by_corr.csv       debt-tranche loss rate by correlation, intensity version and structure
  cdo_implied_corr.csv  the correlation that matches the notes: distribution, no-root share
  cdo_implied_lgd.csv   loss given default the notes' price needs, by correlation (added after
                        the first run, change log 2026-11-26)
  cdo_surface.csv       loss rate over loss given default x correlation at the median fund
  cdo_summary.json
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
from src.mf772 import lhp, prereg  # noqa: E402
from src.mf772db.io import PANELS  # noqa: E402

DERIVED = ANALYSIS / "data" / "csv" / "mf772" / "derived"
OUT = ANALYSIS / "outputs" / "survival-corps" / "phase8"
T = float(prereg.LHP_HORIZON_Y)
KEY = ["ticker", "period"]
STATS = {"median": 0.5, "q25": 0.25, "q75": 0.75}


def sim_check() -> pd.DataFrame:
    """Known answer first: finite pools of LHP_SIM_NAMES loans against the large-pool formula."""
    rows = []
    for i, (p, rho, a) in enumerate([(0.45, 0.10, 0.45), (0.45, 0.30, 0.45), (0.15, 0.20, 0.50),
                                     (0.60, 0.50, 0.40)]):
        lgd = 0.40
        loss = lhp.simulate_pool(prereg.LHP_SIM_NAMES, p, rho, lgd, prereg.LHP_SIM_REPS,
                                 prereg.SEED_LHP + i)
        tr = np.clip(loss - a, 0, 1 - a) / (1 - a)
        se = float(tr.std(ddof=1) / np.sqrt(len(tr)))
        model = lhp.tranche_el(a, 1.0, p, rho, lgd)
        rows.append({"p": p, "rho": rho, "attach": a, "lgd": lgd, "sim_el": float(tr.mean()),
                     "sim_se": se, "model_el": model,
                     "passes": abs(tr.mean() - model) < 4 * se + 1e-3})
    return pd.DataFrame(rows)


def inputs() -> pd.DataFrame:
    """One row per fund-quarter with notes, marks and a balance sheet."""
    g = pd.read_csv(DERIVED / "fund_quarter_h5.csv", dtype={"period": str})
    g = g[g["note_lq_5y"].notna() & g["mark_lq"].notna()][[*KEY, "listed", "note_lq_5y",
                                                           "mark_lq"]]
    fq = pd.read_parquet(PANELS / "fund_quarter.parquet",
                         columns=["ticker", "date", "assets", "net_assets", "debt"])
    fq["period"] = pd.to_datetime(fq["date"]).dt.strftime("%Y-%m-%d")
    g = g.merge(fq.drop(columns="date").drop_duplicates(KEY), on=KEY, how="left",
                validate="one_to_one")
    lq = pd.read_csv(ph3.LQ, dtype={"borrower_key": str, "period": str},
                     usecols=["ticker", "borrower_key", "period", "lien_main", "recovery_base",
                              "lq_base"])
    q = pd.read_parquet(PANELS / "loan_quarter.parquet",
                        columns=["ticker", "borrower_key", "period", "principal", "non_accrual"])
    q["period"] = q["period"].astype(str)
    m = lq[lq["lien_main"].isin(prereg.LIENS_IN) & lq["lq_base"].notna()].merge(
        q, on=["ticker", "borrower_key", "period"], how="left", validate="one_to_one")
    m = m[~m["non_accrual"].fillna(False).astype(bool) & m["principal"].gt(0)]
    m["w_lgd"] = (1 - m["recovery_base"]) * m["principal"]
    lgd = m.groupby(KEY)[["w_lgd", "principal"]].sum()
    g = g.merge((lgd["w_lgd"] / lgd["principal"]).rename("lgd").reset_index(), on=KEY,
                how="left", validate="one_to_one")
    rec = json.loads((OUT / "recovery_summary.json").read_text())["recovery_used"]
    m["w_mrec"] = m["lien_main"].map({k: v["mean"] for k, v in rec.items()}) * m["principal"]
    mr = m.groupby(KEY)["w_mrec"].sum() / m.groupby(KEY)["principal"].sum()
    g = g.merge(mr.rename("mark_rec").reset_index(), on=KEY, how="left", validate="one_to_one")
    g = g[g["assets"].gt(0) & g["net_assets"].gt(0) & g["lgd"].notna()].copy()
    g["attach"] = g["net_assets"] / g["assets"]
    g["debt_share"] = (g["debt"] / g["assets"]).clip(0, 1 - g["attach"])
    g["target"] = g["note_lq_5y"] * (1 - prereg.H5_NOTE_RECOVERY)
    return g[g["attach"].between(0.05, 0.95)].reset_index(drop=True)


def detach(g: pd.DataFrame, structure: str) -> np.ndarray:
    if structure == "all liabilities as one tranche":
        return np.ones(len(g))
    return (1 - prereg.LHP_SECURED_SHARE * g["debt_share"]).to_numpy(float)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    sim = sim_check()
    sim.to_csv(OUT / "cdo_sim_check.csv", **ph3.FMT)
    print(sim.to_string(index=False), flush=True)
    if not sim["passes"].all():
        sys.exit("large-pool check against the simulated pool failed")
    g = inputs()
    ref = pd.read_csv(ANALYSIS / "outputs" / "survival-corps" / "phase3" /
                      "h2_pooled_by_recovery.csv")
    lam_p = float(ref[(ref["recovery"] == "base") & (ref["k"] == 4)]["lambda_p"].iloc[0])
    versions = {"mark-implied intensity": g["mark_lq"].to_numpy(float),
                "realized intensity (pooled)": np.full(len(g), lam_p)}
    structures = ("all liabilities as one tranche",
                  f"notes below an assumed {prereg.LHP_SECURED_SHARE:.0%} secured share of debt")
    a = g["attach"].to_numpy(float)
    lgd = g["lgd"].to_numpy(float)
    target = g["target"].to_numpy(float)
    by_corr, implied, need = [], [], []
    for vname, lam in versions.items():
        p = 1 - np.exp(-lam * T)
        for sname in structures:
            d = detach(g, sname)
            for rho in prereg.LHP_CORR_GRID:
                rate = np.array([lhp.loss_rate(lhp.tranche_el(a[i], d[i], p[i], rho, lgd[i]), T)
                                 for i in range(len(g))])
                by_corr.append({"intensity": vname, "structure": sname, "rho": rho,
                                "fund_quarters": len(g),
                                **{f"loss_rate_{k}": float(np.quantile(rate, v))
                                   for k, v in STATS.items()},
                                "share_at_or_above_notes": float((rate >= target).mean())})
                lg = np.array([lhp.implied_lgd(target[i], a[i], p[i], rho, T, d=d[i])
                               for i in range(len(g))])
                ok_lg = lg[~np.isnan(lg)]
                need.append({"intensity": vname, "structure": sname, "rho": rho,
                             "fund_quarters": len(g), "share_none": float(np.isnan(lg).mean()),
                             **{f"lgd_{k}": float(np.quantile(ok_lg, v)) if len(ok_lg) else np.nan
                                for k, v in STATS.items()},
                             "recovery_median": float(1 - np.median(ok_lg)) if len(ok_lg)
                             else np.nan})
            roots = [lhp.implied_corr(target[i], a[i], p[i], lgd[i], T, d=d[i])
                     for i in range(len(g))]
            first = np.array([r[0] if r else np.nan for r in roots])
            ok = first[~np.isnan(first)]
            implied.append({"intensity": vname, "structure": sname, "fund_quarters": len(g),
                            "share_no_root": float(np.mean([not r for r in roots])),
                            "share_two_roots": float(np.mean([len(r) > 1 for r in roots])),
                            **{f"rho_{k}": float(np.quantile(ok, v)) if len(ok) else np.nan
                               for k, v in STATS.items()}})
            print(f"{vname} | {sname}: no root {implied[-1]['share_no_root']:.3f}, "
                  f"median rho {implied[-1]['rho_median']:.3f}", flush=True)
    desc = []
    for col in ("attach", "debt_share", "mark_lq", "lgd", "mark_rec", "note_lq_5y", "target"):
        for grp, s in (("all", g), ("listed", g[g["listed"]]), ("non-traded", g[~g["listed"]])):
            desc.append({"input": col, "funds": grp, "fund_quarters": len(s),
                         "n_funds": s["ticker"].nunique(),
                         **{k: float(s[col].quantile(v)) for k, v in STATS.items()}})
    med = {c: float(g[c].median()) for c in ("attach", "mark_lq", "lgd")}
    p_med = 1 - np.exp(-med["mark_lq"] * T)
    # the cliff: no loss until loss given default passes the attachment
    surface = [{"lgd": lg, "rho": r, "p": p_med, "attach": med["attach"],
                "loss_rate": lhp.loss_rate(lhp.tranche_el(med["attach"], 1.0, p_med, r, lg), T)}
               for lg in np.round(np.arange(0.30, 1.001, 0.025), 3)
               for r in np.round(np.arange(0.0, 0.601, 0.025), 3)]
    tables = {"cdo_inputs": pd.DataFrame(desc), "cdo_by_corr": pd.DataFrame(by_corr),
              "cdo_implied_corr": pd.DataFrame(implied), "cdo_implied_lgd": pd.DataFrame(need),
              "cdo_surface": pd.DataFrame(surface)}
    for name, t in tables.items():
        t.to_csv(OUT / f"{name}.csv", **ph3.FMT)
    summary = {"fund_quarters": len(g), "funds": int(g["ticker"].nunique()),
               "lambda_p_pooled_k4": lam_p, "median_inputs": med | {
                   "target": float(g["target"].median())},
               "sim_check_passes": bool(sim["passes"].all()),
               # loss given default below the attachment: the debt cannot lose at all
               "share_assumed_lgd_below_attach": float((g["lgd"] < g["attach"]).mean()),
               "share_marks_lgd_below_attach": float((1 - g["mark_rec"] < g["attach"]).mean()),
               "implied_corr": tables["cdo_implied_corr"].to_dict(orient="records")}
    (OUT / "cdo_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
