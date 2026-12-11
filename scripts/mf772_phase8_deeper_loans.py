"""Phase 8 section 10, loan side: smoothed marks, another fund's mark, the ratio by year.

    python scripts/mf772_phase8_deeper_loans.py

Rules: preregistration.md, Phase 8 section 10 and its change-log entry of 2026-11-26 ("deeper
checks"). Description and robustness only. Writes aggregates to outputs/survival-corps/phase8/:
  deeper_smooth_ac.csv     autocorrelation of loan mark changes (OLS slope, borrower clusters)
  deeper_smooth_ma2.csv    MA(2) weights of each fund's mark return
  deeper_smooth_lead.csv   Phase 6 base lead regressions on unsmoothed mark changes (written
                           only if the autocorrelation is above 0 at 95%)
  deeper_other_mark.csv    own and other managers' log intensity in the Phase 3 logit
  deeper_by_year.csv       pooled ratio by year, plain and borrower-weighted, with CDX HY and VIX
  deeper_loans_summary.json
"""
from __future__ import annotations

import json
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm

ANALYSIS = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ANALYSIS))
from scripts import mf772_phase3_loans as ph3  # noqa: E402
from scripts import mf772_phase6_rank as ph6  # noqa: E402
from src.mf772 import calibration, disagree, hazard, outcomes, prereg  # noqa: E402
from src.mf772 import fundoutcomes as fo  # noqa: E402
from src.mf772db.io import PANELS  # noqa: E402

OUT = ANALYSIS / "outputs" / "survival-corps" / "phase8"
K = prereg.HORIZONS_Q
KEY = ["ticker", "borrower_key", "period"]
CATS = ["ticker", "lien_main", "sector", "vintage", "period"]
DUMMIES = ["pik", "censored_base", "capped_base"]
MIN_RUN = 12


def mark_autocorr(lq: pd.DataFrame, fidx: pd.DataFrame) -> dict:
    d = lq.merge(fidx, on=["ticker", "period"], how="left", validate="many_to_one")
    d = d.sort_values(["ticker", "borrower_key", "fidx"]).reset_index(drop=True)
    g = d.groupby(["ticker", "borrower_key"])
    step = g["fidx"].diff()
    d["dm"] = (d["mark"] - g["mark"].shift(1)).where(step == 1)
    d["dm_prev"] = d.groupby(["ticker", "borrower_key"])["dm"].shift(1).where(step == 1)
    s = d.dropna(subset=["dm", "dm_prev"])
    res = sm.OLS(s["dm"].to_numpy(), sm.add_constant(s["dm_prev"].to_numpy())).fit(
        cov_type="cluster", cov_kwds={"groups": pd.factorize(s["borrower_key"])[0]})
    lo, hi = res.conf_int()[1]
    return {"rows": len(s), "loans": int(s.groupby(["ticker", "borrower_key"]).ngroups),
            "borrowers": int(s["borrower_key"].nunique()), "slope": float(res.params[1]),
            "se": float(res.bse[1]), "lo95": float(lo), "hi95": float(hi),
            "pearson": float(np.corrcoef(s["dm"], s["dm_prev"])[0, 1]),
            "share_zero_change": float((s["dm"].abs() < 1e-12).mean())}


def fund_ma2(m: pd.DataFrame) -> pd.DataFrame:
    o = fo.outcomes_by_filing(m)[["ticker", "period", "writedown_pts"]].dropna()
    o["r"] = -o["writedown_pts"] / 100
    o["qi"] = pd.PeriodIndex(o["period"], freq="Q").asi8
    rows = []
    for t, g in o.sort_values(["ticker", "qi"]).groupby("ticker"):
        run = (g["qi"].diff() != 1).cumsum()
        longest = g.groupby(run).size().idxmax()
        s = g[run == longest]
        if len(s) < MIN_RUN:
            continue
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            f = sm.tsa.ARIMA(s["r"].to_numpy(), order=(0, 0, 2), trend="c").fit()
        ma = np.r_[1.0, f.maparams]
        th = ma / ma.sum()
        rows.append({"ticker": t, "quarters": len(s), "theta0": th[0], "theta1": th[1],
                     "theta2": th[2], "xi": float((th ** 2).sum()), "ma1": f.maparams[0],
                     "ma2": f.maparams[1], "ma_sum": float(ma.sum())})   # near 0: unstable
    return pd.DataFrame(rows)


def unsmoothed_leads(rho: float) -> pd.DataFrame:
    x = ph6.load()
    market = pd.read_parquet(PANELS / "market_daily.parquet")
    g, _ = ph6.build(x, market)
    g = g.sort_values(["ticker", "qi"]).reset_index(drop=True)
    prev = g.groupby("ticker")["d_mark_lq"].shift(1)
    ok = (g["qi"] - g.groupby("ticker")["qi"].shift(1)) == 1
    g["d_mark_lq"] = ((g["d_mark_lq"] - rho * prev) / (1 - rho)).where(ok)
    return pd.DataFrame(ph6.lead_rows(g, "unsmoothed marks"))


def other_mark(d: pd.DataFrame, q: pd.DataFrame) -> pd.DataFrame:
    """Managers' marks from every derived loan row (as in section 1), not only at-risk rows."""
    lqf = pd.read_csv(ph3.LQ, dtype={"borrower_key": str, "period": str},
                      usecols=[*KEY, "manager", "mark", "lq_base", "lien_main", "sector"])
    lqf = lqf.merge(q[[*KEY, "principal"]].assign(period=q["period"].astype(str)), on=KEY,
                    how="left", validate="one_to_one")
    mm = disagree.manager_marks(lqf)
    s = mm.groupby(disagree.BQ).agg(sx=("x", "sum"), nm=("manager", "size")).reset_index()
    own = mm[[*disagree.BQ, "manager", "x"]].rename(columns={"x": "x_own_mgr"})
    r = d.merge(s, on=disagree.BQ, how="left").merge(own, on=[*disagree.BQ, "manager"],
                                                        how="left")
    r = r[(r["nm"] >= 2) & r["x_own_mgr"].notna()].copy()
    r["x_other"] = (r["sx"] - r["x_own_mgr"]) / (r["nm"] - 1)
    be = disagree.events_borrower(q, K)
    be = be.rename(columns={f"y_{k}": f"yb_{k}" for k in K})[
        [*disagree.BQ, "at_risk", *[f"yb_{k}" for k in K]]].rename(columns={"at_risk": "b_risk"})
    r = r.merge(be, on=disagree.BQ, how="left")
    rows = []
    for event, ycol, sub in (("this fund's first flag", "y", r),
                             ("first flag by any holder", "yb", r[r["b_risk"].astype(bool)])):
        for k in K:
            s_ = sub[sub[f"{ycol}_{k}"].notna()]
            for term, other in (("x_base", "x_other"), ("x_other", "x_base")):
                f = hazard.fit(s_, f"{ycol}_{k}", term, CATS, DUMMIES, ["log_principal", other],
                               prereg.CLUSTER, {"lien_main": prereg.H1_BASE_LIEN})
                rows.append({"event": event, "k": k, "term": term,
                             **{c: f[c] for c in ("beta", "se", "ci_lo", "ci_hi", "p", "rows",
                                                  "events")}})
    return pd.DataFrame(rows)


def by_year(d: pd.DataFrame) -> pd.DataFrame:
    d = d.copy()
    d["year"] = d["period"].str[:4]
    d["w_all"] = 1 / d.groupby("borrower_key")["borrower_key"].transform("size")
    d["w_year"] = 1 / d.groupby(["year", "borrower_key"])["borrower_key"].transform("size")
    out = []
    for by, w in (([], None), ([], "w_all"), (["year"], None), (["year"], "w_year")):
        t = calibration.table(d, by, "lq_base", K, prereg.BOOT_REPS, prereg.SEED_BOOT, weight=w)
        t = t.drop(columns=[c for c in ("cell",) if c in t]).assign(
            weighting="each borrower once" if w else "each row once")
        if not by:
            t["year"] = "pooled"
        out.append(t)
    t = pd.concat(out, ignore_index=True)
    md = pd.read_parquet(PANELS / "market_daily.parquet", columns=["date", "bbg_cdx_hy_5y_bp",
                                                                   "bbg_vix_px"])
    md["year"] = pd.to_datetime(md["date"]).dt.year.astype(str)
    mk = md.groupby("year")[["bbg_cdx_hy_5y_bp", "bbg_vix_px"]].mean().reset_index().rename(
        columns={"bbg_cdx_hy_5y_bp": "cdx_hy_5y_bp_mean", "bbg_vix_px": "vix_mean"})
    return t.merge(mk, on="year", how="left")


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    d, _ = ph3.build()
    q = pd.read_parquet(PANELS / "loan_quarter.parquet")
    pos = pd.read_parquet(PANELS / "loan_position.parquet", columns=["ticker", "period"])
    fidx = outcomes.filing_index(pos)[["ticker", "period", "fidx"]].drop_duplicates()
    lq = pd.read_csv(ph3.LQ, dtype={"borrower_key": str, "period": str},
                     usecols=[*KEY, "mark"])
    ac = mark_autocorr(lq, fidx)
    print("autocorrelation", ac, flush=True)
    ma = fund_ma2(fo.matched_loans(q, pos))
    smoothed = ac["lo95"] > 0
    lead = unsmoothed_leads(ac["slope"]) if smoothed else pd.DataFrame()
    om = other_mark(d, q)
    print(om.to_string(), flush=True)
    yr = by_year(d)
    tables = {"deeper_smooth_ac": pd.DataFrame([ac]), "deeper_smooth_ma2": ma,
              "deeper_smooth_lead": lead, "deeper_other_mark": om, "deeper_by_year": yr}
    for name, t in tables.items():
        if len(t):
            t.to_csv(OUT / f"{name}.csv", **ph3.FMT)
    y4 = yr[yr["k"] == 4]
    summary = {"autocorr": ac, "unsmoothed_leads_run": bool(smoothed),
               "ma2_median": {c: float(ma[c].median()) for c in ("theta0", "theta1", "theta2",
                                                                "xi")} if len(ma) else {},
               "ma2_funds": len(ma),
               "ma2_funds_sum_below_0_5": int((ma["ma_sum"] < 0.5).sum()) if len(ma) else 0,
               "other_mark_k1": om[om["k"] == 1].to_dict("records"),
               "ratio_k4_by_year": {f"{r['year']} | {r['weighting']}":
                                    [float(r["ratio"]), float(r["ratio_lo95"]),
                                     float(r["ratio_hi95"])] for r in y4.to_dict("records")}}
    if smoothed:
        b = lead[lead["quarter_effects"].astype(bool) & (lead["h"] == 1)]
        summary["unsmoothed_lead_h1"] = b[["direction", "x", "coef", "lo95", "hi95",
                                           "p_boot"]].to_dict("records")
    (OUT / "deeper_loans_summary.json").write_text(json.dumps(summary, indent=2, default=float)
                                                   + "\n")
    print(json.dumps(summary, indent=2, default=float))


if __name__ == "__main__":
    main()
