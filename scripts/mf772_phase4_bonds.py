"""Phase 4: the corporate-bond benchmark (H3) and loans against bonds (rest of H2).

    python scripts/mf772_phase4_bonds.py --tag 2026-11-21

Inputs: the bond_week, issuer_month and market_daily panels, plus the Phase 3 loan sample.
Settings: src/mf772/prereg.py (Phase 4 block, fixed 2026-11-24 before this script first ran).
Writes aggregates only to outputs/survival-corps/phase4/ (see README there); the issuer-month
panel of implied and realized intensities goes to data/csv/mf772/derived/ (licensed, local).
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ANALYSIS = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ANALYSIS))
from src.mf772 import bondpanel, calibration, firmhazard, hazboot, prereg  # noqa: E402
from src.mf772.hazard import auc  # noqa: E402
from src.mf772db.io import PANELS  # noqa: E402

OUT = ANALYSIS / "outputs" / "survival-corps" / "phase4"
DERIVED = ANALYSIS / "data" / "csv" / "mf772" / "derived" / "bond_issuer_month.csv"
FMT = {"index": False, "float_format": "%.10g", "lineterminator": "\n"}
T = prereg.BOND_HORIZONS_Y
PAIRS = {f"{t}y": (f"lq_{t}y", f"lp_{t}y") for t in T}


def lambda_p(m: pd.DataFrame, event: str) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """Fit the lag logits on all firms; return lambda-P per firm-month, coefficients, params."""
    d = firmhazard.panel(m, event)
    bounds = firmhazard.winsor_bounds(d)
    params, coefs = firmhazard.fit_lags(d, bounds)
    x = firmhazard.design(d, bounds)
    lp = firmhazard.lambda_p(x, params)
    lp["p_1m"] = 1 / (1 + np.exp(-firmhazard.monthly_logits(x, params, 1)[:, 0]))
    lp[["permno", "month", "mi"]] = d[["permno", "month_end", "mi"]].to_numpy()
    lp["month"] = pd.to_datetime(lp["month"]).dt.to_period("M").dt.to_timestamp("M")
    lp["permno"] = lp["permno"].astype(int)
    inf = hazboot.influence(d, bounds, params)
    keys = pd.DataFrame({"permno": lp["permno"].to_numpy(), "month": lp["month"].to_numpy()})
    return lp, coefs.assign(event=event), {"panel": d, "bounds": bounds, "x": x,
                                           "keys": keys, "inf": inf}


def lp_check(d: pd.DataFrame, event: str) -> pd.DataFrame:
    """Fit through LP_TRAIN_END, score 2020 onward: default within 12 months, by decile."""
    end_mi = pd.Timestamp(prereg.LP_TRAIN_END).year * 12 + 12
    train = d.copy()
    for j in prereg.LP_LAGS:
        train.loc[train["mi"] + j > end_mi, f"y_{j}"] = np.nan
    bounds = firmhazard.winsor_bounds(train[train["mi"] <= end_mi])
    params, _ = firmhazard.fit_lags(train, bounds)
    test = d[(d["mi"] > end_mi)].copy()
    last = d.groupby("permno")["mi"].transform("max").loc[test.index]
    dflt = d.groupby("permno")[event].transform("max").astype(int).loc[test.index]
    data_end = int(d["mi"].max())
    hit = (last - test["mi"]).between(1, 12) & (dflt == 1)
    seen = hit | (test["mi"] + 12 <= np.minimum(last, data_end))
    test = test[seen]
    y = hit[seen].astype(float).to_numpy()
    pd1 = firmhazard.lambda_p(firmhazard.design(test, bounds), params)["pd_1y"].to_numpy()
    dec = pd.qcut(pd.Series(pd1).rank(method="first"), 10, labels=False) + 1
    out = pd.DataFrame({"decile": dec, "pred": pd1, "y": y}).groupby("decile").agg(
        rows=("y", "size"), predicted_pd_1y=("pred", "mean"), realized_share=("y", "mean"),
        defaults=("y", "sum")).reset_index()
    out.insert(0, "event", event)
    out["auc_out_of_sample"] = auc(y, pd1)
    return out


def bond_x(p: pd.DataFrame, model: dict) -> pd.DataFrame:
    """The hazard design rows of the issuer-months in p (same index as p)."""
    k = model["keys"].reset_index().rename(columns={"index": "row"})
    rows = p[["permno", "month"]].merge(k, on=["permno", "month"], how="left",
                                        validate="many_to_one")["row"]
    if rows.isna().any():
        raise ValueError("issuer-months without a hazard design row")
    return model["x"].iloc[rows.to_numpy(int)].set_axis(p.index)


def ratios(p: pd.DataFrame, by: list[str], model: dict) -> tuple:
    """Ratio table with the realized-default model refitted (one step) in every draw."""
    w = hazboot.weights(len(model["inf"].firms), prereg.BOOT_REPS, prereg.SEED_BOND_BOOT)
    p = p.reset_index(drop=True)
    return hazboot.ratio_draws(p, bond_x(p, model), model["inf"], by, w)


def fixed_ratios(p: pd.DataFrame, by: list[str], seed: int = prereg.SEED_BOND_BOOT) -> tuple:
    """The first run's interval: the realized-default model held fixed, issuers resampled."""
    return calibration.model_ratio_table(p, by, PAIRS, prereg.BOOT_REPS, seed, "permno")


def loans_vs_bonds(bond: pd.DataFrame, bond_draws: dict, bucket_tab: pd.DataFrame,
                   bucket_draws: dict) -> pd.DataFrame:
    """log(loan ratio at 4 quarters) - log(bond ratio at 1 year), independent bootstraps."""
    spec = importlib.util.spec_from_file_location("p3", ANALYSIS / "scripts" /
                                                  "mf772_phase3_loans.py")
    p3 = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(p3)
    loans, _ = p3.build()
    edges = [*prereg.LQ_BUCKETS, np.inf]
    loans["bucket_lo"] = pd.cut(loans["lq_base"], edges, right=False).map(
        lambda b: b.left).astype(float)
    rows = []
    for by, label in (([], "pooled"), (["bucket_lo"], "by bucket")):
        lt, ld = calibration.table(loans, by, "lq_base", prereg.HORIZONS_Q, prereg.BOOT_REPS,
                                   prereg.SEED_BOOT, return_draws=True)
        lt = lt[lt["k"] == 4].reset_index(drop=True)       # cumulated over steps 1 to 4
        bt, bd = (bond, bond_draws) if not by else (bucket_tab, bucket_draws)
        bt = bt[bt["horizon"] == "1y"].reset_index(drop=True)
        for i in range(len(lt)):
            key = None if not by else float(lt.at[i, "bucket_lo"])
            j = 0 if not by else bt.index[bt["bucket_lo"].astype(float) == key]
            if by and len(j) == 0:
                continue
            j = int(j if not by else j[0])
            diff = np.log(ld[4][:, i]) - np.log(bd["1y"][:, j])
            diff = diff[np.isfinite(diff)]
            lo, hi = (np.quantile(diff, [0.025, 0.975], method="inverted_cdf") if len(diff)
                      else (np.nan, np.nan))
            rows.append({"comparison": label, "bucket_lo": key,
                         "loan_rows": int(lt.at[i, "rows_t"]),
                         "loan_events_through_1y": int(lt.at[i, "events_through_k"]),
                         "loan_ratio_1y": lt.at[i, "ratio"], "bond_rows": int(bt.at[j, "rows"]),
                         "bond_issuers": int(bt.at[j, "clusters"]),
                         "bond_ratio_1y": bt.at[j, "ratio"],
                         "log_diff": np.log(lt.at[i, "ratio"] / bt.at[j, "ratio"]),
                         "log_diff_lo95": lo, "log_diff_hi95": hi,
                         "loan_above_bond": bool(lo > 0)})
    return pd.DataFrame(rows)


def predefault(b: pd.DataFrame, market: pd.DataFrame, lp: pd.DataFrame,
               m: pd.DataFrame) -> tuple[pd.DataFrame, list]:
    """Bankrupt firms' bonds 1 to 12 months before the default month (description only)."""
    d, funnel = bondpanel.select(b, "defaulter", strict=False)
    last = m[m["default_narrow"]].groupby("permno")["month_end"].max()
    last_mi = last.dt.year * 12 + last.dt.month
    d = d[d["permno"].isin(last_mi.index)]
    d["before"] = d["permno"].map(last_mi) - (d["month"].dt.year * 12 + d["month"].dt.month)
    d = d[d["before"].between(1, 12)].reset_index(drop=True)
    fits = bondpanel.fit_all(d, market)
    fits = fits[fits["recovery"] == prereg.BOND_RECOVERY_BASE]
    px = d.groupby(bondpanel.KEY).agg(median_price=("price", "median"),
                                      before=("before", "first")).reset_index()
    f = fits.merge(px, on=bondpanel.KEY).merge(lp[["permno", "month", "pd_1y"]],
                                               on=bondpanel.KEY, how="left")
    f["implied_pd_1y"] = 1 - np.exp(-f["lq_1y"])
    out = f.groupby("before").agg(issuer_months=("permno", "size"),
                                  issuers=("permno", "nunique"),
                                  median_price=("median_price", "median"),
                                  median_lq_1y=("lq_1y", "median"),
                                  mean_implied_pd_1y=("implied_pd_1y", "mean"),
                                  mean_model_pd_1y=("pd_1y", "mean")).reset_index()
    return out, funnel


def bp_point(tab: pd.DataFrame, horizon: str = "5y") -> float:
    return float(tab.loc[tab["horizon"] == horizon, "ratio"].iloc[0])


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--tag", required=True, help="database build tag the inputs come from")
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    b = pd.read_parquet(PANELS / "bond_week.parquet")
    b["week"] = pd.to_datetime(b["week"]).astype("datetime64[ns]")
    market = pd.read_parquet(PANELS / "market_daily.parquet")
    m = pd.read_parquet(PANELS / "issuer_month.parquet")
    m["month_end"] = pd.to_datetime(m["month_end"]).astype("datetime64[ns]")

    d, funnel = bondpanel.select(b, prereg.BOND_SAMPLE)
    fits = bondpanel.fit_all(d, market)
    print(f"fitted {fits.groupby(bondpanel.KEY).ngroups} issuer-months", flush=True)
    nc, _ = bondpanel.select(b[b["callable"] == "N"], prereg.BOND_SAMPLE)
    fits_nc = bondpanel.fit_all(nc, market)
    fits_nc = fits_nc[fits_nc["recovery"] == prereg.BOND_RECOVERY_BASE]

    lp, coefs, extra = lambda_p(m, prereg.LP_EVENT)
    lp_n, coefs_n, extra_n = lambda_p(m, "default_narrow")
    pd.concat([coefs, coefs_n]).to_csv(OUT / "lambda_p_model.csv", **FMT)
    pd.concat([lp_check(extra["panel"], prereg.LP_EVENT),
               lp_check(extra_n["panel"], "default_narrow")]).to_csv(
        OUT / "lambda_p_check.csv", **FMT)
    print("lambda-P done", flush=True)

    rating = bondpanel.issuer_rating(d)
    lpc = ["permno", "month", *[f"lp_{t}y" for t in T], *[f"pd_{t}y" for t in T], "p_1m"]
    panel = fits.merge(rating, on=bondpanel.KEY, how="left").merge(
        lp[lpc], on=bondpanel.KEY, how="left")
    funnel.append(("issuer-months with lambda-P (covariates at t)",
                   int(panel[panel["recovery"] == prereg.BOND_RECOVERY_BASE]["lp_1y"]
                       .notna().sum())))
    panel = panel[panel["lp_1y"].notna()].reset_index(drop=True)
    DERIVED.parent.mkdir(parents=True, exist_ok=True)
    panel.to_csv(DERIVED, **FMT)
    base = panel[panel["recovery"] == prereg.BOND_RECOVERY_BASE].copy()
    edges = [*prereg.LQ_BUCKETS, np.inf]
    base["bucket_lo"] = pd.cut(base["lq_1y"], edges, right=False).map(
        lambda x: x.left).astype(float)
    base["year"] = base["month"].dt.year

    pd.DataFrame(funnel, columns=["step", "rows"]).to_csv(OUT / "sample.csv", **FMT)
    q = base.groupby("rating_group").agg(
        issuer_months=("permno", "size"), issuers=("permno", "nunique"),
        median_bonds=("n_bonds", "median"),
        share_three_pieces=("n_free", lambda s: (s == 3).mean()),
        median_rmse_price_pts=("rmse_price_pts", "median"),
        p90_rmse_price_pts=("rmse_price_pts", lambda s: s.quantile(0.9)),
        median_rmse_spread_bp=("rmse_spread_bp", "median"),
        p90_rmse_spread_bp=("rmse_spread_bp", lambda s: s.quantile(0.9)),
        share_middle_piece_zero=("h2", lambda s: (s < 1e-9).mean()),
        share_at_bound=("at_bound", "mean"), share_converged=("success", "mean")).reset_index()
    q.to_csv(OUT / "curve_fit_quality.csv", **FMT)

    pooled = []
    for r in prereg.RECOVERY_GRID:
        t_, _ = ratios(panel[panel["recovery"] == r], [], extra)
        pooled.append(t_.assign(recovery=r).drop(columns="cell"))
    pd.concat(pooled).to_csv(OUT / "h3_pooled_by_recovery.csv", **FMT)
    bond_pooled, bond_draws = ratios(base, [], extra)
    fixed = fixed_ratios(base, [])[0].assign(interval="model held fixed (first run)")
    pd.concat([bond_pooled.assign(interval="model refitted in each draw"), fixed]).drop(
        columns="cell").to_csv(OUT / "h3_interval_methods.csv", **FMT)
    for name, by in (("h3_by_rating", ["rating_group"]), ("h3_by_year", ["year"])):
        ratios(base, by, extra)[0].to_csv(OUT / f"{name}.csv", **FMT)
    bucket_tab, bucket_draws = ratios(base, ["bucket_lo"], extra)
    bucket_tab.to_csv(OUT / "h3_by_bucket.csv", **FMT)
    ncp = fits_nc.merge(lp[lpc], on=bondpanel.KEY, how="inner")
    ratios(ncp, [], extra)[0].drop(columns="cell").to_csv(OUT / "h3_noncallable.csv", **FMT)
    nar = base.drop(columns=lpc[2:]).merge(lp_n[lpc], on=bondpanel.KEY, how="inner")
    ratios(nar, [], extra_n)[0].drop(columns="cell").to_csv(OUT / "h3_narrow_default.csv", **FMT)
    chk_base = base.reset_index(drop=True)
    chk = hazboot.exact_check(extra["panel"], extra["bounds"], extra["inf"], chk_base,
                              bond_x(chk_base, extra),
                              hazboot.weights(len(extra["inf"].firms), prereg.HAZBOOT_CHECK_REPS,
                                              prereg.SEED_BOND_BOOT + 1))
    chk.to_csv(OUT / "hazboot_check.csv", **FMT)
    dev = chk[["one_step", "exact"]] - float(bp_point(bond_pooled))
    print(f"one-step vs exact: sd {dev['one_step'].std():.3f} vs {dev['exact'].std():.3f}, "
          f"corr {dev['one_step'].corr(dev['exact']):.3f}", flush=True)

    bench = m[m["benchmark_issuer"]]
    sanity = {"benchmark_issuers_in_crsp": int(bench["permno"].nunique()),
              "benchmark_defaults_broad_2014_2025": int(
                  bench.loc[bench["month_end"].dt.year >= 2014, "default_broad"].sum()),
              "expected_defaults_from_model": float(base["p_1m"].sum())}
    h2b = loans_vs_bonds(bond_pooled, bond_draws, bucket_tab, bucket_draws)
    h2b.to_csv(OUT / "h2_vs_bonds.csv", **FMT)
    pre, _ = predefault(b, market, lp, m)
    pre.to_csv(OUT / "bond_predefault.csv", **FMT)

    bp = bond_pooled.set_index("horizon")
    summary = {"tag": args.tag, "issuer_months": len(base),
               "issuers": int(base["permno"].nunique()),
               "h3_pooled_base": {h: {c: float(bp.at[h, c]) for c in
                                      ("mean_lq", "mean_lp", "ratio", "ratio_lo95", "ratio_hi95")}
                                  for h in PAIRS},
               "h3_supported_by_horizon": {h: bool(bp.at[h, "ratio_lo95"] > 1) for h in PAIRS},
               "h2_loan_above_bond_pooled": bool(h2b.loc[h2b["comparison"] == "pooled",
                                                         "loan_above_bond"].iloc[0]),
               "benchmark_sanity": sanity}
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
