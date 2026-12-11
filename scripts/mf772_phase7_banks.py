"""Phase 7a: do bank shares and CDS move with the funds, in proportion to exposure (H6)?

    python scripts/mf772_phase7_banks.py --tag 2026-11-21 --sim   # gate, no outcomes
    python scripts/mf772_phase7_banks.py --tag 2026-11-21         # the tests

Inputs: the panels bank_week, fund_week, market_daily.
Settings: src/mf772/prereg.py, H6 block (fixed 2026-11-25, before any outcome met a shock).
Writes aggregates only, to outputs/survival-corps/phase7/:
  banks_sim_checks.csv, banks_sample.csv, shock.csv, h6_returns.csv, h6_cds.csv,
  h6_exposure_xs.csv, banks_summary.json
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
from src.mf772 import bankshock as bs  # noqa: E402
from src.mf772db.io import PANELS  # noqa: E402

OUT = ANALYSIS / "outputs" / "survival-corps" / "phase7"
FMT = {"index": False, "float_format": "%.10g", "lineterminator": "\n"}
GAMMA_SIM = 0.003                     # planted interaction for the coverage check


def load() -> dict:
    bw = pd.read_parquet(PANELS / "bank_week.parquet")
    fw = pd.read_parquet(PANELS / "fund_week.parquet",
                         columns=["ticker", "week", "ret_week", "mktcap_usd"])
    md = pd.read_parquet(PANELS / "market_daily.parquet")
    cols = (*prereg.H6_ORTHO, prereg.H6_ALT_INDEX)
    wk = bs.weekly_returns(md, cols).merge(bs.fund_index(fw), on="week", how="inner")
    wk = wk.sort_values("week").reset_index(drop=True)
    sh = pd.DataFrame({"week": wk["week"], "funds": wk["funds"]})
    s, b = bs.orthogonal_shock(wk["fund_ret"], wk[list(prereg.H6_ORTHO)])
    sh["s"] = s
    sh["s_bizd"] = bs.orthogonal_shock(wk[prereg.H6_ALT_INDEX], wk[list(prereg.H6_ORTHO)])[0]
    sh["s_spx"] = bs.orthogonal_shock(wk["fund_ret"], wk[list(prereg.H6_ORTHO_ALT)])[0]
    sh["s_lead"] = sh["s"].shift(-1).where(sh["week"].diff(-1).dt.days == -7)
    corr = {c: float(np.corrcoef(sh["s"].dropna(), wk.loc[sh["s"].notna(), c])[0, 1])
            for c in prereg.H6_ORTHO}
    d = bs.panel(bw, sh)
    funnel = [("bank-weeks", len(bw)), (f"{prereg.H6_MIN_DAYS}+ trading days",
              int((bw["days"] >= prereg.H6_MIN_DAYS).sum())),
              ("with a fund shock that week", len(d)),
              ("with public exposure and last week's size",
               int(d[["e", "log_mc_lag", "s"]].notna().all(axis=1).sum())),
              ("with a CDS change", int(d[["dcds", "e", "log_mc_lag"]].notna().all(axis=1).sum()))]
    return {"bw": bw, "d": d, "shock": sh, "funnel": funnel, "ortho_b": b, "corr": corr}


def boot(z: dict, reps: int, seed: int) -> dict:
    return wildboot.wild_cluster_t_fast(z["y"], z["X"], z["groups"], 0, reps, seed,
                                        df_absorbed=z["df_absorbed"])


def simulate(d: pd.DataFrame) -> pd.DataFrame:
    """Planted returns on the real rows, exposure and shock: gamma 0 (size), GAMMA_SIM (cover)."""
    z = bs.design(d, "r")
    rows = z["rows"].reset_index(drop=True)
    bank = pd.factorize(rows["permno"])[0]
    week = pd.factorize(rows["week"])[0]
    nb, nw = bank.max() + 1, week.max() + 1
    xr = d.dropna(subset=["r", "s", "e", "log_mc_lag"])
    e_bar = xr.groupby("permno")["e"].mean().reindex(rows["permno"].unique()).to_numpy()
    size = xr.groupby("permno")["log_mc_lag"].mean().reindex(rows["permno"].unique()).to_numpy()
    terc = pd.qcut(size, 3, labels=False)
    load = 1 + 0.5 * (e_bar - e_bar.mean()) / e_bar.std()
    order = np.lexsort((week, bank))
    first = np.r_[True, bank[order][1:] != bank[order][:-1]]
    rng = np.random.Generator(np.random.PCG64(prereg.SEED_H6))
    x0 = z["X"][:, 0]
    rej = cover = rej_bank = 0
    for _ in range(prereg.H6_SIM_REPS):
        f = rng.normal(0, 0.015, size=(3, nw))
        u = rng.normal(0, 0.03, size=len(rows))
        eps = np.empty(len(rows))
        prev = 0.0
        for k, i in enumerate(order):         # AR(1) within bank, in week order
            prev = u[i] if first[k] else prereg.H6_SIM_AR * prev + u[i]
            eps[i] = prev
        y = (rng.normal(0, 0.005, nb)[bank] + rng.normal(0, 0.02, nw)[week]
             + load[bank] * f[terc[bank], week] + eps)
        yd = absorb.demean(y, rows["permno"].to_numpy(), rows["week"].to_numpy())
        seed = int(rng.integers(2**31))
        r0 = wildboot.wild_cluster_t_fast(yd, z["X"], z["groups"], 0, prereg.H6_SIM_BOOT, seed,
                                          df_absorbed=z["df_absorbed"])
        r1 = wildboot.wild_cluster_t_fast(yd + GAMMA_SIM * x0, z["X"], z["groups"], 0,
                                          prereg.H6_SIM_BOOT, seed, df_absorbed=z["df_absorbed"])
        rej += not (r0["lo"] <= 0 <= r0["hi"])
        # Description only (change log 2026-11-25): the same test clustered by bank, which the
        # common week shock should break. Same seed, no extra draws from rng.
        rb = wildboot.wild_cluster_t_fast(yd, z["X"], z["bank"], 0, prereg.H6_SIM_BOOT, seed,
                                          df_absorbed=z["df_absorbed"])
        rej_bank += not (rb["lo"] <= 0 <= rb["hi"])
        cover += r1["lo"] <= GAMMA_SIM <= r1["hi"]
    n = prereg.H6_SIM_REPS
    lo, hi = prereg.H4_SIM_SIZE
    return pd.DataFrame([
        {"check": "bank test size", "planted": 0.0, "datasets": n, "rate": rej / n,
         "passes": lo <= rej / n <= hi},
        {"check": "bank test coverage", "planted": GAMMA_SIM, "datasets": n, "rate": cover / n,
         "passes": cover / n >= prereg.H4_SIM_COVER},
        {"check": "bank-clustered size (description, not a gate)", "planted": 0.0, "datasets": n,
         "rate": rej_bank / n, "passes": True}])


def twoway_se(d: pd.DataFrame, y: str) -> float:
    from linearmodels.panel import PanelOLS
    x = d.dropna(subset=[y, "s", "e", "log_mc_lag"]).set_index(["permno", "week"])
    X = pd.DataFrame({"se": x["s"] * x["e"], "e": x["e"], "slog": x["s"] * x["log_mc_lag"]})
    fit = PanelOLS(x[y], X, entity_effects=True, time_effects=True).fit(
        cov_type="clustered", cluster_entity=True, cluster_time=True)
    return float(fit.std_errors["se"])


def row(label: str, outcome: str, z: dict, sign: int, test: bool) -> dict:
    r = boot(z, prereg.H6_BOOT_REPS, prereg.SEED_H6)
    ok = r["lo"] > 0 if sign > 0 else r["hi"] < 0
    return {"spec": label, "outcome": outcome, "role": "test" if test else "robustness",
            "coef": r["coef"], "se": r["se"], "lo": r["lo"], "hi": r["hi"], "p": r["p_boot"],
            "n": z["n"], "banks": z["banks"], "weeks": z["weeks"],
            "expected_sign": sign, "supported": bool(ok) if test else np.nan}


def specs(d: pd.DataFrame, y: str) -> list[tuple[str, pd.DataFrame, dict]]:
    crisis = d["week"].between(*pd.to_datetime(list(prereg.H6_CRISIS)))
    out = [("base", d, {}), ("BIZD shock", d, {"s": "s_bizd"}),
           ("market-only orthogonal", d, {"s": "s_spx"}),
           ("exposure rank", d, {"e": "e_rank"}), ("loans over total loans", d, {"e": "e_loans"}),
           ("2023 bank failures out", d[~crisis], {}),
           ("from 2024-06", d[d["week"] >= prereg.H6_LATE_FROM], {}),
           ("plus loans over assets", d, {"extra": ("loans_assets",)}),
           ("placebo: next week's shock", d, {"s": "s_lead"})]
    if y == "r":
        out[1:1] = [("raw returns", d, {"y": "r_raw"}), ("two-week return", d, {"y": "r2"})]
    return out


def run(d: pd.DataFrame, y: str, sign: int) -> pd.DataFrame:
    rows = []
    for label, v, kw in specs(d, y):
        yy = kw.pop("y", y)
        z = bs.design(v, yy, **kw)
        rows.append(row(label, yy, z, sign, label == "base"))
        print(f"{y} {label}: {rows[-1]['coef']:.5g} [{rows[-1]['lo']:.5g}, "
              f"{rows[-1]['hi']:.5g}]", flush=True)
    s10 = d["s"].quantile(0.1)
    rows.append(row("stress weeks (bottom decile)", y, bs.design(d[d["s"] <= s10], y), sign,
                    False) | {"role": "description"})
    out = pd.DataFrame(rows)
    out["se_twoway"] = np.where(out["spec"] == "base", twoway_se(d, y), np.nan)
    return out


def exposure_xs(bw: pd.DataFrame) -> pd.DataFrame:
    x = bw.dropna(subset=["ndfi_business_credit", "tier1_capital"]).sort_values("week")
    x = x.groupby(["permno", "y9c_qdate"]).last().reset_index()
    x["bci_tier1"] = x["ndfi_business_credit"] / x["tier1_capital"]
    rows = []
    for q, g in x.groupby("y9c_qdate"):
        rows.append({"y9c_quarter": str(q.date()), "banks": len(g),
                     "median_bci_tier1": g["bci_tier1"].median(),
                     "median_nbfi_tier1": g["nbfi_to_tier1"].median(),
                     "bci_share_of_nbfi": g["ndfi_business_credit"].sum() / g["nbfi_loans"].sum(),
                     "rank_corr": g["bci_tier1"].corr(g["nbfi_to_tier1"], method="spearman")})
    return pd.DataFrame(rows)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--tag", required=True, help="database build tag the inputs come from")
    ap.add_argument("--sim", action="store_true", help="run only the simulation gate")
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    x = load()
    pd.DataFrame(x["funnel"], columns=["step", "rows"]).to_csv(OUT / "banks_sample.csv", **FMT)
    if args.sim:
        sim = simulate(x["d"])
        sim.to_csv(OUT / "banks_sim_checks.csv", **FMT)
        print(sim.to_string(index=False))
        sys.exit(0 if sim["passes"].all() else 1)
    if not pd.read_csv(OUT / "banks_sim_checks.csv")["passes"].all():
        sys.exit("simulation gate has not passed; run with --sim first")
    sh = x["shock"]
    sh[["week", "funds", "s", "s_bizd", "s_spx"]].assign(week=sh["week"].dt.strftime("%Y-%m-%d"))\
        .to_csv(OUT / "shock.csv", **FMT)
    ret = run(x["d"], "r", +1)
    cds = run(x["d"], "dcds", -1)
    ret.to_csv(OUT / "h6_returns.csv", **FMT)
    cds.to_csv(OUT / "h6_cds.csv", **FMT)
    exposure_xs(x["bw"]).to_csv(OUT / "h6_exposure_xs.csv", **FMT)
    summ = {"tag": args.tag, "shock_corr_with_regressors": x["corr"],
            "shock_weeks": int(sh["s"].notna().sum()),
            "returns_base": ret.iloc[0].to_dict(), "cds_base": cds.iloc[0].to_dict()}
    (OUT / "banks_summary.json").write_text(json.dumps(summ, indent=2, default=float) + "\n")


if __name__ == "__main__":
    main()
