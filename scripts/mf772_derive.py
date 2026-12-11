"""Derived MF772 quantities on real data, using the pre-registered settings (src/mf772/prereg.py).

    python scripts/mf772_derive.py --tag 2026-11-21

Row level (gitignored, built on licensed inputs) in data/csv/mf772/derived/:
  loan_quarter_lq.csv      mark-implied flat intensity per loan-quarter, recovery grid + base
  fund_quarter_breach.csv  Merton assets and one-year breach probability per listed fund-quarter,
                           market inputs dated at the filing (the pre-registered "at filing t")
  fund_quarter_breach_qe.csv  the same with market inputs at quarter end (the first run's dating)
Aggregates (committed) in outputs/survival-corps/phase3-derived/:
  loan_funnel.csv, lq_by_lien_quarter.csv, lq_by_lien_recovery.csv, lq_buckets.csv,
  breach_by_fund.csv, breach_by_quarter.csv, breach_status.csv
No outcome (non-accrual) enters any of these files: they are the inputs to the tests, not tests.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ANALYSIS = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ANALYSIS))
from src.mf772 import intensity, prereg, structural  # noqa: E402
from src.mf772.curves import zero_at, zero_rows  # noqa: E402
from src.mf772db.io import PANELS  # noqa: E402

ROWS = ANALYSIS / "data" / "csv" / "mf772" / "derived"
AGG = ANALYSIS / "outputs" / "survival-corps" / "phase3-derived"
FMT = {"index": False, "float_format": "%.10g", "lineterminator": "\n"}


def loan_sample(q: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Apply the pre-registered filters in order and count what each one removes."""
    steps = [("all loan-quarters", pd.Series(True, index=q.index)),
             ("accruing at t", ~q["non_accrual"]),
             ("lien kept", q["lien_main"].isin(prereg.LIENS_IN)),
             ("spread present", q["spread"].notna()),
             ("spread in range", q["spread"].between(prereg.SPREAD_MIN, prereg.SPREAD_MAX)),
             ("maturity >= 1 quarter", q["ttm_years"] >= prereg.TTM_MIN)]
    keep, funnel = pd.Series(True, index=q.index), []
    for name, cond in steps:
        keep &= cond.fillna(False).astype(bool)
        funnel.append({"step": name, "rows": int(keep.sum())})
    return q[keep].copy(), pd.DataFrame(funnel)


def loans(market: pd.DataFrame) -> pd.DataFrame:
    q = pd.read_parquet(PANELS / "loan_quarter.parquet")
    s, funnel = loan_sample(q)
    funnel.to_csv(AGG / "loan_funnel.csv", **FMT)
    s = s.sort_values(["ticker", "borrower_key", "period"], kind="mergesort").reset_index(drop=True)
    z = zero_rows(market, pd.to_datetime(s["period"]))
    ttm, mark, spread = (s[c].to_numpy(float) for c in ("ttm_years", "mark", "spread"))
    for r in prereg.RECOVERY_GRID:
        h, cens, cap = intensity.solve_blocks(z, ttm, mark, spread, np.full(len(s), r))
        tag = f"r{round(r * 100)}"
        s[f"lq_{tag}"], s[f"censored_{tag}"], s[f"capped_{tag}"] = h, cens, cap
        print(f"lambda-Q solved at recovery {r:.0%}", flush=True)
    base = s["lien_main"].map(prereg.RECOVERY_BASE).to_numpy()
    s["recovery_base"] = base
    pick = {r: f"r{round(r * 100)}" for r in prereg.RECOVERY_GRID}
    for col in ("lq", "censored", "capped"):
        s[f"{col}_base"] = [s.at[i, f"{col}_{pick[b]}"] for i, b in zip(s.index, base, strict=True)]
    for k in prereg.HORIZONS_Q:
        s[f"pd_{k}q_base"] = 1 - np.exp(-s["lq_base"] * k / 4)
    s["stressed"] = s["mark"] < prereg.STRESS_MARK
    edges = [*prereg.LQ_BUCKETS, np.inf]
    s["lq_bucket"] = pd.cut(s["lq_base"], edges, right=False).astype(str)
    keep = ["ticker", "manager", "traded", "borrower_key", "period", "lien_main", "sector",
            "mark", "spread", "ttm_years", "ttm_any_filled", "pik", "stressed", "recovery_base",
            *[c for c in s.columns if c.startswith(("lq_", "censored_", "capped_", "pd_"))]]
    return s[keep]


def loan_aggregates(s: pd.DataFrame) -> None:
    g = s.groupby(["lien_main", "period"])
    out = g["lq_base"].describe(percentiles=[0.1, 0.25, 0.5, 0.75, 0.9]).reset_index()
    out["share_censored"] = g["censored_base"].mean().to_numpy()
    out["share_capped"] = g["capped_base"].mean().to_numpy()
    out["median_mark"] = g["mark"].median().to_numpy()
    out["median_spread"] = g["spread"].median().to_numpy()
    out.to_csv(AGG / "lq_by_lien_quarter.csv", **FMT)
    rows = []
    for lien, part in s.groupby("lien_main"):
        for r in prereg.RECOVERY_GRID:
            tag = f"r{round(r * 100)}"
            rows.append({"lien_main": lien, "recovery": r, "rows": len(part),
                         "mean_lq": part[f"lq_{tag}"].mean(),
                         "median_lq": part[f"lq_{tag}"].median(),
                         "share_censored": part[f"censored_{tag}"].mean(),
                         "share_capped": part[f"capped_{tag}"].mean()})
    pd.DataFrame(rows).to_csv(AGG / "lq_by_lien_recovery.csv", **FMT)
    b = s.groupby(["lq_bucket"]).agg(rows=("lq_base", "size"), mean_lq=("lq_base", "mean"),
                                     mean_mark=("mark", "mean")).reset_index()
    b.to_csv(AGG / "lq_buckets.csv", **FMT)


MARKET_DAY = ["price", "mktcap_usd"]
MARKET_WEEK = ["iv3m_100", "iv3m_90", "iv3m_80", "iv1m_put25d", "rv3m", "div_yield_12m",
               "cds5y_bp"]


def at_filing(fq: pd.DataFrame) -> pd.DataFrame:
    """Re-date the market inputs from quarter end to the filing date (change log 2026-11-25).

    Accounting stays from filing t; price and market cap are the last fund day up to 10 days
    before `filed`, the vols and dividend yield the last fund week up to 10 days before, as the
    database does at quarter end. P/NAV is the price at filing over NAV per share at period."""
    fq = fq.drop(columns=MARKET_DAY + MARKET_WEEK).copy()
    fq["asof"] = pd.to_datetime(fq["filed"]).astype("datetime64[ns]")
    has = fq["asof"].notna()
    day = pd.read_parquet(PANELS / "fund_daily.parquet", columns=["ticker", "date", *MARKET_DAY])
    week = pd.read_parquet(PANELS / "fund_week.parquet",
                           columns=["ticker", "week", "ret_week", *MARKET_WEEK])
    left = fq.loc[has, ["ticker", "asof"]].reset_index().sort_values("asof")
    for right, on in ((day.dropna(subset=["price"]), "date"),
                      (week.dropna(subset=["ret_week"]).drop(columns="ret_week"), "week")):
        r = right.rename(columns={on: "asof"})
        r["asof"] = pd.to_datetime(r["asof"]).astype("datetime64[ns]")
        left = pd.merge_asof(left, r.sort_values("asof"), on="asof", by="ticker",
                             direction="backward", tolerance=pd.Timedelta(days=10))
    left = left.set_index("index")
    for c in MARKET_DAY + MARKET_WEEK:
        fq[c] = left[c].reindex(fq.index)
    fq["p_nav"] = fq["price"] / fq["nav_per_share"]
    return fq


def sigma_e(fq: pd.DataFrame) -> pd.DataFrame:
    """Attach iv3m_100_model from the last fund week up to `asof`; pick the vol by order."""
    w = pd.read_parquet(PANELS / "fund_week.parquet", columns=["ticker", "week", "iv3m_100_model"])
    w = w.rename(columns={"week": "asof"}).dropna().sort_values("asof")
    w["asof"] = w["asof"].astype("datetime64[ns]")
    fq = pd.merge_asof(fq.sort_values("asof"), w, on="asof", by="ticker", direction="backward",
                       tolerance=pd.Timedelta(days=14))
    vol, src = pd.Series(np.nan, index=fq.index), pd.Series("", index=fq.index)
    for col in prereg.SIGMA_E_ORDER:
        fill = vol.isna() & fq[col].notna()
        vol[fill], src[fill] = fq.loc[fill, col] / 100, col
    return fq.assign(sigma_e=vol, sigma_e_source=src.replace("", np.nan))


def funds(market: pd.DataFrame, filing: bool = True) -> pd.DataFrame:
    """Breach per fund-quarter; market inputs at the filing date, or at quarter end."""
    fq = pd.read_parquet(PANELS / "fund_quarter.parquet")
    fq["date"] = pd.to_datetime(fq["date"]).astype("datetime64[ns]")
    fq = at_filing(fq) if filing else fq.assign(asof=fq["date"])
    fq = fq[fq["mktcap_usd"].notna() & fq["debt"].notna() & fq["liabilities"].notna()].copy()
    fq = sigma_e(fq).sort_values(["ticker", "date"], kind="mergesort").reset_index(drop=True)
    z = zero_rows(market, fq["asof"])
    fq["r_1y"] = zero_at(z, np.ones((len(fq), 1)))[:, 0]
    fq["div_yield"] = fq["div_yield_12m"] / 100      # on equity; converted to assets below
    fq["barrier"] = prereg.COVERAGE_LIMIT * fq["debt"] + fq["non_debt_liabilities"]
    out = []
    for row in fq.itertuples():
        a = sa = pi = delta = np.nan
        if np.isnan(row.sigma_e) or np.isnan(row.div_yield):
            status = "missing vol or payout"
        else:
            a, sa, ok = structural.merton_solve(row.mktcap_usd, row.sigma_e, row.liabilities,
                                                row.r_1y, prereg.MERTON_T)
            if not ok:
                status = "merton did not solve"
            else:
                delta = row.div_yield * row.mktcap_usd / a     # payout rate on assets
                pi = structural.breach_probability(a, row.barrier, sa, row.r_1y, delta,
                                                   prereg.BREACH_T)
                status = "at or below barrier" if a <= row.barrier else "ok"
        out.append({"assets_mkt": a, "sigma_a": sa, "delta": delta, "breach_1y": pi,
                    "status": status})
    fq = pd.concat([fq, pd.DataFrame(out)], axis=1)
    fq["date"] = fq["date"].dt.strftime("%Y-%m-%d")
    fq["asof"] = fq["asof"].dt.strftime("%Y-%m-%d")
    keep = ["ticker", "date", "filed", "asof", *prereg.H4_SKEW, "mktcap_usd", "liabilities", "debt",
            "non_debt_liabilities", "barrier", "asset_coverage", "p_nav", "sigma_e",
            "sigma_e_source", "r_1y", "div_yield", "delta", "assets_mkt", "sigma_a",
            "breach_1y", "status"]
    return fq[keep]


def fund_aggregates(f: pd.DataFrame) -> None:
    ok = f[f["status"].isin(["ok", "at or below barrier"])]
    by = ok.groupby("ticker")["breach_1y"]
    t = pd.DataFrame({"quarters": by.size(), "median_breach": by.median(), "max_breach": by.max(),
                      "quarter_of_max": ok.loc[by.idxmax(), ["ticker", "date"]]
                      .set_index("ticker")["date"]}).reset_index()
    t.to_csv(AGG / "breach_by_fund.csv", **FMT)
    q = ok.groupby("date")["breach_1y"].describe(percentiles=[0.25, 0.5, 0.75]).reset_index()
    q.to_csv(AGG / "breach_by_quarter.csv", **FMT)
    s = f.groupby(["status", "sigma_e_source"], dropna=False).size().rename("rows").reset_index()
    s.to_csv(AGG / "breach_status.csv", **FMT)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tag", required=True, help="database build tag the inputs come from")
    args = parser.parse_args()
    ROWS.mkdir(parents=True, exist_ok=True)
    AGG.mkdir(parents=True, exist_ok=True)
    market = pd.read_parquet(PANELS / "market_daily.parquet")
    lq = loans(market)
    lq.to_csv(ROWS / "loan_quarter_lq.csv", **FMT)
    loan_aggregates(lq)
    br = funds(market)
    br.to_csv(ROWS / "fund_quarter_breach.csv", **FMT)
    fund_aggregates(br)
    funds(market, filing=False).to_csv(ROWS / "fund_quarter_breach_qe.csv", **FMT)
    print(f"tag {args.tag}: {len(lq):,} loan-quarters, {len(br):,} fund-quarters")


if __name__ == "__main__":
    main()
