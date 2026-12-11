"""market_daily, and the GSW zero curve evaluated at any maturity (used by the bond panels).

The Fed's GSW file gives Nelson-Siegel-Svensson parameters per day; the zero yield at maturity m
years is beta0 + beta1 L1 + beta2 (L1 - e1) + beta3 (L2 - e2), with Lk = (1 - e^{-m/tauk}) /
(m/tauk) and ek = e^{-m/tauk}, in percent, continuously compounded. Days where beta3 is missing
(the Nelson-Siegel years) use beta3 = 0. Maturities under 0.25 years are evaluated at 0.25.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

GSW_KEEP = ["SVENY01", "SVENY02", "SVENY03", "SVENY05", "SVENY07", "SVENY10", "SVENY20",
            "SVENY30"]
MARKET_LABELS = {"Mstar US LL TR USD": "lsta_ll_tr", "Mstar US LL 100 PR": "lsta_ll100",
                 "INVESCO SENIOR LOAN ETF": "bkln", "SS BLACKSTONE SR LOAN ETF": "srln",
                 "VANECK BDC INCOME ETF": "bizd", "S&P 500 INDEX": "spx"}


def gsw_zero(curve: pd.DataFrame, dates: pd.Series, maturity: pd.Series) -> pd.Series:
    """Zero yield (percent) for each (date, maturity) pair, using the latest curve <= date."""
    params = curve[["date", "BETA0", "BETA1", "BETA2", "BETA3", "TAU1", "TAU2"]].copy()
    params["date"] = pd.to_datetime(params["date"]).astype("datetime64[ns]")
    left = pd.DataFrame({"date": pd.to_datetime(dates).astype("datetime64[ns]").to_numpy(),
                         "m": maturity.to_numpy(), "i": np.arange(len(dates))}).sort_values("date")
    p = pd.merge_asof(left, params.dropna(subset=["BETA0"]).sort_values("date"), on="date",
                      direction="backward", tolerance=pd.Timedelta(days=7)).sort_values("i")
    m = p["m"].clip(lower=0.25).to_numpy()
    t1, t2 = p["TAU1"].to_numpy(), p["TAU2"].fillna(1.0).to_numpy()
    e1, e2 = np.exp(-m / t1), np.exp(-m / t2)
    l1, l2 = (1 - e1) / (m / t1), (1 - e2) / (m / t2)
    y = (p["BETA0"] + p["BETA1"] * l1 + p["BETA2"] * (l1 - e1)
         + p["BETA3"].fillna(0) * (l2 - e2)).to_numpy()
    return pd.Series(np.where(np.isnan(p["m"].to_numpy()), np.nan, y), index=dates.index)


def daily(fred: pd.DataFrame, gsw: pd.DataFrame, bbg_market: pd.DataFrame,
          bbg_rates: pd.DataFrame, etf: pd.DataFrame, ff: pd.DataFrame) -> pd.DataFrame:
    f = fred.assign(date=pd.to_datetime(fred["date"])).pivot_table(
        index="date", columns="series", values="value")
    f.columns = [f"fred_{c.lower()}" for c in f.columns]
    g = gsw.assign(date=pd.to_datetime(gsw["date"])).set_index("date")[GSW_KEEP]
    g.columns = [f"gsw_{c.lower()}" for c in g.columns]
    m = bbg_market.copy()
    m["name"] = m["label"].map(MARKET_LABELS).fillna(m["security"].str.split().str[0].str.lower())
    m["col"] = m["name"] + np.where(m["field"] == "PX_LAST", "_px", "_tr_pct")
    m = m.assign(date=pd.to_datetime(m["date"])).pivot_table(index="date", columns="col",
                                                             values="value")
    m.columns = [f"bbg_{c}" for c in m.columns]
    r = bbg_rates.assign(date=pd.to_datetime(bbg_rates["date"]),
                         col=lambda x: "bbg_" + x["security"].str.split().str[0].str.lower())
    r = r.pivot_table(index="date", columns="col", values="value")
    e = etf.assign(date=pd.to_datetime(etf["date"]),
                   col=lambda x: "crsp_" + x["ticker"].str.lower() + "_ret")
    e = e.pivot_table(index="date", columns="col", values="ret")
    k = ff.assign(date=pd.to_datetime(ff["date"])).set_index("date")
    k.columns = ["ff_" + c.lower().replace("-", "_") for c in k.columns]
    out = pd.concat([f, g, m, r, e, k], axis=1).sort_index()
    out = out[out.index >= "2013-01-01"]
    return out.reset_index().rename(columns={"index": "date"})
