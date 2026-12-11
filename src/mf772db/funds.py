"""Fund panels: fund_daily (listed BDCs), fund_week (listed BDCs), fund_quarter (all 35 funds).

Daily prices are CRSP to 2025-12-31 and Bloomberg from 2026-01-01; the December 2025 overlap
passed the splice gate (scripts/pivot_bloomberg_ingest.py). Units are harmonized here: CRSP
market cap is in $ thousands and Bloomberg's in $ millions, both become dollars; Bloomberg total
returns are in percent and become fractions. Quarterly income items come from SEC companyfacts:
a three-month fact where filed, else the difference of two year-to-date facts with the same start.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

SPLICE = pd.Timestamp("2026-01-01")
DURATION = {"nii": ["NetInvestmentIncome", "InvestmentIncomeNet"],
            "investment_income": ["GrossInvestmentIncomeOperating",
                                  "InvestmentIncomeInterestAndDividend"],
            "interest_expense": ["InterestExpense", "InterestExpenseDebt",
                                 "InterestExpenseNonoperating", "InterestExpenseOperating",
                                 "InterestExpenseBorrowings", "InterestAndDebtExpense"],
            "dps": ["InvestmentCompanyDistributionToShareholdersPerShare",
                    "CommonStockDividendsPerShareDeclared",
                    "DistributionMadeToLimitedPartnerDistributionsPaidPerUnit"],
            "nii_per_share": ["InvestmentCompanyInvestmentIncomeLossPerShare"]}
INSTANT = {"shares_out": ["SharesOutstanding"], "net_assets": ["StockholdersEquity", "AssetsNet"],
           "unfunded_commitments": ["InvestmentCompanyFinancialCommitmentToInvesteeFutureAmount"],
           "debt_alt": ["DebtLongtermAndShorttermCombinedAmount", "DebtInstrumentCarryingAmount",
                        "LineOfCredit"],
           "shares_common": ["CommonStockSharesOutstanding"]}
IV_FIELDS = {"3MTH_IMPVOL_100.0%MNY_DF": "iv3m_100", "3MTH_IMPVOL_90.0%MNY_DF": "iv3m_90",
             "6MTH_IMPVOL_100.0%MNY_DF": "iv6m_100", "6MTH_IMPVOL_90.0%MNY_DF": "iv6m_90",
             "12MTH_IMPVOL_100.0%MNY_DF": "iv12m_100", "12MTH_IMPVOL_90.0%MNY_DF": "iv12m_90",
             "3MTH_IMPVOL_80%MNY_DF": "iv3m_80", "3MTH_IMPVOL_95.0%MNY_DF": "iv3m_95",
             "3MTH_IMPVOL_110.0%MNY_DF": "iv3m_110", "1M_PUT_IMP_VOL_25DELTA_DFLT": "iv1m_put25d",
             "OPEN_INT_TOTAL_PUT": "put_open_interest", "EQY_DVD_YLD_12M": "div_yield_12m",
             "EQY_DVD_YLD_IND": "div_yield_ind"}


def _ticker(security: pd.Series) -> pd.Series:
    return security.str.split().str[0]


def daily(crsp: pd.DataFrame, bbg: pd.DataFrame) -> pd.DataFrame:
    c = crsp.assign(date=pd.to_datetime(crsp["date"]), mktcap_usd=crsp["mktcap"] * 1e3,
                    source="crsp")[["ticker", "date", "price", "ret", "mktcap_usd", "volume",
                                    "source"]]
    c = c[c["date"] < SPLICE]
    b = bbg[bbg["label"].fillna("").str.startswith("BDC ")].copy()
    b["ticker"] = b["label"].str[4:]
    b = b.pivot_table(index=["ticker", "date"], columns="field", values="value").reset_index()
    b = pd.DataFrame({"ticker": b["ticker"], "date": pd.to_datetime(b["date"]),
                      "price": b.get("PX_LAST"),
                      "ret": b.get("DAY_TO_DAY_TOT_RETURN_GROSS_DVDS") / 100,
                      "mktcap_usd": b.get("CUR_MKT_CAP") * 1e6, "volume": b.get("PX_VOLUME"),
                      "source": "bloomberg"})
    out = pd.concat([c, b[b["date"] >= SPLICE]], ignore_index=True)
    out["price"] = out["price"].abs()  # CRSP marks bid/ask midpoints with a minus sign
    return out.sort_values(["ticker", "date"]).reset_index(drop=True)


def _week_end(dates: pd.Series) -> pd.Series:
    d = pd.to_datetime(dates)
    return d + pd.to_timedelta((4 - d.dt.weekday) % 7, unit="D")


def weekly(day: pd.DataFrame, iv: pd.DataFrame, deep: pd.DataFrame, fundw: pd.DataFrame,
           cds: pd.DataFrame) -> pd.DataFrame:
    """cds: tidy (ticker, date, value) five-year spreads in basis points."""
    d = day.assign(week=_week_end(day["date"]), g=1 + day["ret"])
    w = d.groupby(["ticker", "week"]).agg(ret_week=("g", "prod"), price=("price", "last"),
                                          mktcap_usd=("mktcap_usd", "last"),
                                          days=("date", "size")).reset_index()
    w["ret_week"] -= 1
    # realized, not implied: 63 trading days of log returns, annualized, in percent like the IVs.
    # Fills no IV column; it is the vol input where options don't trade (KBDC) or IV has gaps.
    d = d.sort_values(["ticker", "date"])
    logret = np.log1p(d["ret"])
    d["rv3m"] = logret.groupby(d["ticker"]).transform(
        lambda x: x.rolling(63, min_periods=50).std()) * np.sqrt(252) * 100
    rv = d.groupby(["ticker", "week"])["rv3m"].last().reset_index()
    w = w.merge(rv, on=["ticker", "week"], how="left", validate="one_to_one")
    bb = pd.concat([iv, deep, fundw], ignore_index=True)
    bb = bb[bb["field"].isin(IV_FIELDS)].assign(ticker=lambda x: _ticker(x["security"]),
                                                week=lambda x: _week_end(x["date"]))
    bb = bb.pivot_table(index=["ticker", "week"], columns="field", values="value", aggfunc="last")
    bb = bb.rename(columns=IV_FIELDS).reset_index()
    spreads = cds.assign(week=_week_end(cds["date"]))
    spreads = (spreads.sort_values("date").groupby(["ticker", "week"])["value"].last()
               .rename("cds5y_bp").reset_index())
    out = w.merge(bb, on=["ticker", "week"], how="outer").merge(spreads, on=["ticker", "week"],
                                                                 how="left")
    return out[out["ticker"].isin(day["ticker"].unique())].sort_values(["ticker", "week"])


def _quarterly(long: pd.DataFrame) -> pd.DataFrame:
    """Three-month value per (ticker, concept, end): direct fact, else YTD difference."""
    f = long.dropna(subset=["start"]).copy()
    f["start"], f["end"] = pd.to_datetime(f["start"]), pd.to_datetime(f["end"])
    f["days"] = (f["end"] - f["start"]).dt.days
    f = f.sort_values(["ticker", "concept", "start", "end"])
    f["prev"] = f.groupby(["ticker", "concept", "start"])["value"].shift()
    f["diff"] = np.where(f["days"] <= 100, f["value"], f["value"] - f["prev"])
    direct = f[f["days"].between(80, 100)].set_index(["ticker", "concept", "end"])["value"]
    derived = f[f["days"] > 100].dropna(subset=["diff"]).set_index(
        ["ticker", "concept", "end"])["diff"]
    derived = derived[~derived.index.duplicated()]
    direct = direct[~direct.index.duplicated()]
    both = direct.combine_first(derived).rename("value").reset_index()
    both["derived"] = ~both.set_index(["ticker", "concept", "end"]).index.isin(direct.index)
    return both


def _pick(frame: pd.DataFrame, mapping: dict[str, list[str]], date_col: str) -> pd.DataFrame:
    out = None
    for name, concepts in mapping.items():
        sub = frame[frame["concept"].isin(concepts)].copy()
        sub["rank"] = sub["concept"].map({c: i for i, c in enumerate(concepts)})
        sub = sub.sort_values("rank").drop_duplicates(["ticker", date_col])
        cols = {"value": name} | ({"derived": f"{name}_ytd_derived"} if "derived" in sub else {})
        sub = sub[["ticker", date_col, *cols]].rename(columns=cols)
        out = sub if out is None else out.merge(sub, on=["ticker", date_col], how="outer")
    return out


def _sec_fill(q: pd.DataFrame) -> pd.DataFrame:
    """Fill gaps from the funds' other SEC tags (sec_bdc_fundamentals_extra); never overwrite.
    debt: total debt where LongTermDebt is not tagged (BCRED, HLEND, KFIT). shares_out: total
    common shares. nav_per_share: net assets / shares, for funds that tag NAV only by share
    class (the non-traded funds, whose classes carry nearly the same NAV). sec_filled lists them."""
    q["sec_filled"] = ""
    for col, alt in (("debt", "debt_alt"), ("shares_out", "shares_common")):
        if alt in q:
            gap = q[col].isna() & q[alt].notna() & (q[alt] > 0)
            q.loc[gap, col] = q.loc[gap, alt]
            q.loc[gap, "sec_filled"] += f"{col};"
    derived = q["net_assets"] / q["shares_out"].where(q["shares_out"] > 0)
    gap = q["nav_per_share"].isna() & derived.notna()
    q.loc[gap, "nav_per_share"] = derived[gap]
    q.loc[gap, "sec_filled"] += "nav_per_share;"
    return q.drop(columns=[c for c in ("debt_alt", "shares_common") if c in q])


BBG_QUARTERLY = {"BS_TOT_ASSET": "assets", "BS_TOT_LIAB2": "liabilities",
                 "SHORT_AND_LONG_TERM_DEBT": "debt", "BS_SH_OUT": "shares_out"}  # $mm; shares mm


def _bloomberg_fill(q: pd.DataFrame, bbg: pd.DataFrame | None) -> pd.DataFrame:
    """Fill SEC gaps from Bloomberg v7 quarterlies, matched on calendar quarter; never overwrite.
    bbg_filled lists the columns filled on that row."""
    q["bbg_filled"] = ""
    if bbg is None or bbg.empty:
        return q
    b = bbg[bbg["field"].isin(BBG_QUARTERLY)].assign(
        ticker=lambda x: x["security"].str.split().str[0],
        qtr=lambda x: pd.to_datetime(x["date"]).dt.to_period("Q"))
    b = (b.sort_values("date").pivot_table(index=["ticker", "qtr"], columns="field",
                                           values="value", aggfunc="last")
         .rename(columns=BBG_QUARTERLY) * 1e6).reset_index()
    m = q[["ticker", "date"]].assign(qtr=q["date"].dt.to_period("Q")).merge(
        b, on=["ticker", "qtr"], how="left")
    for col in BBG_QUARTERLY.values():
        if col not in m:
            continue
        gap = q[col].isna() & m[col].notna().to_numpy()
        q.loc[gap, col] = m.loc[gap.to_numpy(), col].to_numpy()
        q.loc[gap, "bbg_filled"] += f"{col};"
    return q


def quarterly(nav: pd.DataFrame, facts: pd.DataFrame, day: pd.DataFrame, week: pd.DataFrame,
              book: pd.DataFrame, bbg: pd.DataFrame | None = None) -> pd.DataFrame:
    q = nav.assign(date=pd.to_datetime(nav["date"])).rename(columns={"nav": "nav_per_share"})
    dur = _pick(_quarterly(facts[facts["unit"].isin(["USD", "USD/shares"])]), DURATION, "end")
    inst = facts[facts["start"].isna()].assign(end=lambda x: pd.to_datetime(x["end"]))
    q = q.merge(dur.rename(columns={"end": "date"}), on=["ticker", "date"], how="left")
    q = q.merge(_pick(inst, INSTANT, "end").rename(columns={"end": "date"}),
                on=["ticker", "date"], how="left")
    q["date"] = q["date"].astype("datetime64[ns]")
    q = _sec_fill(q)
    q = _bloomberg_fill(q, bbg)
    q["non_debt_liabilities"] = q["liabilities"] - q["debt"]
    q["asset_coverage"] = (q["assets"] - q["non_debt_liabilities"]) / q["debt"].where(q["debt"] > 0)
    q["date"] = q["date"].astype("datetime64[ns]")

    def last(frame: pd.DataFrame, col: tuple[str, str, list[str]]) -> pd.DataFrame:
        right = frame.dropna(subset=[col[0]])[["ticker", col[1], *col[2]]].rename(
            columns={col[1]: "date"})
        right["date"] = right["date"].astype("datetime64[ns]")
        return pd.merge_asof(q[["ticker", "date"]].sort_values("date"), right.sort_values("date"),
                             on="date", by="ticker", direction="backward",
                             tolerance=pd.Timedelta(days=10))
    px = last(day, ("price", "date", ["price", "mktcap_usd"]))
    wk = last(week, ("ret_week", "week", ["iv3m_100", "iv3m_90", "iv3m_80", "iv1m_put25d",
                                         "rv3m", "div_yield_12m", "cds5y_bp"]))
    q = q.merge(px, on=["ticker", "date"], how="left").merge(wk, on=["ticker", "date"], how="left")
    q["p_nav"] = q["price"] / q["nav_per_share"]
    agg = book.groupby(["ticker", "period"]).agg(
        loans=("borrower_key", "size"), book_principal=("principal", "sum"),
        book_value=("fair_value", "sum"), new_non_accruals=("first_na", "sum"),
        na_principal=("principal", lambda s: s[book.loc[s.index, "non_accrual"]].sum()),
        loans_below70=("mark", lambda s: (s < 0.7).sum())).reset_index()
    agg["book_mark"] = agg["book_value"] / agg["book_principal"]
    agg["na_share"] = agg["na_principal"] / agg["book_principal"]
    agg["date"] = pd.to_datetime(agg["period"]).astype("datetime64[ns]")
    q = q.merge(agg.drop(columns="period"), on=["ticker", "date"], how="left")
    return q.sort_values(["ticker", "date"]).reset_index(drop=True)


DEADLINE_DAYS = {"10-Q": 45, "10-K": 90}   # latest SEC deadlines (non-accelerated filers)


def filing_dates(q: pd.DataFrame, filings: pd.DataFrame) -> pd.DataFrame:
    """Date each fund-quarter at the filing that first made it public (change log 2026-11-25).

    The nav snapshot's `filed` is the earliest filing in the facts we hold that reports the date.
    For early quarters that is a comparison column a year later. Order of preference:
    the 10-Q/10-K schedule filing for the period (`filings`: ticker, period, form, filed); else
    the snapshot date capped at the SEC's latest deadline (45 days after a quarter, 90 after the
    fiscal year end, which is read off the fund's own 10-K schedules, December by default).
    """
    f = filings.assign(filed=pd.to_datetime(filings["filed"]),
                       date=pd.to_datetime(filings["period"]).astype("datetime64[ns]"))
    f = f[f["form"].str.match(r"^10-[QK]")]
    sched = f.groupby(["ticker", "date"])["filed"].min().rename("filed_sched").reset_index()
    k = f[f["form"].str.startswith("10-K")]
    fye = k.groupby("ticker")["date"].agg(lambda s: int(s.dt.month.mode().iloc[0]))
    q = q.merge(sched, on=["ticker", "date"], how="left")
    year_end = q["date"].dt.month == q["ticker"].map(fye).fillna(12).astype(int)
    cap = q["date"] + pd.to_timedelta(np.where(year_end, DEADLINE_DAYS["10-K"],
                                               DEADLINE_DAYS["10-Q"]), unit="D")
    raw = pd.to_datetime(q["filed"])
    src = np.select([q["filed_sched"].notna(), raw.notna() & (raw <= cap), raw.notna()],
                    ["schedule", "xbrl", "deadline"], None)
    best = q["filed_sched"].where(q["filed_sched"].notna(), raw.where(raw <= cap, cap))
    best = best.where(raw.notna() | q["filed_sched"].notna())
    q["filed"] = best.dt.strftime("%Y-%m-%d").where(best.notna(), None)
    q["filed_source"] = src
    return q.drop(columns="filed_sched")
