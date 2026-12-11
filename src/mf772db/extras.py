"""Bloomberg v9 additions joined onto existing panels (2026-11-21).

fund_quarter: agency grades as of each quarter-end (Bloomberg as-of override, so no look-ahead),
  regular and special dividends by ex-date, and Bloomberg's cash and borrowings.
fund_week: short interest, taken as of 14 days after its settlement date (exchanges publish it
  about two weeks later), so a week never sees a figure before it was public.
market_daily: IG and HY bond OAS and total-return indices, CDX IG and HY, MOVE, LSTA loan index.
bank_week: 5-year CDS for the banks v3/v4 lacked (v9 lookup); it only fills empty weeks.
Grades use the v5 scale: AAA (Aaa) = 1 ... D = 22, BBB- (Baa3) = 10.
"""
from __future__ import annotations

import pandas as pd

SHORT_LAG = pd.Timedelta(days=14)
RATING_COLS = {("equity", "RTG_SP_LT_LC_ISSUER_CREDIT"): "rtg_sp_issuer",
               ("equity", "RTG_MDY_ISSUER"): "rtg_mdy_issuer",
               ("equity", "RTG_MDY_SEN_UNSECURED_DEBT"): "rtg_mdy_senior_unsecured",
               ("equity", "RTG_FITCH_LT_ISSUER_DEFAULT"): "rtg_fitch_issuer",
               ("note", "RTG_SP"): "rtg_sp_note", ("note", "RTG_MOODY"): "rtg_mdy_note",
               ("note", "RTG_FITCH"): "rtg_fitch_note"}
AGENCY = {"sp": ("rtg_sp_issuer", "rtg_sp_note"),
          "mdy": ("rtg_mdy_issuer", "rtg_mdy_senior_unsecured", "rtg_mdy_note"),
          "fitch": ("rtg_fitch_issuer", "rtg_fitch_note")}
QUARTER_COLS = {"BS_CASH_NEAR_CASH_ITEM": "bbg_cash_musd", "BS_ST_BORROW": "bbg_st_borrow_musd",
                "BS_LT_BORROW": "bbg_lt_borrow_musd"}
CREDIT_COLS = {"LUACOAS Index": "ig_oas_pct", "LF98OAS Index": "hy_oas_pct",
               "LUACTRUU Index": "ig_tr_index", "LF98TRUU Index": "hy_tr_index",
               "CDX IG CDSI GEN 5Y Corp": "cdx_ig_5y_bp",
               "CDX HY CDSI GEN 5Y SPRD Corp": "cdx_hy_5y_bp",
               "CDX HY CDSI GEN 5Y PRC Corp": "cdx_hy_5y_price", "MOVE Index": "move_index",
               "SPBDAL Index": "lsta_ll_index"}


def _friday(d: pd.Series) -> pd.Series:
    d = pd.to_datetime(d)
    return d + pd.to_timedelta((4 - d.dt.weekday) % 7, unit="D")


def fund_quarter(fq: pd.DataFrame, ratings: pd.DataFrame | None, dividends: pd.DataFrame | None,
                 q2: pd.DataFrame | None) -> pd.DataFrame:
    out = fq.copy()
    out["date"] = pd.to_datetime(out["date"])
    if ratings is not None:
        r = ratings.assign(col=[RATING_COLS.get((a, f)) for a, f in
                                zip(ratings["route"], ratings["field"], strict=True)],
                           date=pd.to_datetime(ratings["asof"]))
        r = r.dropna(subset=["col"])
        num = r.pivot_table(index=["fund", "date"], columns="col", values="grade_num",
                            aggfunc="first")
        num.columns = [f"{c}_num" for c in num.columns]
        for agency, cols in AGENCY.items():  # issuer grade first, else the note's grade
            have = [f"{c}_num" for c in cols if f"{c}_num" in num.columns]
            num[f"rtg_{agency}_best_num"] = num[have].bfill(axis=1).iloc[:, 0] if have else None
        best = [f"rtg_{a}_best_num" for a in AGENCY]
        num["rtg_median_num"] = num[best].median(axis=1)
        num["rtg_agencies"] = num[best].notna().sum(axis=1)
        num = num.reset_index().rename(columns={"fund": "ticker"})
        out = out.merge(num, on=["ticker", "date"], how="left")
    if dividends is not None:
        d = dividends.dropna(subset=["ex_date", "amount"])
        d = d[d["type"].isin(["Regular Cash", "Special Cash"])].copy()
        d["date"] = pd.to_datetime(d["ex_date"]).dt.to_period("Q").dt.end_time.dt.normalize()
        d["col"] = d["type"].map({"Regular Cash": "dps_regular_bbg",
                                  "Special Cash": "dps_special_bbg"})
        d = d.pivot_table(index=["fund", "date"], columns="col", values="amount", aggfunc="sum")
        d = d.reset_index().rename(columns={"fund": "ticker"})
        out = out.merge(d, on=["ticker", "date"], how="left")
        listed = out["ticker"].isin(set(dividends["fund"]))  # no special row: none paid
        if "dps_special_bbg" in out:
            window = (out["date"] >= "2021-03-31") & (out["date"] <= "2026-09-30")
            out.loc[listed & window & out["dps_special_bbg"].isna(), "dps_special_bbg"] = 0.0
    if q2 is not None:
        q = q2[q2["field"].isin(QUARTER_COLS)].assign(
            ticker=q2["security"].str.split().str[0], date=pd.to_datetime(q2["date"]),
            col=q2["field"].map(QUARTER_COLS))
        q = q.pivot_table(index=["ticker", "date"], columns="col", values="value",
                          aggfunc="last").reset_index()
        out = out.merge(q, on=["ticker", "date"], how="left")
    return out


def fund_week(fw: pd.DataFrame, short: pd.DataFrame | None) -> pd.DataFrame:
    if short is None:
        return fw
    s = short.assign(ticker=short["security"].str.split().str[0],
                     settle=pd.to_datetime(short["date"]))
    s = s.pivot_table(index=["ticker", "settle"], columns="field", values="value").reset_index()
    s = s.rename(columns={"SHORT_INT": "short_interest_shares", "SHORT_INT_RATIO":
                          "short_interest_days"})
    s["public_from"] = (s["settle"] + SHORT_LAG).astype("datetime64[ns]")
    w = fw.assign(week=pd.to_datetime(fw["week"]).astype("datetime64[ns]"))
    s = s.rename(columns={"settle": "short_interest_settle"}).sort_values("public_from")
    w = pd.merge_asof(w.sort_values("week"), s, left_on="week", right_on="public_from",
                      by="ticker", direction="backward", tolerance=pd.Timedelta(days=45))
    return w.drop(columns="public_from").sort_values(["ticker", "week"]).reset_index(drop=True)


def market_daily(md: pd.DataFrame, credit: pd.DataFrame | None) -> pd.DataFrame:
    if credit is None:
        return md
    c = credit[credit["security"].isin(CREDIT_COLS)].assign(
        date=pd.to_datetime(credit["date"]), col="bbg_" + credit["security"].map(CREDIT_COLS))
    c = c.pivot_table(index="date", columns="col", values="value").reset_index()
    out = md.assign(date=pd.to_datetime(md["date"])).merge(c, on="date", how="left")  # no new days
    return out[out["date"] >= "2013-01-01"].sort_values("date").reset_index(drop=True)


def bank_week(bw: pd.DataFrame, cds: pd.DataFrame | None, ids: pd.DataFrame) -> pd.DataFrame:
    if cds is None:
        return bw
    c = cds.assign(ticker=cds["label"].str.split().str[1], week=_friday(cds["date"]))
    c["permno"] = c["ticker"].map(ids.drop_duplicates("ticker").set_index("ticker")["permno"])
    c = (c.dropna(subset=["permno"]).sort_values("date").groupby(["permno", "week"])["value"]
         .last().rename("cds_v9").reset_index())
    c["permno"] = c["permno"].astype(int)
    out = bw.merge(c.astype({"week": "datetime64[ns]"}), on=["permno", "week"], how="left")
    out["cds5y_source"] = out["cds5y_bp"].notna().map({True: "v3/v4", False: None})
    fill = out["cds5y_bp"].isna() & out["cds_v9"].notna()
    out.loc[fill, "cds5y_bp"] = out.loc[fill, "cds_v9"]
    out.loc[fill, "cds5y_source"] = "v9"
    return out.drop(columns="cds_v9")


# Bloomberg v10 (2026-11-21): cleanup of what v9 left empty.
INCOME_FIELDS = {"IS_INT_EXPENSES": "interest_expense", "IS_INTEREST_EXPENSE": "interest_expense",
                 "IS_TOT_INT_EXP": "interest_expense", "IS_NET_INVESTMENT_INCOME": "nii",
                 "NET_INVESTMENT_INCOME": "nii"}


def income_fill(fq: pd.DataFrame, income: pd.DataFrame | None) -> pd.DataFrame:
    """Fill interest expense and NII the SEC tags leave empty from Bloomberg quarterlies ($mm),
    matched on calendar quarter, first candidate field that has a value; never overwrite."""
    if income is None or income.empty:
        return fq
    b = income[income["field"].isin(INCOME_FIELDS)].assign(
        ticker=income["security"].str.split().str[0], col=income["field"].map(INCOME_FIELDS),
        rank=income["field"].map({f: i for i, f in enumerate(INCOME_FIELDS)}),
        qtr=pd.to_datetime(income["date"]).dt.to_period("Q"))
    b = b.sort_values("rank").drop_duplicates(["ticker", "qtr", "col"])
    b = b.pivot_table(index=["ticker", "qtr"], columns="col", values="value") * 1e6
    out = fq.copy()
    m = out[["ticker", "date"]].assign(qtr=pd.to_datetime(out["date"]).dt.to_period("Q")).merge(
        b.reset_index(), on=["ticker", "qtr"], how="left")
    for col in ("interest_expense", "nii"):
        if col not in m:
            continue
        gap = out[col].isna().to_numpy() & m[col].notna().to_numpy()
        out.loc[gap, col] = m.loc[gap, col].to_numpy()
        out.loc[gap, "bbg_filled"] += f"{col};"
    return out


def fund_cds(fw: pd.DataFrame, cds: pd.DataFrame | None) -> pd.DataFrame:
    """CDS of listed funds besides ARCC and OBDC (v10 lookup); fills empty weeks only. Added
    after the models, which are fitted on ARCC and OBDC alone."""
    out = fw.copy()
    out["cds5y_source"] = out["cds5y_bp"].notna().map({True: "v3/v5", False: None})
    if cds is None or cds.empty:
        return out
    c = cds[cds["security"].fillna("none") != "none"]  # funds with no CDS ticker
    c = c.assign(ticker=c["label"].str.split().str[1], week=_friday(c["date"]))
    c = (c.sort_values("date").groupby(["ticker", "week"])["value"].last().rename("cds_v10")
         .reset_index().astype({"week": "datetime64[ns]"}))
    out = out.merge(c, on=["ticker", "week"], how="left")
    fill = out["cds5y_bp"].isna() & out["cds_v10"].notna()
    out.loc[fill, "cds5y_bp"] = out.loc[fill, "cds_v10"]
    out.loc[fill, "cds5y_source"] = "v10"
    return out.drop(columns="cds_v10")


def cliffwater(md: pd.DataFrame, index: pd.DataFrame | None) -> pd.DataFrame:
    """Cliffwater Direct Lending Index level on its (monthly) dates, from whichever guessed
    ticker returned data."""
    if index is None or index.empty:
        return md
    first = index.groupby("security").size().sort_values(ascending=False).index[0]
    c = index[index["security"] == first].assign(date=pd.to_datetime(index["date"]))
    c = c.groupby("date")["value"].last().rename("bbg_cliffwater_dl_index").reset_index()
    return md.merge(c, on="date", how="left")
