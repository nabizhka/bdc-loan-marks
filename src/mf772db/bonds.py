"""Bond panels: bond_week (benchmark corporates), fund_note_week (BDC notes), issuer_month (CRSP).

bond_week: TRACE weekly last clean price and yield, 2014-2025, for the fixed-coupon senior
unsecured bonds with Bloomberg terms (sample "benchmark"), plus the bonds of listed firms that
went bankrupt, with TRACE master-file terms (sample "defaulter", added 2026-11-20). Each
bond-week gets its CRSP permno (bond-CRSP link valid that week), its issuer's S&P rating as of
the latest half-year date on or before the week (v6; for defaulters and 2 unrated issuers, a
bond's own rating from v7 when that is in), and a spread over the GSW zero curve at its
remaining maturity. That spread mixes a yield to maturity with a zero yield, so it is a
screening measure; the curve fits use cash flows.

fund_note_week: the BDC notes in TRACE to 2025 and on Bloomberg (weekly) to Nov 2026. Bloomberg
lookups that resolve to another issuer (a CUSIP Bloomberg maps to a different company) are
dropped and counted. All weeks end on Friday.

issuer_month: CRSP common shares by month, 2012-2025, with the phase-1 default definition: the
firm's last month carries its delisting reason; narrow = bankruptcy (BKPY), broad adds INSC,
INSF, LP, FING, DELQ, EQRQ. young = delisted within 3 years of first listing (SPAC rule).
"""
from __future__ import annotations

import re

import numpy as np
import pandas as pd

from src.mf772db.market import gsw_zero

BROAD = {"BKPY", "INSC", "INSF", "LP", "FING", "DELQ", "EQRQ"}
FORMER = {"MFIC": "APOLLO", "OCSL": "FIFTHS", "TSLX": "TPGSPE", "BBDC": "TRIANG",
          "SLRC": "SOLARC"}  # earlier names of the same funds, letters only, first six
# non-traded funds (no CRSP name): the first six letters of their notes' issuer name
NONTRADED = {"ADS": "APOLLO", "ASIF": "ARESST", "BCRED": "BLACKS", "GCRED": "GOLUBC",
             "GSCR": "GOLDMA", "HLEND": "HPSCOR", "NHPIF": "NORTHH", "OCIC": "BLUEOW",
             "OSCF": "OAKTRE"}


def _letters(text: object) -> str:
    return re.sub(r"[^A-Z]", "", str(text).upper())[:6]


def _dedupe_weeks(t: pd.DataFrame) -> pd.DataFrame:
    """A week spanning New Year sits in both annual TRACE pulls: keep its last trade, add up
    trades and volume."""
    t = t.sort_values("last_trade_date")
    totals = t.groupby(["cusip", "week"])[["trades", "volume"]].transform("sum")
    t = t.assign(trades=totals["trades"], volume=totals["volume"])
    return t.drop_duplicates(["cusip", "week"], keep="last")


def _friday(d: pd.Series) -> pd.Series:
    d = pd.to_datetime(d)
    return d + pd.to_timedelta((4 - d.dt.weekday) % 7, unit="D")


def _permno(frame: pd.DataFrame, link: pd.DataFrame, date_col: str) -> pd.Series:
    lk = link.assign(cusip=link["cusip"].astype(str).str[:9],
                     start=pd.to_datetime(link["link_startdt"]),
                     end=pd.to_datetime(link["link_enddt"]).fillna(pd.Timestamp("2099-12-31")))
    m = frame[["cusip", date_col]].reset_index().merge(lk, on="cusip", how="inner")
    m = m[(m[date_col] >= m["start"]) & (m[date_col] <= m["end"])]
    m = m.sort_values("start").drop_duplicates("index", keep="last").set_index("index")
    return m["permno"].reindex(frame.index)


def _bloomberg_terms(terms: pd.DataFrame) -> pd.DataFrame:
    k = terms.assign(cusip=terms["cusip"].str[:9]).drop_duplicates("cusip")
    k = k[["cusip", "CPN", "CPN_FREQ", "DAY_CNT_DES", "MATURITY", "ISSUE_DT", "CALLABLE",
           "AMT_ISSUED", "ISSUER", "BOND_TO_EQY_TICKER", "INDUSTRY_SECTOR", "CALLED",
           "CALLED_DT"]].rename(columns=str.lower)
    for c in ("cpn", "cpn_freq", "amt_issued"):
        k[c] = pd.to_numeric(k[c], errors="coerce")
    for c in ("maturity", "issue_dt", "called_dt"):
        k[c] = pd.to_datetime(k[c], format="%m/%d/%Y", errors="coerce")
    return k.assign(seniority="senior unsecured")


def _trace_terms(master: pd.DataFrame) -> pd.DataFrame:
    """TRACE master-file terms in the Bloomberg columns. Fields the master file lacks (coupon
    frequency, day count, issue date, size, sector, calls) stay empty rather than guessed."""
    m = master[master["keep"]]
    return pd.DataFrame({"cusip": m["cusip_id"], "cpn": pd.to_numeric(m["cpn_rt"]),
                         "maturity": pd.to_datetime(m["mtrty_dt"]), "issuer": m["issuer_nm"],
                         "seniority": m["seniority"]})


def _weeks(trace: pd.DataFrame) -> pd.DataFrame:
    t = trace.rename(columns={"cusip_id": "cusip"}).copy()
    t["week"] = _friday(t["wk"])
    t["last_trade_date"] = pd.to_datetime(t["last_trade_date"])
    return _dedupe_weeks(t)


def bond_week(trace: pd.DataFrame, terms: pd.DataFrame, link: pd.DataFrame,
              ratings: pd.DataFrame, gsw: pd.DataFrame, defaulters: pd.DataFrame | None = None,
              master: pd.DataFrame | None = None,
              bond_ratings: pd.DataFrame | None = None,
              bench_2026: pd.DataFrame | None = None) -> pd.DataFrame:
    t = _weeks(trace[trace["group"] == "benchmark"]).merge(
        _bloomberg_terms(terms), on="cusip", how="left", validate="many_to_one")
    t["sample"] = "benchmark"
    if defaulters is not None and master is not None:
        d = _weeks(defaulters[~defaulters["cusip_id"].isin(t["cusip"])])
        d = d.merge(_trace_terms(master), on="cusip", how="inner", validate="many_to_one")
        t = pd.concat([t, d.assign(sample="defaulter")], ignore_index=True)
    if bench_2026 is not None:  # v7 Bench_2026: Bloomberg weekly prices, TRACE on WRDS ends 2025
        # TRACE's last 2025 week ends Friday 2 Jan 2026: where both have a bond-week, keep TRACE
        b = _bench_2026(bench_2026, terms)
        seen = pd.MultiIndex.from_frame(t[["cusip", "week"]].astype({"week": "datetime64[ns]"}))
        key = pd.MultiIndex.from_frame(b[["cusip", "week"]].astype({"week": "datetime64[ns]"}))
        t = pd.concat([t, b[~key.isin(seen)]], ignore_index=True)
    t["ttm_years"] = (t["maturity"] - t["last_trade_date"]).dt.days / 365.25
    t["gsw_zero_pct"] = gsw_zero(gsw, t["last_trade_date"], t["ttm_years"])
    t["spread_gsw_bp"] = (t["yield"] - t["gsw_zero_pct"]) * 100
    t["permno"] = _permno(t, link, "week")
    t["issuer_equity"] = t["bond_to_eqy_ticker"] + " Equity"
    t["week"] = t["week"].astype("datetime64[ns]")
    t = _rate(t.sort_values("week"), ratings, "equity", "issuer_equity")
    t["rating_source"] = np.where(t["sp_grade"].notna(), "issuer", None)
    if bond_ratings is not None:  # v7 Ratings_Fix: one bond's RTG_SP stands in for its issuer
        t = _bond_grades(t, bond_ratings)
    t["ig"] = t["sp_grade_num"] <= 10
    t = t.drop(columns=["group", "wk"], errors="ignore")
    return t.sort_values(["cusip", "week"]).reset_index(drop=True)


def _bench_2026(blocks: pd.DataFrame, terms: pd.DataFrame) -> pd.DataFrame:
    """Bloomberg weekly PX_LAST and YLD_YTM_MID for 2026, one bond per benchmark issuer, in the
    bond_week layout (sample "benchmark_2026"; no trade counts)."""
    b = blocks[blocks["field"].isin(["PX_LAST", "YLD_YTM_MID"])].copy()
    b["cusip"] = b["security"].str.split().str[0]
    b["date"] = pd.to_datetime(b["date"])
    b = b.pivot_table(index=["cusip", "date"], columns="field", values="value", aggfunc="last")
    b = b.rename(columns={"PX_LAST": "price", "YLD_YTM_MID": "yield"}).reset_index()
    b["week"], b["last_trade_date"] = _friday(b["date"]), b["date"]
    b = b.sort_values("date").drop_duplicates(["cusip", "week"], keep="last").drop(columns="date")
    b = b[b["week"] >= "2026-01-01"]
    return b.merge(_bloomberg_terms(terms), on="cusip", how="inner",
                   validate="many_to_one").assign(sample="benchmark_2026")


def _bond_grades(t: pd.DataFrame, bond_ratings: pd.DataFrame) -> pd.DataFrame:
    """Fill missing issuer grades from the bond-level grid. Its `bond` column reads
    "<issuer key>: <name>", the key being the issuer's equity security or "permno <n>"."""
    permno = t.groupby("cusip")["permno"].transform("first").astype("Int64").astype(str)
    t["issuer_key"] = t["issuer_equity"].fillna("permno " + permno).astype(object)
    br = bond_ratings.assign(issuer_key=bond_ratings["bond"].str.split(":").str[0].astype(object))
    left = t[["week", "issuer_key"]].reset_index().astype({"week": "datetime64[ns]"})
    by = _rate(left, br, "issuer_key", "issuer_key")
    by = by.set_index("index").reindex(t.index)
    take = t["sp_grade_num"].isna() & by["sp_grade_num"].notna()
    for c in ("rating_asof", "sp_grade", "sp_grade_num", "sp_watch"):
        t.loc[take, c] = by.loc[take, c]
    t.loc[take, "rating_source"] = "bond"
    return t.drop(columns="issuer_key")


def _rate(t: pd.DataFrame, ratings: pd.DataFrame, key: str, by: str) -> pd.DataFrame:
    """Latest half-year rating on or before each week (v6 grid layout)."""
    r = ratings[[key, "asof", "grade", "grade_num", "watch"]].rename(columns={
        key: by, "asof": "rating_asof", "grade": "sp_grade", "grade_num": "sp_grade_num",
        "watch": "sp_watch"})
    r["rating_asof"] = pd.to_datetime(r["rating_asof"]).astype("datetime64[ns]")
    return pd.merge_asof(t, r.dropna(subset=["rating_asof"]).sort_values("rating_asof"),
                         left_on="week", right_on="rating_asof", by=by, direction="backward")


def fund_note_week(trace: pd.DataFrame, link: pd.DataFrame, bdc: pd.DataFrame,
                   bbg_weekly: list[pd.DataFrame], terms: pd.DataFrame, retry: pd.DataFrame,
                   gsw: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    t = trace[trace["group"] == "bdc"].rename(columns={"cusip_id": "cusip"}).copy()
    t["week"] = _friday(t["wk"])
    t["last_trade_date"] = pd.to_datetime(t["last_trade_date"])
    t = _dedupe_weeks(t)
    t["permno"] = _permno(t, link, "week")
    names = bdc.drop_duplicates("permno").set_index("permno")
    t["ticker"] = t["permno"].map(names["ticker"])
    t = t.assign(source="trace", ytm=t["yield"], z_spread_bp=np.nan)[
        ["ticker", "cusip", "week", "price", "ytm", "z_spread_bp", "trades", "volume", "source"]]
    b = pd.concat(bbg_weekly, ignore_index=True)
    b = b.pivot_table(index=["label", "date"], columns="field", values="value").reset_index()
    parts = b["label"].str.split()
    b = pd.DataFrame({"ticker": parts.str[0], "cusip": parts.str[1], "week": _friday(b["date"]),
                      "price": b.get("PX_LAST"), "ytm": b.get("YLD_YTM_MID"),
                      "z_spread_bp": b.get("Z_SPRD_MID"), "source": "bloomberg"})
    info = pd.concat([terms[["fund", "CUSIP", "NAME", "CPN", "MATURITY"]],
                      retry[["fund", "CUSIP", "NAME", "CPN", "MATURITY"]]], ignore_index=True)
    info = info.dropna(subset=["NAME"]).drop_duplicates("CUSIP", keep="last")
    issuer = names.drop_duplicates("ticker").set_index("ticker")["issuernm"]
    info["name_ok"] = [_letters(n) in (_letters(issuer.get(f, "")), FORMER.get(f), NONTRADED.get(f))
                       for n, f in zip(info["NAME"], info["fund"], strict=True)]
    wrong = sorted(info.loc[~info["name_ok"], "CUSIP"].astype(str))
    out = pd.concat([t, b], ignore_index=True)
    out = out[~out["cusip"].isin(wrong)]
    # TRACE weeks outside a permno link have no ticker: take it from the bond's other rows,
    # then from the Bloomberg term lists, then from any other bond with the same CUSIP-6
    fund = info.dropna(subset=["fund"]).set_index("CUSIP")["fund"]
    out["ticker"] = (out["ticker"].fillna(out.groupby("cusip")["ticker"].transform("first"))
                     .fillna(out["cusip"].map(fund)))
    six = (out.dropna(subset=["ticker"]).assign(c6=lambda x: x["cusip"].str[:6])
           .groupby("c6")["ticker"].agg(lambda s: s.mode().iloc[0]))
    out["ticker"] = out["ticker"].fillna(out["cusip"].str[:6].map(six))
    out = out.merge(info.rename(columns={"CUSIP": "cusip", "NAME": "bbg_name", "CPN": "cpn",
                                         "MATURITY": "maturity"})
                    [["cusip", "bbg_name", "cpn", "maturity"]], on="cusip", how="left")
    out["cpn"] = pd.to_numeric(out["cpn"], errors="coerce")
    out["maturity"] = pd.to_datetime(out["maturity"], format="mixed", errors="coerce")
    ttm = (out["maturity"] - out["week"]).dt.days / 365.25
    out["ttm_years"] = ttm
    out["spread_gsw_bp"] = (out["ytm"] - gsw_zero(gsw, out["week"], ttm)) * 100
    return out.sort_values(["ticker", "cusip", "week", "source"]).reset_index(drop=True), wrong


def issuer_month(fm: pd.DataFrame, delists: pd.DataFrame, bench_permnos: set[int],
                 trace_permnos: set[int], sample_permnos: set[int] | None = None) -> pd.DataFrame:
    m = fm.assign(month_end=pd.to_datetime(fm["month_end"]), mktcap_usd=fm["mktcap"] * 1e3)
    m = m.sort_values(["permno", "month_end"])
    g = m.groupby("permno")
    m["is_last"] = g["month_end"].transform("max") == m["month_end"]
    reason = m["delreasontype"].where(m["is_last"] & m["delistingdt"].notna())
    m["default_narrow"] = reason.eq("BKPY")
    m["default_broad"] = reason.isin(BROAD)
    first = delists.drop_duplicates("permno").set_index("permno")["first_dt"]
    first = pd.to_datetime(first)
    dl = pd.to_datetime(m["delistingdt"])
    m["young_at_delist"] = (dl < m["permno"].map(first) + pd.DateOffset(years=3)) & reason.notna()
    m["spac_name"] = m["issuernm"].fillna("").str.contains("ACQUISITION", case=False) | (
        m["siccd"] == 6770)
    logr = np.log1p(m["ret"])
    m["ret_12m"] = np.expm1(logr.groupby(m["permno"]).transform(
        lambda s: s.rolling(12, min_periods=6).sum()))
    m["vol_12m"] = logr.groupby(m["permno"]).transform(
        lambda s: s.rolling(12, min_periods=6).std()) * np.sqrt(12)
    total = m.groupby("month_end")["mktcap_usd"].transform("sum")
    m["log_rel_size"] = np.log(m["mktcap_usd"] / total)
    m["benchmark_issuer"] = m["permno"].isin(bench_permnos)  # the 229 benchmark issuers
    m["trace_bond_issuer"] = m["permno"].isin(trace_permnos)  # any bond in the bond-CRSP link
    m["bond_sample_issuer"] = m["permno"].isin(sample_permnos or bench_permnos)  # in bond_week
    return m.drop(columns=["mktcap", "is_last"]).reset_index(drop=True)
