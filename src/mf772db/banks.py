"""bank_week: weekly bank returns (CRSP to 2025, Bloomberg 2026), 5-year CDS, and Y-9C exposure.

Returns compound daily total returns Monday to Friday. Bloomberg 2026 rows are matched to CRSP
permnos through the permno written into each block's label (v4) or the CRSP ticker (v5 PNFP).
CDS: v3 and v4 hold the same Bloomberg series for overlapping banks; v4 wins on a tie.
Exposure: FR Y-9C by RSSD, linked to CRSP permco with the WRDS bank link valid at the report date,
else the most recent earlier link (flagged). A report counts as public 45 days after quarter end
(the Y-9C filing deadline is 40 days, 45 for the fourth quarter); weeks take the latest public
report. From 2026-03-31 the report splits NDFI loans; loans to business credit intermediaries
(BHCKPV06) and unused commitments to them (BHCKPV13) are carried.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

SPLICE = pd.Timestamp("2026-01-01")
PUBLIC_LAG = pd.Timedelta(days=45)
ALIAS = {"BNY": "BK"}  # BNY moved its ticker from BK to BNY on 2026-05-21; same CRSP permno


def _friday(d: pd.Series) -> pd.Series:
    d = pd.to_datetime(d)
    return d + pd.to_timedelta((4 - d.dt.weekday) % 7, unit="D")


def daily(crsp: pd.DataFrame, bbg: pd.DataFrame, fix: pd.DataFrame,
          ids: pd.DataFrame) -> pd.DataFrame:
    c = crsp.assign(date=pd.to_datetime(crsp["date"]), mktcap_usd=crsp["mktcap"] * 1e3,
                    source="crsp")
    c = c[c["date"] < SPLICE][["permno", "date", "price", "ret", "mktcap_usd", "source"]]
    b = pd.concat([bbg[bbg["label"].fillna("").str.startswith("bank ")], fix], ignore_index=True)
    b["permno"] = pd.to_numeric(b["label"].str.extract(r"permno (\d+)")[0], errors="coerce")
    by_ticker = ids.drop_duplicates("ticker").set_index("ticker")["permno"]
    tick = b["label"].str.split().str[1].replace(ALIAS)
    b["permno"] = b["permno"].fillna(tick.map(by_ticker))
    b = b.dropna(subset=["permno"])
    b = b.pivot_table(index=["permno", "date"], columns="field", values="value").reset_index()
    b = pd.DataFrame({"permno": b["permno"].astype(int), "date": pd.to_datetime(b["date"]),
                      "price": b.get("PX_LAST"),
                      "ret": b.get("DAY_TO_DAY_TOT_RETURN_GROSS_DVDS") / 100,
                      "mktcap_usd": b.get("CUR_MKT_CAP") * 1e6, "source": "bloomberg"})
    out = pd.concat([c, b[b["date"] >= SPLICE]], ignore_index=True)
    out["price"] = out["price"].abs()
    return out.sort_values(["permno", "date"]).reset_index(drop=True)


def _cds(v3: pd.DataFrame, v4: pd.DataFrame, ids: pd.DataFrame) -> pd.DataFrame:
    both = pd.concat([v3.assign(v=3), v4.assign(v=4)], ignore_index=True)
    both = both[both["security"].str.endswith("US Equity")]
    both = both.sort_values("v").drop_duplicates(["security", "date"], keep="last")
    both["ticker"] = both["security"].str.split().str[0]
    both["permno"] = both["ticker"].map(ids.drop_duplicates("ticker").set_index("ticker")["permno"])
    both["week"] = _friday(both["date"])
    return (both.dropna(subset=["permno"]).sort_values("date")
            .groupby(["permno", "week"])["value"].last().rename("cds5y_bp").reset_index())


def _exposure(y9c: pd.DataFrame, split: pd.DataFrame, link: pd.DataFrame,
              permcos: pd.DataFrame) -> pd.DataFrame:
    y = y9c.assign(qdate=pd.to_datetime(y9c["qdate"]))
    s = split.assign(qdate=pd.to_datetime(split["qdate"]))[
        ["rssd", "qdate", "ndfi_business_credit", "unused_business_credit",
         "ndfi_private_equity", "unused_private_equity"]]
    y = y.merge(s, on=["rssd", "qdate"], how="left")
    lk = link.assign(dt_start=pd.to_datetime(link["dt_start"]),
                     dt_end=pd.to_datetime(link["dt_end"]))
    m = y.merge(lk[["rssd", "permco", "dt_start", "dt_end"]], on="rssd", how="inner")
    m = m[m["dt_start"] <= m["qdate"]]
    m["link_extended"] = m["qdate"] > m["dt_end"]
    m = m.sort_values(["link_extended", "dt_start"]).drop_duplicates(["rssd", "qdate"])
    m = m.merge(permcos, on="permco", how="inner")
    m["public_from"] = m["qdate"] + PUBLIC_LAG
    m["nbfi_to_tier1"] = m["nbfi_loans"] / m["tier1_capital"].where(m["tier1_capital"] > 0)
    keep = ["permno", "rssd", "qdate", "public_from", "nbfi_loans", "total_loans",
            "total_assets", "tier1_capital", "nbfi_to_tier1", "ndfi_business_credit",
            "unused_business_credit", "ndfi_private_equity", "unused_private_equity",
            "link_extended"]
    return m[keep].sort_values("public_from")


def weekly(day: pd.DataFrame, cds_v3: pd.DataFrame, cds_v4: pd.DataFrame, ids: pd.DataFrame,
           y9c: pd.DataFrame, split: pd.DataFrame, link: pd.DataFrame,
           crsp: pd.DataFrame) -> pd.DataFrame:
    d = day.assign(week=_friday(day["date"]), g=1 + day["ret"])
    w = d.groupby(["permno", "week"]).agg(ret_week=("g", "prod"), price=("price", "last"),
                                          mktcap_usd=("mktcap_usd", "last"),
                                          days=("date", "size"),
                                          source=("source", "last")).reset_index()
    w["ret_week"] -= 1
    w = w.merge(_cds(cds_v3, cds_v4, ids), on=["permno", "week"], how="left")
    permcos = crsp[["permno", "permco"]].drop_duplicates()
    ex = _exposure(y9c, split, link, permcos).drop_duplicates(["permno", "qdate"])
    w["week"] = w["week"].astype("datetime64[ns]")
    ex["public_from"] = ex["public_from"].astype("datetime64[ns]")
    w = pd.merge_asof(w.sort_values("week"), ex.rename(columns={"qdate": "y9c_qdate"}),
                      left_on="week", right_on="public_from", by="permno", direction="backward")
    w["ticker"] = w["permno"].map(ids.drop_duplicates("permno").set_index("permno")["ticker"])
    w["log_mktcap"] = np.log(w["mktcap_usd"])
    return w.sort_values(["permno", "week"]).reset_index(drop=True)
