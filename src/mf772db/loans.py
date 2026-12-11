"""Loan panels: every position (loan_position) and fund x borrower x quarter (loan_quarter).

Rules (the same as in the proposal):
- funded loan: principal > 0 and cost >= half of principal, minus 25 rows where value is tagged in
  thousands and cost in dollars (value / cost between 0.0005 and 0.002), and minus subtotal and
  joint-venture rows (src/mf772db/rollup.py, added 2026-11-20 after the proposal);
- a borrower-quarter sums a fund's tranches of one borrower (borrower_key, text match);
- marks above 1.5 are left out of loan_quarter (equity-like or mis-tagged) and counted;
- first non-accrual: the first quarter a fund flags any tranche of the borrower, after at least
  one earlier quarter in the panel.
Added here: lien class, maturity (XBRL tag, else the printed schedule, else a fill flagged as
such), sector (13 buckets from src/survival/sectors.py, with the label and where it came from),
and exit (the borrower is gone from the fund's next filing).
"""
from __future__ import annotations

import re

import numpy as np
import pandas as pd

from src.survival.sectors import sector_of

from . import borrower
from .rollup import rollup

LIENS = [("structured", r"collat\w*\s+loan obligation|\bclo\b"),  # CLO tranches (ASIF)
         ("second lien", r"second lien|2nd lien|second-lien"),
         ("unitranche", r"unitranche|one stop"),
         ("subordinated", r"subordinat|mezzanine|junior"),
         ("first lien", r"first lien|1st lien|first-lien|senior secured"),
         ("unsecured", r"unsecured|senior notes?\b|bonds?\b"),
         # "interest" alone means an LP/LLC interest, but not "Interest Rate" (Trinity's names)
         ("equity", r"common|preferred|warrant|equity|membership|units|shares"
                    r"|interests?\b(?!\s*rate)")]
DEBT = {"first lien", "second lien", "unitranche", "subordinated", "unsecured", "structured",
        "other"}
# A fund's own statement of its lien, used only where the schedule names none (2026-11-20).
# Main Street 10-K for 2025, portfolio table: "% of debt investments at cost secured by first
# priority lien 99.4 %" (LMM) and "99.9 %" (Private Loan); its schedule says only "Secured Debt".
FUND_LIEN = {"MAIN": (r"secured debt", "first lien",
                      "fund 10-K (99.4% LMM, 99.9% private loan debt first priority lien)")}


def _lien_fill(pos: pd.DataFrame) -> pd.DataFrame:
    """Rows the name, heading and type column leave as "other": first the same position's lien
    in the fund's other quarters (a tranche keeps its lien), then a fund's own 10-K statement."""
    known = pos.loc[pos["lien"].ne("other") & pos["lien"].isin(DEBT), ["ticker", "identifier",
                                                                       "period", "lien"]]
    known = known.assign(p=pd.to_datetime(known["period"])).sort_values("p")
    todo = pos["lien"].eq("other")
    if todo.any() and len(known):
        want = (pos.loc[todo, ["ticker", "identifier", "period"]].reset_index()
                .assign(p=lambda d: pd.to_datetime(d["period"])).sort_values("p"))
        near = pd.merge_asof(want, known[["ticker", "identifier", "p", "lien"]], on="p",
                             by=["ticker", "identifier"], direction="nearest")
        near = near.dropna(subset=["lien"]).set_index("index")["lien"]
        pos.loc[near.index, "lien"] = near
        pos.loc[near.index, "lien_source"] = "same position, other quarter"
    for ticker, (pattern, cls, source) in FUND_LIEN.items():
        take = (pos["lien"].eq("other") & pos["ticker"].eq(ticker)
                & pos["identifier"].str.contains(pattern, case=False, regex=True))
        pos.loc[take, "lien"], pos.loc[take, "lien_source"] = cls, source
    return pos


def lien(identifier: str) -> str:
    text = identifier.lower()
    for name, pattern in LIENS:
        if re.search(pattern, text):
            return name
    return "other"


def _maturity(text: pd.Series) -> pd.Series:
    full = pd.to_datetime(text.where(text.str.len() == 10), errors="coerce", format="%Y-%m-%d")
    month = pd.to_datetime(text.where(text.str.len() == 7), errors="coerce", format="%Y-%m")
    return full.fillna(month + pd.offsets.MonthEnd(0))


NAME_DATE = re.compile(r"(?:Maturity|Due)\s+Date:?\s+([A-Z][a-z]+\.?\s+\d{1,2},\s+\d{4}"
                       r"|\d{1,2}/\d{1,2}/\d{4})")


def _name_maturity(identifier: pd.Series) -> pd.Series:
    """Maturity written into the position name ("... Maturity Date September 1, 2026 ..."),
    as Trinity Capital does: its schedule has no maturity column and XBRL has no tag."""
    uniq = pd.Series(identifier.dropna().unique())
    found = uniq.str.replace("\xa0", " ").str.extract(NAME_DATE)[0]
    parsed = pd.to_datetime(found.str.replace(".", "", regex=False), errors="coerce",
                            format="mixed")
    return identifier.map(dict(zip(uniq, parsed, strict=True)))


def _sector(frame: pd.DataFrame) -> pd.DataFrame:
    """Keyword buckets from industry labels only. MFIC, ADS and CCAP put the legal name in the
    industry column, so it is skipped there (audit 2026-11-25) and the text before the company in
    the position name comes first. The position name itself is the last resort (_sector_rest)."""
    order = [("industry_prefix", "position name before the company"),
             ("industry_column", "industry column"), ("sector_heading", "schedule heading"),
             ("description", "business description")]
    sector = pd.Series(None, index=frame.index, dtype=object)
    label = pd.Series(None, index=frame.index, dtype=object)
    source = pd.Series(None, index=frame.index, dtype=object)
    for column, name in order:
        if column not in frame:
            continue
        values = frame[column]
        if column == "industry_column":  # the legal name in these funds, not an industry
            values = values.mask(frame["ticker"].isin(borrower.LEGAL_TAG))
        uniq = pd.Series(values.dropna().unique())
        mapping = dict(zip(uniq, uniq.map(sector_of), strict=True))
        hit = values.map(mapping)
        take = sector.isna() & hit.notna()
        sector[take], label[take], source[take] = hit[take], values[take], name
    return frame.assign(sector=sector, sector_label=label, sector_source=source)


def _sector_rest(frame: pd.DataFrame) -> pd.DataFrame:
    """Rows no label placed: the position name with the company taken out, since a keyword in a
    company name ("Purchasing Power", "Winona Foods") says nothing about the industry."""
    todo = frame["sector"].isna()
    rest = [i.replace(n, " ") if n else i for i, n in
            zip(frame.loc[todo, "identifier"].fillna(""), frame.loc[todo, "borrower_name"],
                strict=True)]
    hit = pd.Series([sector_of(r) for r in rest], index=frame.index[todo], dtype=object)
    found = hit.dropna().index
    frame.loc[found, "sector"] = hit[found]
    frame.loc[found, "sector_label"] = frame.loc[found, "identifier"]
    frame.loc[found, "sector_source"] = "position name"
    return frame


def positions(pos: pd.DataFrame, text: pd.DataFrame | None,
              axes: pd.DataFrame | None = None) -> pd.DataFrame:
    pos = pos.copy()
    for c in ("fair_value", "cost", "principal", "spread", "rate", "pik_rate", "floor", "unfunded"):
        pos[c] = pd.to_numeric(pos[c], errors="coerce")
    names = pd.Series(pos["identifier"].unique())
    pos["lien"] = pos["identifier"].map(dict(zip(names, names.map(lien), strict=True)))
    funded = (pos["principal"] > 0) & (pos["cost"] >= 0.5 * pos["principal"])
    slip = (pos["fair_value"] > 0) & (pos["fair_value"] / pos["cost"]).between(0.0005, 0.002)
    pos["rollup"] = rollup(pos, axes)  # subtotal and joint-venture rows are not positions
    pos["funded"] = funded & ~slip & pos["rollup"].eq("")
    pos["unit_slip"] = slip
    pos["pik"] = pos["pik_rate"].fillna(0) > 0
    pos["lien_source"] = np.where(pos["lien"] != "other", "position name", "none")
    pos["mark"] = pos["fair_value"] / pos["principal"].where(pos["principal"] > 0)
    pos["maturity_xbrl"] = _maturity(pos["maturity"].fillna(""))
    if text is not None:
        text = text.drop_duplicates(["accession", "identifier"])
        pos = pos.merge(text.drop(columns=["ticker", "context"]), on=["accession", "identifier"],
                        how="left", validate="one_to_one")
        pos["maturity_html"] = pd.to_datetime(pos["maturity_html"])
        for column, name in (("lien_heading", "schedule heading"), ("type_column", "type column")):
            if column not in pos:
                continue
            uniq = pd.Series(pos[column].dropna().unique())
            alt = pos[column].map(dict(zip(uniq, uniq.map(lien), strict=True)))
            take = (pos["lien"] == "other") & alt.isin(DEBT - {"other"})  # debt classes only
            pos.loc[take, "lien"], pos.loc[take, "lien_source"] = alt[take], name
    else:
        pos["maturity_html"] = pd.NaT
    pos = _lien_fill(pos)
    pos["maturity_name"] = _name_maturity(pos["identifier"])
    pos["maturity_date"] = (pos["maturity_xbrl"].fillna(pos["maturity_html"])
                            .fillna(pos["maturity_name"]))
    pos["maturity_source"] = np.select(
        [pos["maturity_xbrl"].notna(), pos["maturity_html"].notna(), pos["maturity_name"].notna()],
        ["xbrl", "schedule", "position name"], "none")
    period = pd.to_datetime(pos["period"])
    pos["ttm_years"] = (pos["maturity_date"] - period).dt.days / 365.25
    pos = _fill_maturity(pos)
    pos["industry_prefix"] = borrower.prefixes(pos)
    pos = _sector(pos)
    pos = borrower.assign(pos)  # audit 2026-11-25: headings were read as names in 15 funds
    pos = _sector_rest(pos)
    return pos.drop(columns=["maturity"])


def _fill_maturity(pos: pd.DataFrame) -> pd.DataFrame:
    """Missing time to maturity for funded debt: the fund-quarter-lien median, else fund-quarter,
    else quarter-lien. Observed values are never changed; filled ones carry a flag."""
    debt = pos["funded"] & pos["lien"].isin(DEBT)
    seen = pos[debt & pos["ttm_years"].between(0, 15)]
    filled = pos["ttm_years"].where(pos["ttm_years"].between(-5, 30))
    for keys in (["ticker", "period", "lien"], ["ticker", "period"], ["period", "lien"]):
        med = seen.groupby(keys)["ttm_years"].median().rename("med")
        guess = pos[keys].merge(med, left_on=keys, right_index=True, how="left")["med"]
        filled = filled.fillna(guess.where(debt))
    pos["ttm_years_filled"] = filled.where(debt)
    pos["ttm_filled_flag"] = debt & pos["ttm_years"].isna() & filled.notna()
    return pos


def borrower_quarters(pos: pd.DataFrame) -> tuple[pd.DataFrame, int]:
    loans = pos[pos["funded"] & pos["borrower_key"].str.len().gt(0)].copy()  # short names kept
    loans["w_spread"] = loans["spread"] * loans["principal"]
    loans["w_ttm"] = loans["ttm_years_filled"] * loans["principal"]
    loans["w_has_spread"] = loans["principal"].where(loans["spread"].notna(), 0)
    loans["w_has_ttm"] = loans["principal"].where(loans["ttm_years_filled"].notna(), 0)
    top = loans.sort_values("principal", ascending=False).drop_duplicates(
        ["ticker", "borrower_key", "period"])[["ticker", "borrower_key", "period", "lien",
                                               "sector", "sector_source"]]
    keys = ["ticker", "manager", "traded", "borrower_key", "period"]
    panel = loans.groupby(keys).agg(
        fair_value=("fair_value", "sum"), principal=("principal", "sum"), cost=("cost", "sum"),
        tranches=("identifier", "size"), non_accrual=("non_accrual", "any"),
        pik=("pik", "any"), w_spread=("w_spread", "sum"), w_has_spread=("w_has_spread", "sum"),
        w_ttm=("w_ttm", "sum"), w_has_ttm=("w_has_ttm", "sum"),
        ttm_any_filled=("ttm_filled_flag", "any")).reset_index()
    panel["mark"] = panel["fair_value"] / panel["principal"]
    panel["spread"] = panel["w_spread"] / panel["w_has_spread"].where(panel["w_has_spread"] > 0)
    panel["ttm_years"] = panel["w_ttm"] / panel["w_has_ttm"].where(panel["w_has_ttm"] > 0)
    panel = panel.drop(columns=["w_spread", "w_has_spread", "w_ttm", "w_has_ttm"])
    panel = panel.merge(top, on=["ticker", "borrower_key", "period"], how="left",
                        validate="one_to_one").rename(columns={"lien": "lien_main"})
    dropped = int((panel["mark"] > 1.5).sum())
    panel = panel[panel["mark"] <= 1.5].sort_values(["ticker", "borrower_key", "period"])
    g = panel.groupby(["ticker", "borrower_key"])
    panel["q"] = g.cumcount()
    prior_na = g["non_accrual"].cummax().groupby([panel["ticker"], panel["borrower_key"]]).shift(
        fill_value=False)
    panel["first_na"] = panel["non_accrual"] & ~prior_na & (panel["q"] > 0)
    prior_pik = g["pik"].cummax().groupby([panel["ticker"], panel["borrower_key"]]).shift(
        fill_value=False)
    panel["first_pik"] = panel["pik"] & ~prior_pik & (panel["q"] > 0)
    return _exits(panel, pos), dropped


def _exits(panel: pd.DataFrame, pos: pd.DataFrame) -> pd.DataFrame:
    periods = pos[["ticker", "period"]].drop_duplicates().sort_values(["ticker", "period"])
    periods["next_period"] = periods.groupby("ticker")["period"].shift(-1)
    panel = panel.merge(periods, on=["ticker", "period"], how="left")
    later = panel[["ticker", "borrower_key", "period"]].rename(columns={"period": "next_period"})
    later["present_next"] = True
    panel = panel.merge(later, on=["ticker", "borrower_key", "next_period"], how="left")
    exit_next = (panel["next_period"].notna() & panel["present_next"].isna()).astype("boolean")
    panel["exit_next"] = exit_next.mask(panel["next_period"].isna())  # last filing: unknown
    return panel.drop(columns="present_next")
