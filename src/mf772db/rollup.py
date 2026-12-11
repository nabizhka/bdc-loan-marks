"""Rows in a fund's schedule that are not the fund's own positions (added 2026-11-20).

Three kinds, all kept in loan_position with a `rollup` label and taken out of `funded`:
- subtotal: a country, industry or borrower total tagged as if it were a position. Trinity and
  Crescent did this before mid-2025 (summed values ran at 4x and 2.5x total assets), and Kayne
  tags a borrower row ("Improving Acquisition LLC") beside its tranches. A row is a subtotal when
    (a) its name sits inside longer names in the same filing, the innermost of those rows add
        up to between 50% and 102% of its value (a total can miss a few rows, never exceed its
        parts), and it carries no loan terms (rate, spread, PIK rate or XBRL maturity) or
        matches its parts within 2%. When the longer names only add a tranche number
        ("X" beside "X 2"), the 2% match is required, plus either two or more parts or no loan
        terms of its own: Ares lists equal-sized tranche pairs with different rates, or
    (b) its name has the word "Total" and it carries no loan terms ("Debt Investments Total
        Marathon Health, LLC" at Hercules), or
    (d) a fund-specific rule in SUBTOTAL_PATTERNS: every real Trinity loan names its
        "Investment Date", and its top total carries a mis-tagged rate (0.914, its share of net
        assets), so Trinity debt rows without one are totals.
- duplicate: the same position twice in one filing, the name differing only in case or spacing,
  with the same value (New Mountain, mid-2025: "First lien - Funded" and "First Lien - Funded").
- jv: the loan book of a joint venture the fund owns a share of, printed in the fund's filing.
  Read from the tags first: a position whose every balance-sheet context also carries
  InvestmentCompanyNonconsolidatedSubsidiaryAxis (the venture as member, e.g. New Mountain's
  NMFCSeniorLoanProgramIIILLCMember, ARCC's SeniorDirectLendingProgramMember) belongs to the
  venture (scripts/pivot_sec_context_axes.py). Funds that don't tag it (Carlyle's Credit Funds,
  PennantPark's PSSL) are matched by a per-fund name pattern, listed below.
The check behind all three is summed funded value over total assets, in validate_mf772_db.py.
"""
from __future__ import annotations

import re

import numpy as np
import pandas as pd

TERMS = ["rate", "spread", "pik_rate", "maturity"]
JV_PATTERNS = {
    "CGBD": r"^Credit Fund",
    "PFLT": r"^Related Party PSSL|^First Lien Secured Debt Issuer Name",
}
SUBTOTAL_PATTERNS = {
    "TRIN": r"^Portfolio Company Debt Securities(?!.*Investment\s*Date)",
}
TOTAL = re.compile(r"\bTotal\b")


NUMBERED = re.compile(r"^[\s,]*\d+$")


def _subtotals(ids: list[str], value: np.ndarray, terms: np.ndarray) -> np.ndarray:
    joined = "\x00" + "\x00".join(ids) + "\x00"
    same = pd.Series(ids).value_counts().to_dict()
    flag = np.zeros(len(ids), dtype=bool)
    for i, name in enumerate(ids):
        if len(name) < 4:
            continue
        if TOTAL.search(name) and not terms[i]:
            flag[i] = True
            continue
        if joined.count(name) == same[name]:  # no longer name contains this one
            continue
        kids = [j for j, other in enumerate(ids) if len(other) > len(name) and name in other]
        leaves = [j for j in kids if not any(len(ids[k]) > len(ids[j]) and ids[j] in ids[k]
                                             for k in kids)]
        v, parts = abs(value[i]), np.nansum(value[leaves])
        if not v > 0 or not 0.5 * v <= parts <= 1.02 * v:
            continue
        close = abs(v - parts) <= 0.02 * v
        numbered = all(NUMBERED.match(ids[j].replace(name, "", 1)) for j in kids)
        # one equal-sized "X 2" beside a priced "X" is a second tranche (Ares), not a total
        flag[i] = (close and (len(leaves) >= 2 or not terms[i])) if numbered else (
            close or not terms[i])
    return flag


JV_AXIS = "InvestmentCompanyNonconsolidatedSubsidiaryAxis"


def _tagged_jv(pos: pd.DataFrame, axes: pd.DataFrame) -> pd.Series:
    """True where every context of the (accession, identifier) names a nonconsolidated venture."""
    flag = axes.assign(jv=axes["extra"].fillna("").str.contains(JV_AXIS, regex=False))
    every = flag.groupby(["accession", "identifier"])["jv"].all()
    key = pd.MultiIndex.from_frame(pos[["accession", "identifier"]])
    return pd.Series(every.reindex(key).fillna(False).to_numpy(dtype=bool), index=pos.index)


def rollup(pos: pd.DataFrame, axes: pd.DataFrame | None = None) -> pd.Series:
    """'subtotal', 'jv', 'duplicate' or '' for each row of the raw position frame."""
    out = pd.Series("", index=pos.index, dtype=object)
    if axes is not None:
        out[_tagged_jv(pos, axes)] = "jv"
    has_terms = pos[[c for c in TERMS if c in pos]].notna().any(axis=1).to_numpy()
    names = pos["identifier"].fillna("").str.replace("\xa0", " ").str.strip()
    value = pd.to_numeric(pos["fair_value"], errors="coerce").to_numpy(dtype=float)
    for _, idx in pos.groupby("accession", sort=True).indices.items():
        flag = _subtotals(names.iloc[idx].tolist(), value[idx], has_terms[idx])
        out.iloc[idx[flag & out.iloc[idx].eq("").to_numpy()]] = "subtotal"
    for ticker, pattern in SUBTOTAL_PATTERNS.items():
        hit = pos["ticker"].eq(ticker) & names.str.contains(pattern, regex=True)
        out[hit & out.eq("")] = "subtotal"
    for ticker, pattern in JV_PATTERNS.items():
        hit = pos["ticker"].eq(ticker) & names.str.contains(pattern, regex=True)
        out[hit & out.eq("")] = "jv"
    key = names.str.lower().str.replace(r"\s+", " ", regex=True)
    twin = pd.DataFrame({"a": pos["accession"], "k": key, "v": value}).duplicated(keep="first")
    out[twin & out.eq("")] = "duplicate"  # (accession, identifier) is unique, so case differs
    return out
