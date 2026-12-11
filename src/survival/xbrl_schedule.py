"""Parse a BDC schedule of investments out of an SEC XBRL instance or inline-XBRL document.

One row per position (a context on the InvestmentIdentifierAxis at the filing's balance-sheet
date). Numeric facts: fair value, cost, principal, spread, all-in rate, PIK rate, rate floor and
unfunded commitment. Text facts: maturity and acquisition date, under whichever element the filer
used. Non-accrual comes from XBRL footnotes: filers link each non-accrual position's facts to a
footnote reading "... on non-accrual status ...", through link:footnoteArc in an instance file or
ix:relationship in an inline document. Checked on 8 funds' Q3 2026 filings on 2026-11-19.

Rules: prior-period comparatives (instant != period) are dropped; a fact repeated in an inline
document is kept once; when one identifier sits in several contexts, the context with the most
facts wins. Rates are stored as filed (decimals, 0.0575 = 5.75%).
"""
from __future__ import annotations

import html
import re

import pandas as pd

NUMERIC = {
    "fair_value": "InvestmentOwnedAtFairValue", "cost": "InvestmentOwnedAtCost",
    "principal": "InvestmentOwnedBalancePrincipalAmount",
    "spread": "InvestmentBasisSpreadVariableRate", "rate": "InvestmentInterestRate",
    "pik_rate": "InvestmentInterestRatePaidInKind", "floor": "InvestmentInterestRateFloor",
    "unfunded": "InvestmentCompanyFinancialCommitmentToInvesteeFutureAmount",
}
TEXT = {
    "maturity": ("InvestmentMaturityDate", "InvestmentDueDate", "InvestmentsMaturityMonthAndYear"),
    "acquired": ("InvestmentAcquisitionDate", "InvestmentsOwnedAcquisitionDate"),
}
COLUMNS = ["identifier", *NUMERIC, *TEXT, "non_accrual"]
ELEMENT = {e: c for c, e in NUMERIC.items()} | {e: c for c, es in TEXT.items() for e in es}

CONTEXT = re.compile(
    r'<(?:xbrli:)?context\b[^>]*\bid="([^"]+)"[^>]*>(.*?)</(?:xbrli:)?context>', re.S)
INSTANT = re.compile(r"<(?:xbrli:)?instant>\s*([0-9-]+)\s*<")
TYPED = re.compile(r'dimension="[\w-]+:InvestmentIdentifierAxis"\s*>\s*<[^>]+>([^<]*)<', re.S)
EXPLICIT = re.compile(r'dimension="[\w-]+:InvestmentIdentifierAxis"\s*>\s*([^<\s]+)\s*<')
XML_FACT = re.compile(r'<([\w-]+):(\w+)\b([^>]*\bcontextRef="[^"]+"[^>]*)>([^<]*)</\1:\2>')
IX_FACT = re.compile(r"<ix:(nonFraction|nonNumeric)\b([^>]*)>(.*?)</ix:\1>", re.S)
ATTR = re.compile(r'([\w:-]+)="([^"]*)"')
NON_ACCRUAL = re.compile(r"non-?\s?accrual", re.I)


def _attrs(text: str) -> dict[str, str]:
    return dict(ATTR.findall(text))


def position_contexts(doc: str, period: str) -> dict[str, str]:
    """Context id -> investment identifier, for contexts at the balance-sheet date."""
    ids: dict[str, str] = {}
    for cid, body in CONTEXT.findall(doc):
        if "InvestmentIdentifierAxis" not in body:
            continue
        instant = INSTANT.search(body)
        member = (TYPED.search(body) or EXPLICIT.search(body)) if instant else None
        if member and instant.group(1) == period:
            ids[cid] = html.unescape(member.group(1)).strip()
    return ids


def _facts(doc: str, inline: bool) -> list[tuple[str, str, str, str]]:
    """(element local name, context id, fact id, value text) for the elements we keep."""
    out = []
    if inline:
        for _, raw, inner in IX_FACT.findall(doc):
            a = _attrs(raw)
            local = a.get("name", "").split(":")[-1]
            if local not in ELEMENT or "contextRef" not in a:
                continue
            value = html.unescape(re.sub(r"<[^>]+>", "", inner)).strip()
            if "scale" in a or a.get("sign") == "-":  # numeric: apply scale and sign
                digits = re.sub(r"[,\s$]", "", value)
                if not re.fullmatch(r"[0-9.]+", digits):
                    continue
                number = float(digits) * 10 ** int(a.get("scale", "0"))
                value = str(-number if a.get("sign") == "-" else number)
            out.append((local, a["contextRef"], a.get("id", ""), value))
    else:
        for _, local, raw, value in XML_FACT.findall(doc):
            if local in ELEMENT:
                a = _attrs(raw)
                out.append((local, a["contextRef"], a.get("id", ""), value.strip()))
    return out


def non_accrual_fact_ids(doc: str, inline: bool) -> set[str]:
    """Ids of facts linked to a footnote that mentions non-accrual."""
    linked: set[str] = set()
    if inline:
        footnotes = re.findall(r"<ix:footnote\b([^>]*)>(.*?)</ix:footnote>", doc, re.S)
        notes = {_attrs(raw).get("id") for raw, text in footnotes if NON_ACCRUAL.search(text)}
        for raw in re.findall(r"<ix:relationship\b([^>]*)/?>", doc):
            a = _attrs(raw)
            if notes & set(a.get("toRefs", "").split()):
                linked |= set(a.get("fromRefs", "").split())
        return linked
    locs = {a["xlink:label"]: a["xlink:href"].lstrip("#")
            for a in map(_attrs, re.findall(r"<link:loc\b([^>]*)/?>", doc)) if "xlink:href" in a}
    notes = {_attrs(raw).get("xlink:label") for raw, text in
             re.findall(r"<link:footnote\b([^>]*)>(.*?)</link:footnote>", doc, re.S)
             if NON_ACCRUAL.search(text)}
    for raw in re.findall(r"<link:footnoteArc\b([^>]*)/?>", doc):
        a = _attrs(raw)
        if a.get("xlink:to") in notes and a.get("xlink:from") in locs:
            linked.add(locs[a["xlink:from"]])
    return linked


def parse(doc: str, period: str, inline: bool = False) -> pd.DataFrame:
    ids = position_contexts(doc, period)
    flagged = non_accrual_fact_ids(doc, inline)
    rows: dict[str, dict] = {}
    for local, cid, fid, value in _facts(doc, inline):
        if cid not in ids:
            continue
        row = rows.setdefault(cid, {"identifier": ids[cid], "non_accrual": False})
        column = ELEMENT[local]
        if column in NUMERIC:
            try:
                row.setdefault(column, float(value.replace(",", "")))
            except ValueError:
                pass
        else:
            row.setdefault(column, value)
        if fid and fid in flagged:
            row["non_accrual"] = True
    frame = pd.DataFrame(list(rows.values()), columns=COLUMNS)
    frame["non_accrual"] = frame.groupby("identifier")["non_accrual"].transform("any")
    frame["n_facts"] = frame[list(NUMERIC)].notna().sum(axis=1)
    frame = frame.sort_values(["n_facts", "non_accrual"], ascending=False)
    return frame.drop_duplicates("identifier").drop(columns="n_facts").reset_index(drop=True)
