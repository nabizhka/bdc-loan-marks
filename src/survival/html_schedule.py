"""Read industry and maturity for each BDC position from the HTML schedule of investments.

XBRL carries neither industry (no filer tags an industry axis or fact; checked on 8 funds,
2026-11-20) nor, for many funds, maturity. Both are columns or section headings of the printed
schedule. In an inline-XBRL filing every number in a schedule row is an `ix:nonFraction` whose
contextRef is the position's InvestmentIdentifierAxis context, so a row is joined to its position
exactly, through the context, with no name matching.

Per table: a header row naming "maturity" / "industry" / "acquisition" fixes column positions
(colspans counted), carried to later tables of the same filing when they repeat no header. A row
with no position context and a single text is a section heading; the last heading that maps to a
sector bucket is the row's heading industry. Maturity is the header column's cell, else the
latest date in the row (acquisition dates come before maturity).
"""
from __future__ import annotations

import calendar
import datetime as dt
import re

import lxml.html

from src.survival.xbrl_schedule import position_contexts

MONTHS = {m.lower(): i for i, m in enumerate(calendar.month_abbr) if m}
DATE_PATTERNS = [
    (re.compile(r"\b(\d{1,2})/(\d{1,2})/(\d{2,4})\b"), "mdy"),
    (re.compile(r"\b(\d{4})-(\d{2})-(\d{2})\b"), "ymd"),
    (re.compile(r"\b([A-Za-z]{3})[a-z]*\.?\s+(\d{1,2}),?\s+(\d{4})\b"), "Mdy"),
    (re.compile(r"\b([A-Za-z]{3})[a-z]*\.?\s*[-' ]\s*(\d{2,4})\b"), "My"),
    (re.compile(r"\b(\d{1,2})/(\d{4})\b"), "my"),
    (re.compile(r"(?<![\d/])(\d{1,2})/(\d{2})(?![\d/])"), "my"),  # MM/YY (Barings, KFIT)
]
HEADER_KEYS = {"maturity": ("maturity", "due date", "expiration"),
               "industry": ("industry", "sector"), "acquisition": ("acquisition", "acquired"),
               "description": ("business description", "description of business"),
               "type": ("investment type", "type of investment", "asset type", "security type",
                        "instrument")}
LIEN_HEADING = re.compile(r"(first|second|1st|2nd)[ -]lien|unitranche|senior secured|"
                          r"subordinated|mezzanine|unsecured|junior", re.I)
NOT_HEADING = re.compile(r"^(total|subtotal|net |cash|\(|\$|see |non-?control|control|affiliate|"
                         r"first lien|second lien|senior|subordinated|unsecured|equity|preferred|"
                         r"common|warrants?|united states|canada|europe|investments?|part i|"
                         r"financial information|financial statements|consolidated|schedule|"
                         r"notes? to|item \d)", re.I)


def _year(text: str) -> int:
    y = int(text)
    return y + 2000 if y < 100 else y


def parse_dates(text: str) -> list[dt.date]:
    """Every date-like token in a cell; month-only dates become the month's last day."""
    out = []
    for pattern, kind in DATE_PATTERNS:
        for m in pattern.finditer(text):
            try:
                if kind == "mdy":
                    out.append(dt.date(_year(m[3]), int(m[1]), int(m[2])))
                elif kind == "ymd":
                    out.append(dt.date(int(m[1]), int(m[2]), int(m[3])))
                elif kind == "Mdy" and m[1].lower() in MONTHS:
                    out.append(dt.date(int(m[3]), MONTHS[m[1].lower()], int(m[2])))
                elif kind in ("My", "my"):
                    month = MONTHS.get(m[1].lower()) if kind == "My" else int(m[1])
                    year = _year(m[2])
                    if month and 1 <= month <= 12 and 1990 <= year <= 2075:
                        out.append(dt.date(year, month, calendar.monthrange(year, month)[1]))
            except ValueError:
                continue
    return [d for d in out if 1990 <= d.year <= 2075]


def _cells(tr: lxml.html.HtmlElement) -> list[tuple[int, int, str, set[str]]]:
    cells, start = [], 0
    for td in tr:
        if not isinstance(td.tag, str) or td.tag not in ("td", "th"):
            continue
        try:
            span = max(1, int(td.get("colspan", "1") or 1))
        except ValueError:
            span = 1
        text = " ".join(td.text_content().split())
        refs = {el.get("contextref") for el in td.iter() if el.get("contextref")}
        cells.append((start, start + span, text, refs))
        start += span
    return cells


def _header(cells: list[tuple[int, int, str, set[str]]]) -> dict[str, tuple[int, int]]:
    found = {}
    for lo, hi, text, _ in cells:
        low = text.lower()
        for key, words in HEADER_KEYS.items():
            if key not in found and any(w in low for w in words) and len(low) < 60:
                found[key] = (lo, hi)
        if "type" not in found and re.fullmatch(r"investments?(\s*\(\w+\))*", low.strip()):
            found["type"] = (lo, hi)
    return found if "maturity" in found or "industry" in found else {}
    # "type" alone never makes a header row; it rides along with maturity or industry


def _at(cells: list[tuple[int, int, str, set[str]]], span: tuple[int, int]) -> str:
    texts = [t for lo, hi, t, _ in cells if lo < span[1] and hi > span[0] and t]
    return " ".join(texts)


def parse(doc: bytes, period: str, sector_of) -> list[dict]:
    """One dict per position row: identifier, maturity, industry text, heading, raw maturity."""
    text = doc.decode("utf-8", "replace")
    ids = position_contexts(text, period)
    if not ids:
        return []
    root = lxml.html.fromstring(doc)
    rows: dict[str, dict] = {}  # first occurrence per context: the schedule precedes the
    # affiliate roll-forward tables, which reuse the same position contexts
    schedule_header: dict[str, tuple[int, int]] = {}
    heading = sector_heading = lien_heading = None
    in_schedule = False  # set once a position row is seen; earlier headings are not industries
    for table in root.iter("table"):
        header = schedule_header if in_schedule else {}
        carried = described = None  # a company row's text never crosses a table boundary
        for tr in table.iter("tr"):
            cells = _cells(tr)
            if not cells:
                continue
            refs = {r for *_, rs in cells for r in rs} & ids.keys()
            if not refs:
                new = _header(cells)
                if new:
                    header = new
                    if not in_schedule:
                        heading = sector_heading = lien_heading = None
                    continue
                if "industry" in header:  # a company row printing the industry for its tranches
                    company_industry = _at(cells, header["industry"])
                    if company_industry and not re.search(r"\d", company_industry):
                        carried = company_industry
                if "description" in header:
                    described = _at(cells, header["description"]) or described
                texts = {t for *_, t, _ in cells if t}
                if len(texts) == 1 and LIEN_HEADING.search(next(iter(texts))) \
                        and len(next(iter(texts))) <= 60:
                    lien_heading = next(iter(texts))
                    continue
                if len(texts) == 1:
                    only = texts.pop()
                    if 3 <= len(only) <= 90 and not NOT_HEADING.match(only) \
                            and not only.endswith(":") and not re.search(r"\d{3}", only):
                        heading = only
                        if sector_of(only):
                            sector_heading = only
                continue
            cell_text = _at(cells, header["maturity"]) if "maturity" in header else ""
            dates = parse_dates(cell_text) if cell_text else []
            if not dates:
                skip = header.get("acquisition")
                dates = [d for lo, hi, t, _ in cells
                         if not (skip and lo < skip[1] and hi > skip[0]) for d in parse_dates(t)]
            own = _at(cells, header["industry"]) if "industry" in header else ""
            industry = own if own and not re.search(r"\d{2}", own) else carried
            in_schedule, schedule_header = True, header
            for ref in sorted(refs):
                if ref in rows:
                    continue
                rows[ref] = {"identifier": ids[ref], "context": ref,
                             "maturity_html": max(dates) if dates else None,
                             "maturity_text": cell_text or None,
                             "industry_column": industry or None,
                             "description": (_at(cells, header["description"])
                                             if "description" in header else None) or described,
                             "heading": heading, "sector_heading": sector_heading,
                             "lien_heading": lien_heading,
                             "type_column": (_at(cells, header["type"])
                                             if "type" in header else None) or None}
    return list(rows.values())
