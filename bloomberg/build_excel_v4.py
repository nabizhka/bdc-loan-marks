"""Write bloomberg_pull_v4.xlsx: everything the revised private-credit proposal needs from Bloomberg.

    python bloomberg/build_excel_v4.py

Replaces v3 (an access test for options and CDS that the revised proposal no longer needs).
  IDs              every security, checked: CRSP ticker -> Bloomberg name and CUSIP, with a CUSIP
                   fallback when the ticker doesn't match. Every price sheet reads its ticker here.
  Prices_BDC       24 listed BDCs, daily from Dec 2025 (CRSP ends 2025-12-31, one month overlap)
  Prices_Banks_1/2 155 listed bank holding companies still trading at end-2025, same span
  Market           leveraged-loan index, loan ETFs, BDC ETF, S&P 500, bank indexes, VIX, 2022 on
  CDS_Optional     5-year CDS for the 20 banks with the most lending to non-bank lenders
  Checks           rows returned per security and a status, so gaps show before leaving the lab

Read the filled file back with read_pull_v4.py. The workbook holds CRSP CUSIPs (licensed), so it
is gitignored; this script and the README are committed.
"""
from __future__ import annotations

import datetime as dt
from pathlib import Path

import pandas as pd
from openpyxl import Workbook
from openpyxl.comments import Comment
from openpyxl.styles import Font, PatternFill
from openpyxl.utils import get_column_letter

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
SNAP = ROOT / "data" / "snapshots" / "survival-corps" / "pivot"
FONT = "Arial"
BOLD = Font(name=FONT, bold=True)
PLAIN = Font(name=FONT)
GREEN = Font(name=FONT, color="008000")
BLUE = Font(name=FONT, color="0000FF")
GUESS = PatternFill("solid", fgColor="FFF2CC")
INPUT = PatternFill("solid", fgColor="FFFF00")
GREY = Font(name=FONT, color="808080")

BDCS = ["ARCC", "OBDC", "GBDC", "FSK", "BXSL", "PSEC", "MAIN", "HTGC", "TSLX", "GSBD", "BBDC",
        "OCSL", "MFIC", "NMFC", "CGBD", "TCPC", "SLRC", "CSWC", "TRIN", "FDUS", "PFLT", "CCAP",
        "KBDC", "MSDL"]
PRICE_FIELDS = ["PX_LAST", "DAY_TO_DAY_TOT_RETURN_GROSS_DVDS", "CUR_MKT_CAP", "PX_VOLUME"]
MARKET_FIELDS = ["PX_LAST", "DAY_TO_DAY_TOT_RETURN_GROSS_DVDS"]
# (security, what it is, confirmed ticker?). Index tickers marked False are best guesses.
MARKET = [
    ("SPBDAL Index", "Morningstar LSTA US Leveraged Loan Index (main loan factor)", False),
    ("SPBDLLB Index", "Morningstar LSTA US Leveraged Loan 100 (backup loan factor)", False),
    ("BKLN US Equity", "Invesco Senior Loan ETF", True),
    ("SRLN US Equity", "SPDR Blackstone Senior Loan ETF", True),
    ("BIZD US Equity", "VanEck BDC Income ETF", True),
    ("SPX Index", "S&P 500", True),
    ("BKX Index", "KBW Bank Index", True),
    ("KRX Index", "KBW Regional Bank Index", True),
    ("VIX Index", "CBOE VIX", True),
]
BANKS_PER_SHEET = 78
CDS_BANKS = 20


def cusip9(cusip8: str) -> str:
    """Add the CUSIP check digit (modulus 10, double-add-double)."""
    total = 0
    for i, char in enumerate(cusip8):
        value = int(char) if char.isdigit() else ord(char.upper()) - 55 if char.isalpha() else \
            {"*": 36, "@": 37, "#": 38}[char]
        if i % 2:
            value *= 2
        total += value // 10 + value % 10
    return cusip8 + str((10 - total % 10) % 10)


def bank_table() -> pd.DataFrame:
    """Listed banks, largest lending to non-bank lenders (FR Y-9C J454, June 2026) first."""
    ids = pd.read_parquet(SNAP / "bank_identifiers_2026-11-19_v001.parquet")
    link = pd.read_parquet(SNAP / "bank_crsp_link_2026-11-18_v002.parquet")
    expo = pd.read_parquet(SNAP / "bank_nbfi_exposure_2026-11-18_v002.parquet")
    june = expo[expo["qdate"].astype(str) == "2026-06-30"][["rssd", "nbfi_loans"]]
    by_permco = link[["rssd", "permco"]].drop_duplicates().merge(june, on="rssd")
    by_permco = by_permco.groupby("permco")["nbfi_loans"].sum() / 1e6  # $ thousands -> $ bn
    ids["j454_bn"] = ids["permco"].map(by_permco)
    ids["active"] = ids["crsp_last_date"] >= "2025-12-31"
    ids = ids.sort_values(["active", "j454_bn"], ascending=[False, False], na_position="last")
    return ids.reset_index(drop=True)


def bold(sheet, row: int, column: int, value) -> None:
    sheet.cell(row=row, column=column, value=value).font = BOLD


def readme(book: Workbook, n_active: int) -> None:
    sheet = book.active
    sheet.title = "README"
    lines = [
        ("MF772 private credit: Bloomberg pull for the revised proposal (built 19 Nov 2026)", BOLD),
        ("Everything we still need from Bloomberg is in this one file. Rates, loan ETFs before 2026,", None),
        ("bank balance sheets and fund holdings are already downloaded from FRED, CRSP, the Fed and SEC.", None),
        ("", None),
        ("Steps", BOLD),
        ("1. Log in to the Terminal. Open this file in Excel and check the Bloomberg tab is on the ribbon.", None),
        ("2. Settings: the dates are filled in. Change only the yellow cells, and only if told to.", None),
        ("3. Refresh IDs first (Bloomberg > Refresh > Refresh Worksheet). Wait until no cell says", None),
        ("   'Requesting Data'. Column K should say ok. A 'check' row falls back to its CUSIP", None),
        ("   automatically (column L); write down any row where column M still shows an N/A message.", None),
        ("4. Then refresh, one sheet at a time and saving after each: Prices_BDC, Prices_Banks_1,", None),
        ("   Prices_Banks_2, Market. CDS_Optional last, and only if time allows.", None),
        ("5. Market: if SPBDAL Index shows an N/A message in row 2, type LSTA <GO> or search 'leveraged loan index'", None),
        ("   in the Terminal, type the right ticker into the yellow cell in row 1, and refresh again.", None),
        ("6. Open Checks. Every row should say ok. 'short' or 'empty' rows: note them, don't retry more", None),
        ("   than once (the download limit counts every request).", None),
        ("7. Save as bloomberg_pull_v4_filled.xlsx and bring it back. No CSV export needed.", None),
        ("", None),
        ("What is in each sheet", BOLD),
        (f"IDs: 24 listed BDCs and {n_active} listed banks (ordered by lending to non-bank lenders),", None),
        ("     plus banks that stopped trading before 2026 in grey (listed for the record, not pulled).", None),
        ("Prices_*: daily close, daily total return with dividends (%), market cap, volume, 1 Dec 2025 to today.", None),
        ("     December 2025 overlaps CRSP, so we can check the two sources agree before splicing.", None),
        ("Market: daily level and total return, 1 Jan 2022 to today.", None),
        ("CDS_Optional: daily 5-year CDS spread, 2022 to today, for the 20 biggest lenders.", None),
        ("", None),
        ("Size: about 180 securities x 245 days x 4 fields = 176k points, plus Market ~22k and CDS ~25k.", None),
        ("Colours: yellow = input you may change; light yellow = ticker or field we guessed;", None),
        ("green text = reads another sheet; blue text = typed-in identifier from CRSP.", None),
    ]
    for row, (text, font) in enumerate(lines, start=1):
        cell = sheet.cell(row=row, column=1, value=text)
        cell.font = font or PLAIN
    sheet.column_dimensions["A"].width = 110


def settings(book: Workbook) -> None:
    sheet = book.create_sheet("Settings")
    rows = [("Start, Market and CDS history", dt.date(2022, 1, 1), "covers the full loan sample"),
            ("End", "=TODAY()", "or type a fixed date to repeat a pull exactly"),
            ("Start, 2026 prices", dt.date(2025, 12, 1), "one month overlap with CRSP (ends 2025-12-31)"),
            ("Trading days expected, 2026 prices", "=NETWORKDAYS(B3,B2)-10", "about 10 US holidays"),
            ("Trading days expected, Market", "=NETWORKDAYS(B1,B2)-9*(YEAR(B2)-YEAR(B1)+1)", "")]
    for row, (label, value, note) in enumerate(rows, start=1):
        sheet.cell(row=row, column=1, value=label).font = PLAIN
        cell = sheet.cell(row=row, column=2, value=value)
        cell.font = BLUE if row <= 3 else PLAIN
        cell.number_format = "yyyy-mm-dd" if row <= 3 else "#,##0"
        if row <= 3:
            cell.fill = INPUT
        sheet.cell(row=row, column=3, value=note).font = GREY
    for letter, width in zip("ABC", (38, 14, 52)):
        sheet.column_dimensions[letter].width = width


def ids_sheet(book: Workbook, banks: pd.DataFrame) -> dict[str, int]:
    """Return security key -> row number on IDs, for the price sheets to reference."""
    sheet = book.create_sheet("IDs")
    heads = ["group", "CRSP ticker", "CRSP CUSIP (8)", "CUSIP (9)", "name in CRSP", "permno",
             "J454 Jun 2026 ($bn)", "Bloomberg ticker", "Bloomberg name", "Bloomberg CUSIP",
             "ticker match", "use this", "name of 'use this'"]
    for column, value in enumerate(heads, start=1):
        bold(sheet, 1, column, value)
    sheet.cell(row=1, column=11).comment = Comment(
        "ok when Bloomberg's CUSIP equals CRSP's (banks), or when the ticker resolves (BDCs, no "
        "CUSIP on file). 'check' switches column L to the CUSIP route.", "MF772")
    rows: dict[str, int] = {}
    entries = [("BDC", t, "", "", "", "", None, True) for t in BDCS]
    entries += [("bank", r.ticker, r.cusip, cusip9(r.cusip), r.issuernm, r.permno, r.j454_bn,
                 r.active) for r in banks.itertuples()]
    for row, (group, ticker, c8, c9, name, permno, j454, active) in enumerate(entries, start=2):
        values = [group, ticker, c8, c9, name, permno, j454]
        for column, value in enumerate(values, start=1):
            cell = sheet.cell(row=row, column=column, value=value)
            cell.font = BLUE if column in (2, 3, 4, 6) else PLAIN
            if not active:
                cell.font = GREY
        sheet.cell(row=row, column=7).number_format = "#,##0.0;(#,##0.0);-"
        if not active:
            sheet.cell(row=row, column=8, value="stopped trading before 2026: not pulled").font = GREY
            continue
        formulas = [
            f'=B{row}&" US Equity"',
            f'=BDP(H{row},"NAME")',
            f'=BDP(H{row},"ID_CUSIP")',
            # Fixed 2026-11-19: a ticker that resolves is used even when Bloomberg's CUSIP is
            # N/A or differs (BK, TCBI, PNFP came back empty in the first pull).
            (f'=IF(ISERROR(I{row}),"check",IF(OR(C{row}="",LEFT(J{row}&"",8)=C{row}&""),'
             f'"ok","ticker ok, CUSIP differs"))'),
            f'=IF(OR(NOT(ISERROR(I{row})),D{row}=""),H{row},"/cusip/"&D{row})',
            f'=BDP(L{row},"NAME")',
        ]
        for column, formula in enumerate(formulas, start=8):
            sheet.cell(row=row, column=column, value=formula).font = PLAIN
        rows[f"{group}:{ticker}"] = row
    for letter, width in zip("ABCDEFGHIJKLM", (7, 10, 12, 12, 34, 9, 12, 18, 30, 13, 10, 20, 30)):
        sheet.column_dimensions[letter].width = width
    sheet.freeze_panes = "C2"
    return rows


def history_blocks(sheet, heads: list[tuple[str, str, bool]], fields: list[str], start: str,
                   end: str, options: str = '"Days=T"') -> list[tuple[int, str]]:
    """Side-by-side BDH blocks. Row 1 security, row 2 label, row 3 fields, BDH from row 4.

    heads: (row-1 value, row-2 value, row-1 is a guessed ticker). Returns (left column, label).
    """
    width = len(fields) + 1
    blocks = []
    for i, (security, label, guessed) in enumerate(heads):
        left = 1 + i * (width + 1)
        anchor = get_column_letter(left)
        top = sheet.cell(row=1, column=left, value=security)
        top.font = GREEN if security.startswith("=IDs!") else BOLD
        if guessed:
            top.fill = GUESS
        sheet.cell(row=2, column=left, value=label).font = GREEN if label.startswith("=") else GREY
        bold(sheet, 3, left, "date")
        for j, field in enumerate(fields):
            bold(sheet, 3, left + 1 + j, field)
        first, last = get_column_letter(left + 1), get_column_letter(left + len(fields))
        sheet.cell(row=4, column=left,
                   value=f'=BDH(${anchor}$1,{first}$3:{last}$3,{start},{end},{options})').font = PLAIN
        sheet.column_dimensions[anchor].width = 11
        blocks.append((left, label))
    sheet.freeze_panes = "A4"
    return blocks


def checks(book: Workbook, registry: list[tuple[str, int, str, str]]) -> None:
    sheet = book.create_sheet("Checks")
    heads = ["sheet", "security", "first date", "last date", "days returned", "days expected",
             "status"]
    for column, value in enumerate(heads, start=1):
        bold(sheet, 1, column, value)
    for row, (name, left, label, expected) in enumerate(registry, start=2):
        col = get_column_letter(left)
        rng = f"'{name}'!${col}$4:${col}$2000"
        sheet.cell(row=row, column=1, value=name).font = PLAIN
        sheet.cell(row=row, column=2, value=f"='{name}'!{col}1").font = GREEN
        sheet.cell(row=row, column=3, value=f'=IF(COUNT({rng})=0,"",MIN({rng}))')
        sheet.cell(row=row, column=4, value=f'=IF(COUNT({rng})=0,"",MAX({rng}))')
        sheet.cell(row=row, column=5, value=f"=COUNT({rng})")
        sheet.cell(row=row, column=6, value=f"={expected}").font = GREEN
        sheet.cell(row=row, column=7,
                   value=f'=IF(E{row}=0,"empty",IF(E{row}>=0.9*F{row},"ok","short"))')
        for column in (3, 4):
            sheet.cell(row=row, column=column).number_format = "yyyy-mm-dd"
        if label:
            sheet.cell(row=row, column=8, value=label).font = GREY
    top = len(registry) + 3
    bold(sheet, top, 1, "summary")
    last = len(registry) + 1
    for i, status in enumerate(["ok", "short", "empty"]):
        sheet.cell(row=top + 1 + i, column=1, value=status).font = PLAIN
        sheet.cell(row=top + 1 + i, column=2, value=f'=COUNTIF($G$2:$G${last},A{top + 1 + i})')
    for letter, width in zip("ABCDEFGH", (16, 26, 12, 12, 14, 14, 9, 40)):
        sheet.column_dimensions[letter].width = width
    sheet.freeze_panes = "A2"


def main() -> None:
    banks = bank_table()
    active = banks[banks["active"]].reset_index(drop=True)
    book = Workbook()
    readme(book, len(active))
    settings(book)
    rows = ids_sheet(book, banks)
    start, end, recent = "Settings!$B$1", "Settings!$B$2", "Settings!$B$3"
    registry: list[tuple[str, int, str, str]] = []

    def add(name: str, heads, fields, begin: str, expected: str) -> None:
        sheet = book.create_sheet(name)
        for left, label in history_blocks(sheet, heads, fields, begin, end):
            registry.append((name, left, label if not label.startswith("=") else "", expected))

    bdc_heads = [(f"=IDs!L{rows['BDC:' + t]}", f"BDC {t}", False) for t in BDCS]
    add("Prices_BDC", bdc_heads, PRICE_FIELDS, recent, "Settings!$B$4")
    bank_heads = [(f"=IDs!L{rows['bank:' + r.ticker]}", f"bank {r.ticker} permno {r.permno}", False)
                  for r in active.itertuples()]
    for part in range(0, len(bank_heads), BANKS_PER_SHEET):
        add(f"Prices_Banks_{part // BANKS_PER_SHEET + 1}",
            bank_heads[part:part + BANKS_PER_SHEET], PRICE_FIELDS, recent, "Settings!$B$4")
    market_heads = [(sec, f'=BDP({get_column_letter(1 + i * 4)}1,"NAME")', not ok)
                    for i, (sec, _, ok) in enumerate(MARKET)]
    add("Market", market_heads, MARKET_FIELDS, start, "Settings!$B$5")
    market = book["Market"]
    for i, (_, what, _) in enumerate(MARKET):
        market.cell(row=1, column=1 + i * 4).comment = Comment(what, "MF772")

    cds = book.create_sheet("CDS_Optional")
    bold(cds, 1, 1, "Optional. Row 1: equity; row 2: its 5-year CDS ticker from Bloomberg; "
                    "daily spread from row 4.")
    for i, r in enumerate(active.head(CDS_BANKS).itertuples()):
        left = 1 + i * 3
        anchor, field = get_column_letter(left), get_column_letter(left + 1)
        cds.cell(row=2, column=left, value=f"=IDs!L{rows['bank:' + r.ticker]}").font = GREEN
        cds.cell(row=3, column=left, value=f'=BDP({anchor}2,"CDS_SPREAD_TICKER_5Y")&" Corp"')
        bold(cds, 3, left + 1, "PX_LAST")
        cds.cell(row=4, column=left,
                 value=f'=BDH({anchor}3,{field}3,{start},{end},"Days=T")').font = PLAIN
        cds.column_dimensions[anchor].width = 11
    cds.freeze_panes = "A4"

    checks(book, registry)
    for sheet in book.worksheets:
        for row in sheet.iter_rows():
            for cell in row:
                if cell.value is not None and cell.font.name != FONT:
                    cell.font = Font(name=FONT, bold=cell.font.bold, color=cell.font.color)
    out = HERE / "bloomberg_pull_v4.xlsx"
    book.save(out)
    print(f"wrote {out.name}: {', '.join(book.sheetnames)}; {len(registry)} price blocks, "
          f"{len(active)} active banks, {len(banks) - len(active)} delisted")


if __name__ == "__main__":
    main()
