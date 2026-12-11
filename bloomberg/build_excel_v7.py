"""Write bloomberg_pull_v7.xlsx: bond lists for all 24 BDCs, the two banks v6 missed, and fund
quarterlies (2026-11-19, extended 2026-11-20).

    python bloomberg/build_excel_v7.py

v6 showed that BQL bonds('<ticker> US Equity') works: it listed ARCC's 15 live bonds with a
Bloomberg ID, name, coupon and maturity. This file runs it for every fund and adds the CUSIP,
issue date and amount outstanding per listed bond, so we can find the notes TRACE never had
(2026 issues). Their histories come in v8, built once the list is back.

Banks: BNY moved its ticker from BK to BNY on 21 May 2026 (company press release, 11 May 2026),
so "BK UN Equity" returned one day. TCBI is still listed as TCBI on Nasdaq but every form so far
came back N/A, so this file asks the terminal what it calls it.
"""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
from openpyxl import Workbook
from openpyxl.utils import get_column_letter

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from build_excel_v4 import (  # noqa: E402
    BDCS,
    BLUE,
    BOLD,
    FONT,
    GUESS,
    INPUT,
    PLAIN,
    PRICE_FIELDS,
    Font,
    bold,
    checks,
    history_blocks,
)
from build_excel_v6 import DATES, OVERRIDE  # noqa: E402

ROWS = 60  # room per fund for listed bonds (ARCC, the largest, had 15)
# BQL name() is the bond's short name ("ARCC 7 01/15/27"), so NAME and BOND_TO_EQY_TICKER are
# what v8 checks the issuer against: v6's test list for ARCC held three other issuers' bonds
EXTRA = ["NAME", "BOND_TO_EQY_TICKER", "ID_CUSIP", "ISSUE_DT", "AMT_OUTSTANDING", "PAYMENT_RANK"]
FUND_FIELDS = ["BS_TOT_ASSET", "BS_TOT_LIAB2", "SHORT_AND_LONG_TERM_DEBT", "BOOK_VAL_PER_SH",
               "BS_SH_OUT"]  # quarterly; SEC tags no LongTermDebt for PFLT and KBDC
WIDTH = 4 + len(EXTRA) + 1  # BQL spills ID + 3 fields, then our BDP columns, then a gap
TCBI_TRIES = ["TCBI US Equity", "TCBI UW Equity", "TCBI UQ Equity", "/ticker/TCBI"]
PANELS = HERE.parent / "data" / "panels" / "mf772"
UNRATED = ["0175842D FP Equity", "BIDU US Equity"]  # no S&P issuer grade on any v6 date


def readme(book: Workbook) -> None:
    sheet = book.active
    sheet.title = "README"
    lines = [
        ("MF772: Bloomberg pull v7 (rebuilt 20 Nov 2026). Bond lists, 2 banks, fund quarterlies,"
         " ratings.",
         BOLD),
        ("", None),
        ("1. BondList. Refresh. Each fund gets a list of its live bonds (ID, name, coupon,", None),
        ("   maturity), then CUSIP, issue date, amount and rank fill in beside each row.", None),
        ("   Funds with no bonds show an error or nothing; that's fine.", None),
        ("2. Banks. BNY should fill daily from Dec 2025 (BK became BNY on 21 May 2026).", None),
        ("   For TCBI, look at the four TCBI lookups (right side). If none shows a name,", None),
        ("   type TCBI into the terminal search bar, note the ticker and exchange it offers", None),
        ("   (for example TCBI US Equity), and type that into the yellow cell beside", None),
        ("   'Type the working TCBI security here'. Refresh again.", None),
        ("3. Fund_Quarterly. Refresh. Quarterly balance sheet items, 24 funds, from 2021.", None),
        ("   An empty block for a young fund (KBDC, MSDL) before it listed is expected.", None),
        ("4. Ratings_Fix. Refresh. S&P grades of one bond per issuer at 24 half-year dates:", None),
        ("   2 benchmark issuers with no issuer grade, and the firms that went bankrupt.", None),
        ("   Blanks or N/A before a bond was issued, and after a default, are expected.", None),
        ("5. Bench_2026. Refresh. Weekly 2026 price and yield of one bond per benchmark issuer", None),
        ("   (TRACE on WRDS stops at 2025). A bond called or matured in 2026 stops early.", None),
        ("6. If any cell shows an 'N/A Review' message, stop: this terminal hit its limit.", None),
        ("7. Save as bloomberg_pull_v7_filled.xlsx into the out folder.", None),
        ("", None),
        ("After this comes v8: weekly and daily prices for any notes on this list that we", None),
        ("don't already have.", None),
    ]
    for row, (text, font) in enumerate(lines, start=1):
        sheet.cell(row=row, column=1, value=text).font = font or PLAIN
    sheet.column_dimensions["A"].width = 95


def settings(book: Workbook) -> None:
    sheet = book.create_sheet("Settings")
    rows = [("Start, daily bank history", "=DATE(2025,12,1)"), ("End", "=TODAY()"),
            ("Trading days expected", "=NETWORKDAYS(B1,B2)-10"),
            ("Start, fund quarterlies", "=DATE(2021,10,1)"),
            ("Quarters expected", "=INT((B2-B4)/91.3)-2"),
            ("Start, 2026 bond prices", "=DATE(2026,1,1)"),
            ("Weeks expected", "=INT((B2-B6)/7)-2")]
    for row, (label, value) in enumerate(rows, start=1):
        sheet.cell(row=row, column=1, value=label).font = PLAIN
        cell = sheet.cell(row=row, column=2, value=value)
        cell.number_format = "yyyy-mm-dd" if row in (1, 2, 4, 6) else "#,##0"
    sheet.column_dimensions["A"].width = 30
    sheet.column_dimensions["B"].width = 14


def bond_list(book: Workbook) -> None:
    sheet = book.create_sheet("BondList")
    for i, ticker in enumerate(BDCS):
        left = 1 + i * WIDTH
        col = get_column_letter(left)
        sheet.cell(row=1, column=left, value=f"{ticker} US Equity").font = BOLD
        sheet.cell(row=2, column=left,
                   value=f"=BQL(\"bonds('\"&{col}1&\"')\",\"name(),cpn(),maturity()\")"
                   ).font = PLAIN
        for k, field in enumerate(EXTRA):
            bold(sheet, 2, left + 4 + k, field)
            target = get_column_letter(left + 4 + k)
            for row in range(3, 3 + ROWS):
                sheet[f"{target}{row}"] = (f'=IF(LEFT({col}{row}&"",2)="","",'
                                           f'BDP({col}{row},"{field}"))')
                sheet[f"{target}{row}"].font = PLAIN
        sheet.column_dimensions[col].width = 15
        sheet.column_dimensions[get_column_letter(left + 1)].width = 22
    sheet.freeze_panes = "A3"


def banks(book: Workbook, registry: list) -> None:
    sheet = book.create_sheet("Banks")
    base = 1 + 2 * (len(PRICE_FIELDS) + 2)  # lookups sit right of the two history blocks
    typed_ref = f"{get_column_letter(base + 1)}13"
    blocks = history_blocks(sheet, [("BNY US Equity", "bank BNY (was BK)", False),
                                    (f"={typed_ref}", "bank TCBI (typed security)", False)],
                            PRICE_FIELDS, "Settings!$B$1", "Settings!$B$2")
    for left, label in blocks:
        registry.append(("Banks", left, label, "Settings!$B$3"))
    sheet.cell(row=7, column=base, value="TCBI lookups").font = BOLD
    for j, form in enumerate(TCBI_TRIES, start=8):
        sheet.cell(row=j, column=base, value=form).font = PLAIN
        sheet.cell(row=j, column=base + 1, value=f'=BDP("{form}","NAME")').font = PLAIN
        guess = sheet.cell(row=j, column=base + 2, value=f'=BDP("{form}","TICKER_AND_EXCH_CODE")')
        guess.fill = GUESS
    sheet.cell(row=13, column=base, value="Type the working TCBI security here:").font = BOLD
    typed = sheet[typed_ref]
    typed.value, typed.font, typed.fill = "TCBI US Equity", BLUE, INPUT
    sheet.column_dimensions[get_column_letter(base)].width = 36
    sheet.column_dimensions[get_column_letter(base + 1)].width = 28


def fund_quarterly(book: Workbook, registry: list) -> None:
    sheet = book.create_sheet("Fund_Quarterly")
    heads = [(f"{t} US Equity", f"fund {t}", False) for t in BDCS]
    for left, label in history_blocks(sheet, heads, FUND_FIELDS, "Settings!$B$4",
                                      "Settings!$B$2", '"Per=Q"'):
        registry.append(("Fund_Quarterly", left, label, "Settings!$B$5"))


def rated_bonds() -> pd.DataFrame:
    """One bond per issuer that needs a bond-level grade: the 2 benchmark issuers v6 left unrated
    and every issuer in the defaulter sample. The bond with the most priced weeks stands in for
    its issuer."""
    bw = pd.read_parquet(PANELS / "bond_week.parquet",
                         columns=["cusip", "sample", "issuer_equity", "permno", "issuer"])
    bw["permno"] = bw.groupby("cusip")["permno"].transform("first")
    need = bw[bw["issuer_equity"].isin(UNRATED) | (bw["sample"] == "defaulter")].copy()
    need["key"] = need["issuer_equity"].fillna("permno " + need["permno"].astype("Int64")
                                                .astype(str))
    weeks = need.groupby(["key", "cusip", "issuer"], dropna=False).size().rename("weeks")
    top = weeks.reset_index().sort_values("weeks", ascending=False).drop_duplicates("key")
    return top[top["key"] != "permno <NA>"].sort_values("key").reset_index(drop=True)


def ratings_fix(book: Workbook) -> int:
    """v6's Ratings_SP layout, asked of the bond: RTG_SP with the as-of override at the same 24
    half-year dates, so pivot_bloomberg_ingest_v5.grid reads it unchanged."""
    bonds = rated_bonds()
    sheet = book.create_sheet("Ratings_Fix")
    for column, value in enumerate(["security", "issuer", "security used", "field used"],
                                   start=1):
        bold(sheet, 1, column, value)
    for j, date in enumerate(DATES, start=5):
        bold(sheet, 1, j, date)
    sheet.cell(row=2, column=4, value="RTG_SP").font = PLAIN
    for row, r in enumerate(bonds.itertuples(), start=3):
        sheet.cell(row=row, column=1, value=f"{r.cusip} Corp").font = PLAIN
        sheet.cell(row=row, column=2, value=f"{r.key}: {r.issuer}").font = PLAIN
        sheet.cell(row=row, column=3, value=f"=A{row}").font = PLAIN
        for j in range(5, 5 + len(DATES)):
            col = get_column_letter(j)
            sheet.cell(row=row, column=j,
                       value=f'=BDP($C{row},$D$2,"{OVERRIDE}",{col}$1)').font = PLAIN
    sheet.freeze_panes = "E3"
    for letter, width in zip("ABCD", (16, 44, 16, 12), strict=True):
        sheet.column_dimensions[letter].width = width
    return len(bonds)


def bench_bonds() -> pd.DataFrame:
    """One live bond per benchmark issuer for 2026: the one with the most priced weeks in 2025
    among those maturing after 2026. TRACE on WRDS stops at 2025, so Bloomberg carries 2026."""
    bw = pd.read_parquet(PANELS / "bond_week.parquet",
                         columns=["cusip", "sample", "issuer_equity", "week", "maturity"])
    b = bw[(bw["sample"] == "benchmark") & (bw["week"] >= "2025-01-01")
           & (pd.to_datetime(bw["maturity"]) > "2026-12-31")]
    weeks = b.groupby(["issuer_equity", "cusip"]).size().rename("weeks").reset_index()
    top = weeks.sort_values(["weeks", "cusip"], ascending=[False, True])
    return top.drop_duplicates("issuer_equity").sort_values("issuer_equity").reset_index(drop=True)


def bench_2026(book: Workbook, registry: list) -> int:
    """Weekly 2026 price and yield of one bond per benchmark issuer (Settings B6 to today)."""
    bonds = bench_bonds()
    sheet = book.create_sheet("Bench_2026")
    heads = [(f"{r.cusip} Corp", f"bench {r.issuer_equity}", False) for r in bonds.itertuples()]
    for left, label in history_blocks(sheet, heads, ["PX_LAST", "YLD_YTM_MID"],
                                      "Settings!$B$6", "Settings!$B$2", '"Per=W"'):
        registry.append(("Bench_2026", left, label, "Settings!$B$7"))
    return len(bonds)


def main() -> None:
    book = Workbook()
    readme(book)
    settings(book)
    bond_list(book)
    registry: list[tuple[str, int, str, str]] = []
    banks(book, registry)
    fund_quarterly(book, registry)
    n_rated = ratings_fix(book)
    n_bench = bench_2026(book, registry)
    checks(book, registry)
    for sheet in book.worksheets:
        for row in sheet.iter_rows():
            for cell in row:
                if cell.value is not None and cell.font.name != FONT:
                    cell.font = Font(name=FONT, bold=cell.font.bold, color=cell.font.color)
    out = HERE / "bloomberg_pull_v7.xlsx"
    book.save(out)
    print(f"wrote {out.name}: {', '.join(book.sheetnames)}; {len(BDCS)} bond lists, "
          f"{len(registry)} history blocks, {n_rated} bonds x {len(DATES)} dates of ratings, "
          f"{n_bench} benchmark bonds weekly for 2026")


if __name__ == "__main__":
    main()
