"""Write bloomberg_pull_v10.xlsx, the cleanup visit after v9 (2026-11-21).

    python bloomberg/build_excel_v10.py

Only what v9 left empty and Bloomberg can still fill. Everything else is closed or out of reach.
1. TCBI under its new ticker. Texas Capital left Nasdaq in October 2026 (SEC Form 25) and trades
   on the Texas Stock Exchange as TXCP, so v9's TCBI cells came back empty (status TKCH).
2. The 4 OCIC notes v9 called invalid, asked by /cusip/ and /isin/ instead.
3. Grades for the funds with fewer than two agencies at Sept 2026 (CCAP, FDUS, KBDC, MFIC, OCIC,
   TCPC, TRIN), from up to three other notes each. v9 used one note per fund, and for CCAP and
   KBDC that note was a private placement, for MFIC and OCIC a security Bloomberg rejects.
4. The 5-year CDS ticker of the 22 listed funds besides ARCC and OBDC, with weekly history
   where one resolves (most will show an error, which is fine).
5. Interest expense and NII for the 7 listed funds the SEC tags leave empty (CGBD, GSBD, SLRC,
   TRIN, FSK, PFLT, KBDC), one block per candidate field (field names are guesses, yellow).
6. Three guesses at the Cliffwater Direct Lending Index ticker (v9's CDLITR was invalid).
Gitignored: it holds TRACE CUSIPs.
"""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
from openpyxl import Workbook

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from build_excel_v4 import BDCS, BOLD, FONT, PLAIN, Font, bold, checks, history_blocks  # noqa: E402
from build_excel_v5 import TERM_FIELDS  # noqa: E402
from build_excel_v6 import OVERRIDE  # noqa: E402
from v9_sheets import NOTE_RATINGS, QUARTERS  # noqa: E402

ANALYSIS = HERE.parent
SNAP = ANALYSIS / "data" / "snapshots" / "survival-corps" / "pivot"
PANELS = ANALYSIS / "data" / "panels" / "mf772"
SETTINGS = [("Start weekly", "=DATE(2022,1,1)", "d"), ("Start daily", "=DATE(2025,12,1)", "d"),
            ("End", "=TODAY()", "d"), ("Weeks expected", "=INT((B3-B1)/7)-4", "n"),
            ("Days expected", "=NETWORKDAYS(B2,B3)-10", "n"),
            ("Start quarterly", "=DATE(2021,10,1)", "d"),
            ("Quarters expected", "=INT((B3-B6)/91.3)-2", "n"),
            ("Start, index", "=DATE(2013,1,1)", "d")]
OCIC_BAD = ["69120VAB7", "69120VAK7", "69120VAQ4", "69120VAT8"]
RETRY_FUNDS = ["CCAP", "FDUS", "KBDC", "MFIC", "OCIC", "TCPC", "TRIN"]
INCOME_FUNDS = ["CGBD", "GSBD", "SLRC", "TRIN", "FSK", "PFLT", "KBDC"]
INCOME_FIELDS = ["IS_INT_EXPENSES", "IS_INTEREST_EXPENSE", "IS_TOT_INT_EXP",
                 "IS_NET_INVESTMENT_INCOME", "NET_INVESTMENT_INCOME"]
CLIFFWATER = ["CWDLI Index", "CDLI Index", "CWDLTR Index"]


def isin(cusip: str) -> str:
    """US ISIN from a CUSIP: 'US' + CUSIP + the Luhn check digit over the letters-as-numbers."""
    body = "US" + cusip
    digits = "".join(str(int(ch, 36)) for ch in body)
    total = 0
    for i, ch in enumerate(reversed(digits)):
        d = int(ch) * (2 if i % 2 == 0 else 1)
        total += d // 10 + d % 10
    return body + str((10 - total % 10) % 10)


def retry_notes() -> list[tuple[str, str]]:
    """Up to three public notes per fund outstanding after mid-2022, most priced weeks first, not
    the note v9 used. KBDC's notes are all private placements (CUSIPs with #), so none."""
    used = pd.read_parquet(sorted(SNAP.glob("bbg_v9_fund_ratings_*_v001.parquet"))[-1])
    used = set(used.loc[used["route"] == "note", "security"].str.split().str[0])
    fn = pd.read_parquet(PANELS / "fund_note_week.parquet", columns=["ticker", "cusip", "maturity"])
    fn = fn[fn["ticker"].isin(RETRY_FUNDS) & ~fn["cusip"].isin(used | set(OCIC_BAD))
            & ~fn["cusip"].astype(str).str.contains("[#@]")
            & (pd.to_datetime(fn["maturity"]) > "2022-06-30")]  # graded at some of the 19 dates
    top = (fn.groupby(["ticker", "cusip"]).size().rename("weeks").reset_index()
           .sort_values(["ticker", "weeks"], ascending=[True, False]).groupby("ticker").head(3))
    return list(top[["ticker", "cusip"]].itertuples(index=False, name=None))


def readme(book: Workbook) -> None:
    sheet = book.active
    sheet.title = "README"
    lines = [("MF772: Bloomberg pull v10 (built 21 Nov 2026), a short cleanup after v9. Refresh "
              "the sheets in tab order and save.", BOLD), ("", None),
             ("1. TXCP: Texas Capital (old TCBI) daily since Dec 2025. If A1 fails, type the", None),
             ("   working security in TXCP!F1 (from TXCP <GO>) and refresh again.", None),
             ("2. OCIC_Terms, then OCIC_Weekly: 4 notes asked by CUSIP and by ISIN.", None),
             ("3. Ratings_Retry: grades of other notes for 7 funds, 19 quarter-ends.", None),
             ("4. Fund_CDS (lookups), then Fund_CDS_Hist. Most funds have no CDS: errors expected.", None),
             ("5. Fund_Income: yellow field names are guesses; errors are fine.", None),
             ("6. Index: three guesses at the Cliffwater ticker. If all fail, CWDL <GO> or search", None),
             ("   'Cliffwater Direct Lending', and type the ticker over Index!A1.", None),
             ("If any cell says 'N/A Review', stop and save: this login hit its data limit.", None),
             ("Save as out/bloomberg_pull_v10_filled.xlsx (the plain name works too).", None)]
    for row, (text, font) in enumerate(lines, start=1):
        sheet.cell(row=row, column=1, value=text).font = font or PLAIN
    sheet.column_dimensions["A"].width = 100


def settings(book: Workbook) -> None:
    sheet = book.create_sheet("Settings")
    for row, (label, value, kind) in enumerate(SETTINGS, start=1):
        sheet.cell(row=row, column=1, value=label).font = PLAIN
        cell = sheet.cell(row=row, column=2, value=value)
        cell.number_format = "yyyy-mm-dd" if kind == "d" else "#,##0"
    sheet.column_dimensions["A"].width = 30


def txcp(book: Workbook, registry: list) -> None:
    sheet = book.create_sheet("TXCP")
    heads = [("TXCP US Equity", "bank TCBI as TXCP", False),
             ("TXCP US Equity", "bank TCBI as TXCP (typed)", True)]
    fields = ["PX_LAST", "CUR_MKT_CAP", "DAY_TO_DAY_TOT_RETURN_GROSS_DVDS"]
    for left, label in history_blocks(sheet, heads, fields, "Settings!$B$2", "Settings!$B$3",
                                      '"Days=T"'):
        registry.append(("TXCP", left, label, "Settings!$B$5"))


def ocic(book: Workbook, registry: list) -> None:
    forms = [(c, f"/cusip/{c}") for c in OCIC_BAD] + [(c, f"/isin/{isin(c)}") for c in OCIC_BAD]
    terms = book.create_sheet("OCIC_Terms")
    for j, head in enumerate(["fund", "CUSIP", "security", "form", *TERM_FIELDS], start=1):
        bold(terms, 1, j, head)
    for r, (cusip, sec) in enumerate(forms, start=2):
        for j, value in enumerate(("OCIC", cusip, sec, sec.split("/")[1]), start=1):
            terms.cell(row=r, column=j, value=value).font = PLAIN
        for j, field in enumerate(TERM_FIELDS, start=5):
            terms.cell(row=r, column=j, value=f'=BDP($C{r},"{field}")').font = PLAIN
    sheet = book.create_sheet("OCIC_Weekly")
    heads = [(sec, f"OCIC {cusip}", False) for cusip, sec in forms]
    for left, label in history_blocks(sheet, heads, ["PX_LAST", "YLD_YTM_MID"], "Settings!$B$1",
                                      "Settings!$B$3", '"Per=W"'):
        registry.append(("OCIC_Weekly", left, label, "Settings!$B$4"))


def ratings_retry(book: Workbook, notes: list[tuple[str, str]]) -> None:
    """v9's Fund_Ratings layout (A security, B fund, C route, D field, YYYYMMDD from E)."""
    from openpyxl.utils import get_column_letter
    sheet = book.create_sheet("Ratings_Retry")
    for j, head in enumerate(["security", "fund", "route", "field"], start=1):
        bold(sheet, 1, j, head)
    for j, date in enumerate(QUARTERS, start=5):
        bold(sheet, 1, j, date)
    rows = [(f"{c} Corp", t, "note", f) for t, c in notes for f in NOTE_RATINGS]
    for r, values in enumerate(rows, start=2):
        for j, value in enumerate(values, start=1):
            sheet.cell(row=r, column=j, value=value).font = PLAIN
        for j in range(5, 5 + len(QUARTERS)):
            col = get_column_letter(j)
            sheet.cell(row=r, column=j, value=f'=BDP($A{r},$D{r},"{OVERRIDE}",{col}$1)').font = PLAIN
    sheet.freeze_panes = "E2"
    sheet.column_dimensions["A"].width = 18


def fund_cds(book: Workbook, registry: list) -> int:
    funds = [t for t in BDCS if t not in ("ARCC", "OBDC")]
    look = book.create_sheet("Fund_CDS")
    for j, head in enumerate(["fund", "equity", "CDS_SPREAD_TICKER_5Y", "security"], start=1):
        bold(look, 1, j, head)
    for r, t in enumerate(funds, start=2):
        look.cell(row=r, column=1, value=t).font = PLAIN
        look.cell(row=r, column=2, value=f"{t} US Equity").font = PLAIN
        look.cell(row=r, column=3, value=f'=BDP(B{r},"CDS_SPREAD_TICKER_5Y")').font = PLAIN
        look.cell(row=r, column=4,
                  value=f'=IF(ISERROR(C{r}),"none",IF(LEFT(C{r}&" ",1)="#","none",C{r}&" Corp"))')
    hist = book.create_sheet("Fund_CDS_Hist")
    heads = [(f"=Fund_CDS!$D${r}", f"BDC {t} CDS", False) for r, t in enumerate(funds, start=2)]
    for left, label in history_blocks(hist, heads, ["PX_LAST"], "Settings!$B$1", "Settings!$B$3",
                                      '"Per=W"'):
        registry.append(("Fund_CDS_Hist", left, label, "Settings!$B$4"))
    return len(funds)


def fund_income(book: Workbook, registry: list) -> None:
    sheet = book.create_sheet("Fund_Income")
    heads = [(f"{t} US Equity", f"fund {t} {f}", True) for t in INCOME_FUNDS for f in INCOME_FIELDS]
    for left, label in history_blocks(sheet, heads, ["FIELD"], "Settings!$B$6", "Settings!$B$3",
                                      '"Per=Q"'):
        sheet.cell(row=3, column=left + 1, value=label.split()[-1]).font = BOLD  # field asked
        registry.append(("Fund_Income", left, label, "Settings!$B$7"))


def index(book: Workbook, registry: list) -> None:
    sheet = book.create_sheet("Index")
    heads = [(sec, "Cliffwater Direct Lending Index (guess)", True) for sec in CLIFFWATER]
    for left, label in history_blocks(sheet, heads, ["PX_LAST"], "Settings!$B$8", "Settings!$B$3",
                                      '"Per=M"'):
        registry.append(("Index", left, label, "Settings!$B$7"))


def main() -> None:
    notes = retry_notes()
    book = Workbook()
    readme(book)
    settings(book)
    registry: list[tuple[str, int, str, str]] = []
    txcp(book, registry)
    ocic(book, registry)
    ratings_retry(book, notes)
    n_cds = fund_cds(book, registry)
    fund_income(book, registry)
    index(book, registry)
    checks(book, registry)
    for sheet in book.worksheets:
        for row in sheet.iter_rows():
            for cell in row:
                if cell.value is not None and cell.font.name != FONT:
                    cell.font = Font(name=FONT, bold=cell.font.bold, color=cell.font.color)
    out = HERE / "bloomberg_pull_v10.xlsx"
    book.save(out)
    by_fund = pd.Series([t for t, _ in notes]).value_counts().to_dict()
    print(f"wrote {out.name}: {len(book.sheetnames)} sheets; {len(notes)} rating notes {by_fund}; "
          f"{n_cds} fund CDS lookups; {len(registry)} history blocks")


if __name__ == "__main__":
    main()
