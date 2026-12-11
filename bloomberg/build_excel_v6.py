"""Write bloomberg_pull_v6.xlsx: the three gaps left after v5 came back (2026-11-19).

    python bloomberg/build_excel_v6.py

v5a and v5b came back full except for three things. Sheets in refresh order:
  Test_Ratings  6 issuers: does the RATING_AS_OF_DATE_OVERRIDE route work, on the equity or the bond?
  Ratings_SP    S&P rating per benchmark issuer at each June and December 2014-2025        H3
  Ratings_MDY   the same for Moody's                                                       H3
  Banks_Retry   BK and TCBI by CUSIP and by exchange code (v4 and v5 both came back N/A)   H6
  Notes_Retry   the 25 BDC notes that were Invalid Security as "CUSIP Corp", tried as Pfd,
                Equity and ISIN; weekly history for whichever form resolves               H5
  Checks        rows returned per history block

Why ratings need a new route: BDH on every rating field came back "Field Not Applicable", for
the equity and for the bond, so Bloomberg won't give ratings as a time series. BDP with a
rating-as-of-date override is the documented workaround (MathWorks and R examples; Excel syntax
unconfirmed, hence the test sheet). WRDS has no fallback: FISD and Capital IQ ratings are both
outside BU's subscription, and Compustat's S&P ratings end in Feb 2017.

The workbook holds TRACE-linked CUSIPs (licensed), so it is gitignored like v4 and v5.
"""
from __future__ import annotations

import sys
from pathlib import Path

import openpyxl
from openpyxl import Workbook
from openpyxl.utils import get_column_letter

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from build_excel_v4 import (  # noqa: E402
    BLUE, BOLD, FONT, GUESS, INPUT, PLAIN, PRICE_FIELDS, Font, bold, checks, history_blocks,
)
from build_excel_v5 import BOND_FIELDS, benchmark_issuers, known_notes  # noqa: E402

V5A = HERE / "out" / "bloomberg_pull_v5a.xlsx"
OVERRIDE = "RATING_AS_OF_DATE_OVERRIDE"
SP_FIELDS = {"Equity": "RTG_SP_LT_LC_ISSUER_CREDIT", "Bond": "RTG_SP"}
MDY_FIELDS = {"Equity": "RTG_MDY_LT_CORP_FAMILY", "Bond": "RTG_MOODY"}
DATES = [f"{year}{md}" for year in range(2014, 2026) for md in ("0630", "1231")]
TEST_ISSUERS = ["F US Equity", "GE US Equity", "IBM US Equity", "M US Equity", "OXY US Equity",
                "T US Equity"]
# (label, security) per bank; CUSIPs are CRSP's 8 characters plus the check digit.
BANKS = [("BK by CUSIP", "/cusip/064058100"), ("BK on NYSE", "BK UN Equity"),
         ("TCBI by CUSIP", "/cusip/88224Q107"), ("TCBI on Nasdaq", "TCBI UW Equity")]
WEEKS = "Settings!$B$4"


def isin(cusip: str) -> str:
    """US ISIN from a 9-character CUSIP: 'US' + CUSIP + Luhn check digit over the digit string."""
    body = "US" + cusip
    digits = "".join(str(int(ch, 36)) for ch in body)
    total = 0
    for i, ch in enumerate(reversed(digits)):
        d = int(ch) * (2 if i % 2 == 0 else 1)
        total += d // 10 + d % 10
    return body + str((10 - total % 10) % 10)


def unresolved_notes() -> list[tuple[str, str]]:
    """Notes whose NAME came back as an error in the filled v5a BondTerms sheet."""
    sheet = openpyxl.load_workbook(V5A, data_only=True)["BondTerms"]
    bad = []
    for fund, cusip, _, name, *_ in sheet.iter_rows(min_row=2, values_only=True):
        if cusip and str(name).startswith("#N/A"):
            bad.append((fund, str(cusip)))
    return bad


def readme(book: Workbook, n_notes: int, n_issuers: int) -> None:
    sheet = book.active
    sheet.title = "README"
    lines = [
        ("MF772: Bloomberg pull v6 (built 19 Nov 2026). The three gaps v5 left.", BOLD),
        ("Small: about 11,000 single cells and 29 short histories. Use a terminal that has not", None),
        ("hit its monthly limit (the one that ran v5a/v5b is fine if it still works).", None),
        ("", None),
        ("Steps", BOLD),
        ("1. Test_Ratings. Refresh it and look at the two blocks.", None),
        ("   Block A asks the equity for its issuer rating; block B asks one of its bonds.", None),
        ("   Good result: letters like BBB- or Baa3, and the 2015 column differs from today for", None),
        ("   at least one name (Ford, Macy's and Occidental all changed rating since 2015).", None),
        ("   If only block B shows letters, type Bond into Settings B1 (it says Equity now).", None),
        ("   If neither block shows letters, skip both Ratings sheets and flag it.", None),
        ("   If both show 'Invalid Override' or 2015 equals today everywhere, the override is", None),
        ("   being ignored: skip the Ratings sheets too.", None),
        (f"2. Ratings_SP, then Ratings_MDY: {n_issuers} issuers x 24 half-year dates each.", None),
        ("   They fill slowly (one request per cell). Let them finish, then save.", None),
        ("3. Banks_Retry: BK and TCBI tried two ways each. One of each pair should fill.", None),
        (f"4. Notes_Retry: {n_notes} notes tried as Pfd, Equity and ISIN. Column G picks the first", None),
        ("   form that resolves; Notes_Weekly then pulls its weekly price. Old notes that matured", None),
        ("   before 2022 will stay empty, which is fine.", None),
        ("5. Optional, only if time: in Notes_Retry cell A40, a BQL list of ARCC's bonds. If it", None),
        ("   shows a table, copy the same formula for OBDC, FSK and BXSL. If it errors, ignore it.", None),
        ("6. If any cell shows an 'N/A Review' message, stop: this terminal hit its limit.", None),
        ("7. Save as bloomberg_pull_v6_filled.xlsx into the out folder.", None),
        ("", None),
        ("Colours: yellow = you may type here; light yellow = field or syntax we guessed.", None),
    ]
    for row, (text, font) in enumerate(lines, start=1):
        sheet.cell(row=row, column=1, value=text).font = font or PLAIN
    sheet.column_dimensions["A"].width = 100


def settings(book: Workbook) -> None:
    sheet = book.create_sheet("Settings")
    rows = [("Ratings route: Equity or Bond (see Test_Ratings)", "Equity"),
            ("Start, daily bank history", "2025-12-01"), ("End", "=TODAY()"),
            ("Weeks expected from 2022", '=INT((B3-DATE(2022,1,1))/7)'),
            ("Trading days expected from row 2", "=NETWORKDAYS(B2,B3)-10")]
    for row, (label, value) in enumerate(rows, start=1):
        sheet.cell(row=row, column=1, value=label).font = PLAIN
        cell = sheet.cell(row=row, column=2, value=value)
        if row == 2:
            cell.value = "=DATE(2025,12,1)"
        if row in (2, 3):
            cell.number_format = "yyyy-mm-dd"
        if row == 1:
            cell.font, cell.fill = BLUE, INPUT
    sheet.column_dimensions["A"].width = 50
    sheet.column_dimensions["B"].width = 14


def test_ratings(book: Workbook, issuers) -> None:
    sheet = book.create_sheet("Test_Ratings")
    bond_of = dict(zip(issuers["equity"], issuers["cusip"]))
    heads = ["security", "S&P today", "S&P at 2015-06-30", "Moody's today", "Moody's at 2015-06-30"]
    for block, (kind, top) in enumerate((("Equity", 1), ("Bond", 10))):
        bold(sheet, top, 1, f"Block {'AB'[block]}: ask the {kind.lower()}")
        for column, value in enumerate(heads, start=1):
            bold(sheet, top + 1, column, value)
        sp, mdy = SP_FIELDS[kind], MDY_FIELDS[kind]
        for i, equity in enumerate(TEST_ISSUERS):
            row = top + 2 + i
            sec = equity if kind == "Equity" else f"{bond_of.get(equity, '')} Corp"
            sheet.cell(row=row, column=1, value=sec).font = PLAIN
            for column, (field, date) in enumerate(
                    ((sp, None), (sp, "20150630"), (mdy, None), (mdy, "20150630")), start=2):
                extra = f',"{OVERRIDE}","{date}"' if date else ""
                cell = sheet.cell(row=row, column=column, value=f'=BDP($A{row},"{field}"{extra})')
                cell.font = PLAIN
                if date:
                    cell.fill = GUESS
    for letter, width in zip("ABCDE", (22, 14, 18, 14, 20)):
        sheet.column_dimensions[letter].width = width


def ratings_grid(book: Workbook, name: str, fields: dict[str, str], issuers) -> None:
    """Issuer rows x half-year date columns of BDP with the as-of override."""
    sheet = book.create_sheet(name)
    for column, value in enumerate(["equity", "bond", "security used", "field used"], start=1):
        bold(sheet, 1, column, value)
    for j, date in enumerate(DATES, start=5):
        bold(sheet, 1, j, date)
    sheet.cell(row=2, column=4,
               value=f'=IF(Settings!$B$1="Bond","{fields["Bond"]}","{fields["Equity"]}")')
    for row, r in enumerate(issuers.itertuples(), start=3):
        sheet.cell(row=row, column=1, value=r.equity).font = PLAIN
        sheet.cell(row=row, column=2, value=f"{r.cusip} Corp").font = PLAIN
        sheet.cell(row=row, column=3, value=f'=IF(Settings!$B$1="Bond",B{row},A{row})')
        for j in range(5, 5 + len(DATES)):
            col = get_column_letter(j)
            sheet.cell(row=row, column=j,
                       value=f'=BDP($C{row},$D$2,"{OVERRIDE}",{col}$1)').font = PLAIN
    sheet.freeze_panes = "E3"
    for letter, width in zip("ABCD", (20, 16, 20, 26)):
        sheet.column_dimensions[letter].width = width


def notes_retry(book: Workbook, notes: list[tuple[str, str]]) -> int:
    sheet = book.create_sheet("Notes_Retry")
    heads = ["fund", "CUSIP", "as Pfd", "as Equity", "as ISIN", "", "use this", "NAME", "CPN",
             "MATURITY", "AMT_OUTSTANDING"]
    for column, value in enumerate(heads, start=1):
        if value:
            bold(sheet, 1, column, value)
    for row, (fund, cusip) in enumerate(notes, start=2):
        sheet.cell(row=row, column=1, value=fund).font = PLAIN
        sheet.cell(row=row, column=2, value=cusip).font = PLAIN
        forms = [f"{cusip} Pfd", f"{cusip} Equity", f"/isin/{isin(cusip)}"]
        for k, form in enumerate(forms):
            sheet.cell(row=row + 0, column=3 + k, value=f'=BDP("{form}","NAME")').font = PLAIN
        ok = [f'LEFT({c}{row}&"",4)<>"#N/A"' for c in "CDE"]
        pick = (f'=IF({ok[0]},"{forms[0]}",IF({ok[1]},"{forms[1]}",'
                f'IF({ok[2]},"{forms[2]}","")))')
        sheet.cell(row=row, column=7, value=pick).font = PLAIN
        for j, field in enumerate(["NAME", "CPN", "MATURITY", "AMT_OUTSTANDING"], start=8):
            sheet.cell(row=row, column=j,
                       value=f'=IF($G{row}="","",BDP($G{row},"{field}"))').font = PLAIN
    bql = sheet.cell(row=40, column=1,
                     value="=BQL(\"bonds('ARCC US Equity')\",\"name(),cpn(),maturity()\")")
    bql.fill = GUESS
    sheet.cell(row=39, column=1, value="Optional, guessed syntax: ARCC's bonds via BQL").font = BOLD
    for letter, width in zip("ABCDEFGH", (7, 12, 22, 22, 22, 2, 26, 30)):
        sheet.column_dimensions[letter].width = width
    sheet.freeze_panes = "C2"
    return len(notes) + 1


def main() -> None:
    issuers = benchmark_issuers()
    notes = unresolved_notes()
    known = set(known_notes()["cusip"])
    assert all(c in known for _, c in notes), "retry list must come from the known notes"
    book = Workbook()
    readme(book, len(notes), len(issuers))
    settings(book)
    test_ratings(book, issuers)
    ratings_grid(book, "Ratings_SP", SP_FIELDS, issuers)
    ratings_grid(book, "Ratings_MDY", MDY_FIELDS, issuers)

    registry: list[tuple[str, int, str, str]] = []
    banks = book.create_sheet("Banks_Retry")
    for left, label in history_blocks(banks, [(sec, label, False) for label, sec in BANKS],
                                      PRICE_FIELDS, "Settings!$B$2", "Settings!$B$3"):
        registry.append(("Banks_Retry", left, label, "Settings!$B$5"))

    last = notes_retry(book, notes)
    weekly = book.create_sheet("Notes_Weekly")
    heads = [(f"=Notes_Retry!G{row}", f'=Notes_Retry!A{row}&" "&Notes_Retry!B{row}', False)
             for row in range(2, last + 1)]
    for left, _ in history_blocks(weekly, heads, BOND_FIELDS, "DATE(2022,1,1)", "Settings!$B$3",
                                  '"Per=W"'):
        registry.append(("Notes_Weekly", left, "", WEEKS))

    checks(book, registry)
    for sheet in book.worksheets:
        for row in sheet.iter_rows():
            for cell in row:
                if cell.value is not None and cell.font.name != FONT:
                    cell.font = Font(name=FONT, bold=cell.font.bold, color=cell.font.color)
    out = HERE / "bloomberg_pull_v6.xlsx"
    book.save(out)
    cells = len(issuers) * len(DATES) * 2
    print(f"wrote {out.name}: {', '.join(book.sheetnames)}; {len(issuers)} issuers x "
          f"{len(DATES)} dates x 2 = {cells} rating cells, {len(notes)} notes, "
          f"{len(registry)} history blocks")


if __name__ == "__main__":
    main()
