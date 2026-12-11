"""Write bloomberg_pull_v5.xlsx: every Bloomberg item the merged design still needs (2026-11-19).

    python bloomberg/build_excel_v5.py

Audited against the v2.1 proposal, hypothesis by hypothesis. Sheets in refresh order:
  Rates          SOFR swap curve and term SOFR, daily 2022 on: the forward reference rates in the
                 loan-value equation (FRED has spot SOFR only)                       H1, H2
  BondLookup     candidate fields that list each BDC's bonds (guesses), DDIS fallback   H5
  BondTerms      the 134 BDC notes known from TRACE, rows to add more; terms and ratings H5
  Bonds_Weekly   BDC notes: price, yield, Z-spread, weekly 2022 on (TRACE has few trades) H5
  Bonds_Daily    the same, daily from 1 Dec 2025 (TRACE ends 2025-12-31)               H5
  CDS_Funds      5-year CDS ticker for all 24 BDCs                                       H5
  CDS_Funds_Daily daily spread 2022 on for every BDC whose ticker resolves               H5
  IV_Deep        deep-put vols (80% of spot, 25-delta), 95%, 110%, put open interest     H4
  Fund_Weekly    dividend yield, the payout rate in the barrier model                    H4
  Banks_Fix      BK, TCBI, PNFP (v4's CUSIP fallback missed them)                         H6
  Ratings_Issuer monthly S&P and Moody's issuer rating 2014 on, benchmark issuers        H3
  Ratings_Bond   the same through one long-lived bond per issuer (backup route)          H3
  Checks         rows returned per block

Already in hand, so NOT here: 2026 fund and bank prices, the loan index, option vols at 90/100%,
bank CDS, TRACE weekly prices 2014-2025, Treasury zero curve, CRSP, SEC filings, FR Y-9C.
The workbook holds TRACE-linked CUSIPs (licensed), so it is gitignored like v4.
"""
from __future__ import annotations

import datetime as dt
import glob
import sys
from pathlib import Path

import pandas as pd
from openpyxl import Workbook
from openpyxl.utils import get_column_letter

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from build_excel_v4 import (  # noqa: E402
    BDCS, BLUE, BOLD, FONT, GUESS, INPUT, PLAIN, PRICE_FIELDS, ROOT, SNAP, Font, bold, checks,
    history_blocks,
)

PHASE1 = ROOT / "data" / "snapshots" / "survival-corps" / "phase1"
BOND_FIELDS = ["PX_LAST", "YLD_YTM_MID", "Z_SPRD_MID"]
TERM_FIELDS = ["NAME", "TICKER", "CPN", "CPN_TYP", "MATURITY", "CALLABLE", "AMT_OUTSTANDING",
               "PAYMENT_RANK", "RTG_SP", "RTG_MOODY", "RTG_FITCH", "ISSUE_DT"]
CHAIN_FIELDS = ["BOND_CHAIN", "ISSUER_BOND_CHAIN", "DEBT_CHAIN"]  # untested guesses
DEEP_IV = ["3MTH_IMPVOL_80%MNY_DF", "3MTH_IMPVOL_95.0%MNY_DF", "3MTH_IMPVOL_110.0%MNY_DF",
           "1M_PUT_IMP_VOL_25DELTA_DFLT", "OPEN_INT_TOTAL_PUT"]
FUND_FIELDS = ["EQY_DVD_YLD_12M", "EQY_DVD_YLD_IND"]
FIX_BANKS = ["BK", "TCBI", "PNFP"]
# (security, what it is, confirmed?). SOFRRATE is the control that worked in other pulls.
RATES = [("SOFRRATE Index", "SOFR overnight (control)", True),
         ("TSFR1M Index", "CME Term SOFR 1 month", False),
         ("TSFR3M Index", "CME Term SOFR 3 month", False),
         ("TSFR6M Index", "CME Term SOFR 6 month", False),
         ("USOSFR1 Curncy", "USD SOFR swap 1 year", False),
         ("USOSFR2 Curncy", "USD SOFR swap 2 year", False),
         ("USOSFR3 Curncy", "USD SOFR swap 3 year", False),
         ("USOSFR5 Curncy", "USD SOFR swap 5 year", False),
         ("USOSFR7 Curncy", "USD SOFR swap 7 year", False),
         ("USOSFR10 Curncy", "USD SOFR swap 10 year", False)]
ISSUER_RATING_FIELDS = ["RTG_SP_LT_LC_ISSUER_CREDIT", "RTG_MDY_LT_CORP_FAMILY"]  # guesses
BOND_RATING_FIELDS = ["RTG_SP", "RTG_MOODY"]
EXTRA_ROWS = 80  # yellow rows for CUSIPs added by hand from DDIS


def known_notes() -> pd.DataFrame:
    """The listed BDCs' notes in the phase-1 TRACE link, without Prospect's retail notes."""
    link = pd.read_parquet(PHASE1 / "bond_link_2026-11-16_v001.parquet")
    bdc = pd.read_parquet(SNAP / "crsp_daily_bdc_2026-11-18_v002.parquet")
    names = bdc.drop_duplicates("permno")[["permno", "ticker"]]
    notes = link.merge(names, on="permno")
    notes = notes[notes["ticker"] != "PSEC"]
    notes["cusip"] = notes["cusip"].astype(str).str[:9]
    return notes.drop_duplicates("cusip").sort_values(["ticker", "cusip"])[["ticker", "cusip"]]


def benchmark_issuers() -> pd.DataFrame:
    """One row per benchmark issuer: its equity ticker and the bond covering most of 2014-2025."""
    terms = pd.concat([pd.read_excel(f) for f in
                       sorted(glob.glob(str(HERE / "results" / "bbg_terms_*")))])
    terms["mat"] = pd.to_datetime(terms["MATURITY"], errors="coerce", format="%m/%d/%Y")
    terms["iss"] = pd.to_datetime(terms["ISSUE_DT"], errors="coerce", format="%m/%d/%Y")
    keep = terms[(terms["CPN_TYP"] == "FIXED") & (terms["PAYMENT_RANK"] == "Sr Unsecured")
                 & (terms["CONVERTIBLE"] == "N") & (terms["mat"] >= "2014-01-01")
                 & terms["BOND_TO_EQY_TICKER"].notna()].copy()
    lo, hi = pd.Timestamp("2014-01-01"), pd.Timestamp("2025-12-31")
    keep["cover"] = (keep["mat"].clip(upper=hi) - keep["iss"].clip(lower=lo)).dt.days
    best = keep.sort_values("cover", ascending=False).drop_duplicates("BOND_TO_EQY_TICKER")
    best = best.assign(equity=best["BOND_TO_EQY_TICKER"].astype(str) + " Equity",
                       cusip=best["cusip"].astype(str).str[:9])
    return best.sort_values("equity")[["equity", "cusip", "ISSUER"]].reset_index(drop=True)


def readme(book: Workbook, n_notes: int, n_issuers: int) -> None:
    sheet = book.active
    sheet.title = "README"
    lines = [
        ("MF772 merged design: Bloomberg pull v5 (built 19 Nov 2026). Everything still missing.", BOLD),
        ("Checked against every hypothesis in the v2.1 proposal; what we already have is not repeated.", None),
        ("", None),
        ("Steps (refresh one sheet at a time, in tab order, and save after each)", BOLD),
        ("1. Rates. If a light-yellow ticker shows an N/A message in row 2, type SOFR <GO> or search", None),
        ("   'SOFR swap' and 'Term SOFR', type the right ticker into row 1, refresh again.", None),
        ("2. BondLookup. If the three chain fields all show N/A, use the Terminal instead: type", None),
        ("   ARCC US Equity DDIS <GO>, export the bond list, paste the 9-character CUSIPs into the", None),
        ("   yellow rows at the bottom of BondTerms (column B, fund ticker in column A). Repeat for each", None),
        ("   fund that has bonds; skip funds with none. 10 to 15 minutes.", None),
        ("3. BondTerms, Bonds_Weekly, Bonds_Daily.", None),
        ("4. CDS_Funds, then CDS_Funds_Daily (it reads the tickers CDS_Funds found).", None),
        ("5. IV_Deep, Fund_Weekly, Banks_Fix.", None),
        ("6. Ratings_Issuer. If its light-yellow fields come back N/A or empty, refresh Ratings_Bond", None),
        ("   (the backup route). If Ratings_Issuer works, Ratings_Bond can be skipped.", None),
        ("7. Checks: rows should say ok. Bonds that matured early say short or empty; that's fine.", None),
        ("8. If any cell shows an 'N/A Review' message, Bloomberg has paused the account (data limit).", None),
        ("   Stop at once (more requests do not help), save, and type HELP HELP to ask when it resets.", None),
        ("9. Order of files: bloomberg_access_test.xlsx first (2 cells), then v5a (the core),", None),
        ("   then v5b (weekly bond history and ratings). Skipped steps above are in the other file.", None),
        ("   If you add CUSIPs to the yellow BondTerms rows in v5a, paste the same rows into v5b.", None),
        ("10. Save each with _filled in the name and bring them back.", None),
        ("", None),
        ("What is in each sheet", BOLD),
        ("Rates: SOFR swaps 1-10y and Term SOFR, daily from 2022 (forward rates for loan valuation).", None),
        (f"BondTerms: {n_notes} BDC notes we know from TRACE, plus the rows you add. Bonds_Weekly from", None),
        ("   2022 and Bonds_Daily from Dec 2025: price, yield, Z-spread.", None),
        ("CDS_Funds(_Daily): which BDCs have a 5-year CDS, and its daily history.", None),
        ("IV_Deep: 3-month vol at 80/95/110% of spot, 1-month 25-delta put, put open interest, weekly.", None),
        ("Fund_Weekly: dividend yield (12-month and indicated), weekly from 2022.", None),
        (f"Ratings_Issuer / Ratings_Bond: {n_issuers} corporate-bond issuers, monthly ratings 2014 on.", None),
        ("Colours: yellow = you may type here; light yellow = ticker or field name we guessed.", None),
    ]
    for row, (text, font) in enumerate(lines, start=1):
        sheet.cell(row=row, column=1, value=text).font = font or PLAIN
    sheet.column_dimensions["A"].width = 110


def settings(book: Workbook) -> None:
    sheet = book.create_sheet("Settings")
    rows = [("Start, weekly and daily history", dt.date(2022, 1, 1)), ("End", "=TODAY()"),
            ("Start, daily bonds and banks (TRACE ends 2025-12-31)", dt.date(2025, 12, 1)),
            ("Trading days expected from row 3", "=NETWORKDAYS(B3,B2)-10"),
            ("Weeks expected from row 1", "=INT((B2-B1)/7)"),
            ("Start, monthly ratings", dt.date(2014, 1, 1)),
            ("Months expected from row 6", "=(YEAR(B2)-YEAR(B6))*12+MONTH(B2)-MONTH(B6)"),
            ("Trading days expected from row 1", "=NETWORKDAYS(B1,B2)-9*(YEAR(B2)-YEAR(B1)+1)")]
    for row, (label, value) in enumerate(rows, start=1):
        sheet.cell(row=row, column=1, value=label).font = PLAIN
        cell = sheet.cell(row=row, column=2, value=value)
        is_input = row in (1, 2, 3, 6)
        cell.number_format = "yyyy-mm-dd" if is_input else "#,##0"
        cell.font = BLUE if is_input else PLAIN
        if is_input:
            cell.fill = INPUT
    sheet.column_dimensions["A"].width = 48
    sheet.column_dimensions["B"].width = 14


def bond_lookup(book: Workbook) -> None:
    sheet = book.create_sheet("BondLookup")
    bold(sheet, 1, 1, "Row 2: the fund. Row 3: a candidate field that may list its bonds (guess).")
    for i, ticker in enumerate(BDCS):
        for k, field in enumerate(CHAIN_FIELDS):
            col = 1 + (i * len(CHAIN_FIELDS) + k) * 2
            sheet.cell(row=2, column=col, value=f"{ticker} US Equity").font = BOLD
            sheet.cell(row=3, column=col, value=field).fill = GUESS
            letter = get_column_letter(col)
            sheet.cell(row=4, column=col, value=f"=BDS({letter}$2,{letter}3)").font = PLAIN
    sheet.freeze_panes = "A4"


def bond_terms(book: Workbook, notes: pd.DataFrame) -> int:
    """Returns the last row used, so the bond history sheets can reference every row."""
    sheet = book.create_sheet("BondTerms")
    heads = ["fund", "CUSIP", "security", *TERM_FIELDS]
    for column, value in enumerate(heads, start=1):
        bold(sheet, 1, column, value)
    rows = [(r.ticker, r.cusip) for r in notes.itertuples()] + [(None, None)] * EXTRA_ROWS
    for row, (ticker, cusip) in enumerate(rows, start=2):
        a = sheet.cell(row=row, column=1, value=ticker)
        b = sheet.cell(row=row, column=2, value=cusip)
        for cell in (a, b):
            cell.font = BLUE
            if ticker is None:
                cell.fill = INPUT
        # Use the /cusip/ form; if Bloomberg doesn't resolve it, fall back to "CUSIP Corp".
        probe = f'IFERROR(LEFT(BDP("/cusip/"&B{row},"NAME")&"",4),"#N/A")'
        sheet.cell(row=row, column=3,
                   value=f'=IF(B{row}="","",IF({probe}="#N/A",B{row}&" Corp","/cusip/"&B{row}))')
        for j, field in enumerate(TERM_FIELDS, start=4):
            sheet.cell(row=row, column=j,
                       value=f'=IF($C{row}="","",BDP($C{row},"{field}"))').font = PLAIN
    for letter, width in zip("ABC", (8, 12, 18)):
        sheet.column_dimensions[letter].width = width
    sheet.freeze_panes = "D2"
    return len(rows) + 1


def cds_lookup(book: Workbook) -> None:
    cds = book.create_sheet("CDS_Funds")
    for column, value in enumerate(["fund", "CDS_SPREAD_TICKER_5Y", "spread now", "use this"],
                                   start=1):
        bold(cds, 1, column, value)
    for row, ticker in enumerate(BDCS, start=2):
        cds.cell(row=row, column=1, value=f"{ticker} US Equity").font = PLAIN
        cds.cell(row=row, column=2, value=f'=BDP(A{row},"CDS_SPREAD_TICKER_5Y")').font = PLAIN
        cds.cell(row=row, column=3, value=f'=BDP(B{row}&" Corp","PX_LAST")').font = PLAIN
        cds.cell(row=row, column=4,
                 value=f'=IF(ISNUMBER(C{row}),B{row}&" Corp","")').font = PLAIN
    for letter, width in zip("ABCD", (18, 24, 12, 20)):
        cds.column_dimensions[letter].width = width


PART_A = {"Rates", "BondLookup", "BondTerms", "Bonds_Daily", "CDS_Funds", "CDS_Funds_Daily", "IV_Deep",
          "Fund_Weekly", "Banks_Fix"}


def access_test() -> None:
    """Two cells that worked in v4. Refresh this first: if they show #N/A Review, stop."""
    book = Workbook()
    sheet = book.active
    sheet.title = "Test"
    rows = [("Refresh this file first. If B2 or A6 shows an 'N/A Review' message, the account is still", None),
            ("blocked: do not open the big files. Type HELP HELP and ask when the limit resets.", None),
            ("SPX Index", '=BDP(A3,"NAME")'), ("", None), ("date", "PX_LAST"),
            ('=BDH(A3,B5,TODAY()-10,TODAY(),"Days=T")', None)]
    for row, (a, b) in enumerate(rows, start=1):
        sheet.cell(row=row, column=1, value=a).font = Font(name=FONT, bold=row <= 2)
        if b is not None:
            sheet.cell(row=row, column=2, value=b).font = Font(name=FONT)
    sheet["A3"].value, sheet["B3"].value = "SPX Index", '=BDP(A3,"NAME")'
    sheet.column_dimensions["A"].width = 90
    book.save(HERE / "bloomberg_access_test.xlsx")


def main() -> None:
    access_test()
    for part in ("a", "b"):
        build(part)


def build(part: str) -> None:
    keep = (lambda name: name in PART_A) if part == "a" else (lambda name: name not in PART_A)
    notes = known_notes()
    issuers = benchmark_issuers()
    book = Workbook()
    readme(book, len(notes), len(issuers))
    settings(book)
    start, end, recent, rating_start = ("Settings!$B$1", "Settings!$B$2", "Settings!$B$3",
                                        "Settings!$B$6")
    registry: list[tuple[str, int, str, str]] = []

    def add(name: str, heads, fields, begin: str, expected: str, options: str) -> None:
        if not keep(name):
            return
        sheet = book.create_sheet(name)
        for left, label in history_blocks(sheet, heads, fields, begin, end, options):
            registry.append((name, left, label if not label.startswith("=") else "", expected))

    rate_heads = [(sec, f'=BDP({get_column_letter(1 + i * 3)}1,"NAME")', not ok)
                  for i, (sec, _, ok) in enumerate(RATES)]
    add("Rates", rate_heads, ["PX_LAST"], start, "Settings!$B$8", '"Days=T"')

    if keep("BondLookup"):
        bond_lookup(book)
    last_row = bond_terms(book, notes)  # both parts: the bond history sheets read it
    bond_heads = [(f"=BondTerms!C{row}", f"=BondTerms!A{row}&\" \"&BondTerms!B{row}", False)
                  for row in range(2, last_row + 1)]
    add("Bonds_Weekly", bond_heads, BOND_FIELDS, start, "Settings!$B$5", '"Per=W"')
    add("Bonds_Daily", bond_heads, BOND_FIELDS, recent, "Settings!$B$4", '"Days=T"')

    if keep("CDS_Funds"):
        cds_lookup(book)
    cds_heads = [(f"=CDS_Funds!D{row}", f"BDC {t} CDS", False)
                 for row, t in enumerate(BDCS, start=2)]
    add("CDS_Funds_Daily", cds_heads, ["PX_LAST"], start, "Settings!$B$8", '"Days=T"')

    bdc_heads = [(f"{t} US Equity", f"BDC {t}", False) for t in BDCS]
    add("IV_Deep", bdc_heads, DEEP_IV, start, "Settings!$B$5", '"Per=W"')
    add("Fund_Weekly", bdc_heads, FUND_FIELDS, start, "Settings!$B$5", '"Per=W"')
    add("Banks_Fix", [(f"{t} US Equity", f"bank {t}", False) for t in FIX_BANKS], PRICE_FIELDS,
        recent, "Settings!$B$4", '"Days=T"')

    add("Ratings_Issuer", [(r.equity, f"issuer {r.equity}", False) for r in issuers.itertuples()],
        ISSUER_RATING_FIELDS, rating_start, "Settings!$B$7", '"Per=M"')
    add("Ratings_Bond", [(f"{r.cusip} Corp", f"issuer {r.equity}", False)
                         for r in issuers.itertuples()],
        BOND_RATING_FIELDS, rating_start, "Settings!$B$7", '"Per=M"')

    guessed = {*DEEP_IV[:1], *ISSUER_RATING_FIELDS, "EQY_DVD_YLD_12M"}
    for name in ("IV_Deep", "Ratings_Issuer", "Fund_Weekly"):
        if name not in book.sheetnames:
            continue
        for cell in book[name][3]:
            if cell.value in guessed:
                cell.fill = GUESS

    checks(book, registry)
    for sheet in book.worksheets:
        for row in sheet.iter_rows():
            for cell in row:
                if cell.value is not None and cell.font.name != FONT:
                    cell.font = Font(name=FONT, bold=cell.font.bold, color=cell.font.color)
    out = HERE / f"bloomberg_pull_v5{part}.xlsx"
    book.save(out)
    print(f"wrote {out.name}: {', '.join(book.sheetnames)}; {len(notes)} known notes, "
          f"{len(issuers)} benchmark issuers, {len(registry)} history blocks")


if __name__ == "__main__":
    main()
