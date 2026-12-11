"""Write bloomberg_pull_v3.xlsx: the Bloomberg access test for the private-credit project (2026-11-19).

    python bloomberg/build_excel_v3.py

Answers one question before we ask the library for OptionMetrics or Markit: does the Questrom
terminal already carry what we need?
  FieldCheck   does each option-vol / CDS / price field exist (BDP on IBM as a control, and ARCC)
  OptionChain  every listed option on 4 BDCs today, with bid, ask, implied vol, delta, open interest
  IV_Weekly    implied vol at 90% / 100% moneyness, 3-6-12 months, weekly 2022 to today, 24 BDCs
  IV_Deep      the deep out-of-the-money candidates (80% moneyness, 25 and 10 delta puts), same span
  CDS_Lookup   find the 5-year CDS ticker for big banks and the BDCs, and test it
  CDS_Daily    daily 5-year CDS spread 2022 to today, for whichever lookup worked
  Prices_2026  daily price, total return, market cap Dec 2025 to today (CRSP stops at 2025-12-31)
  Market       S&P 500, bank indexes and the BDC ETF, daily 2022 to today

No licensed data goes in; every input is a public ticker. Field names that are guesses are marked.
"""
from __future__ import annotations

import datetime as dt
from pathlib import Path

from openpyxl import Workbook
from openpyxl.styles import Font, PatternFill
from openpyxl.utils import get_column_letter

HERE = Path(__file__).resolve().parent
BOLD = Font(bold=True)
GUESS = PatternFill("solid", fgColor="FFF2CC")
# The 24 listed BDCs in our SEC loan data and CRSP pull.
BDCS = ["ARCC", "BBDC", "BXSL", "CCAP", "CGBD", "CSWC", "FDUS", "FSK", "GBDC", "GSBD", "HTGC",
        "KBDC", "MAIN", "MFIC", "MSDL", "NMFC", "OBDC", "OCSL", "PFLT", "PSEC", "SLRC", "TCPC",
        "TRIN", "TSLX"]
CHAIN_BDCS = ["ARCC", "FSK", "OBDC", "MAIN"]
BANKS = ["JPM", "BAC", "C", "WFC", "GS", "MS", "JEF", "UBS", "BCS", "FITB", "USB", "PNC", "TFC",
         "COF", "SCHW", "BK", "STT", "MTB", "HBAN", "RF", "KEY", "CFG", "ZION", "CMA", "WAL",
         "EWBC", "FHN", "SNV", "WBS", "BOKF", "WTFC", "CFR", "PNFP", "VLY", "ONB", "COLB",
         "FNB", "ASB", "BPOP", "SSB"]
CDS_BANKS = ["JPM", "BAC", "C", "WFC", "GS", "MS", "JEF", "UBS", "BCS", "COF", "USB", "PNC",
             "TFC", "SCHW", "BK", "STT", "FITB", "KEY", "CFG", "HBAN"]
MARKET = ["SPX Index", "BKX Index", "KRX Index", "BIZD US Equity"]
KNOWN_IV = ["PX_LAST", "3MTH_IMPVOL_100.0%MNY_DF", "3MTH_IMPVOL_90.0%MNY_DF",
            "6MTH_IMPVOL_100.0%MNY_DF", "6MTH_IMPVOL_90.0%MNY_DF",
            "12MTH_IMPVOL_100.0%MNY_DF", "12MTH_IMPVOL_90.0%MNY_DF"]
DEEP_IV = ["3MTH_IMPVOL_80.0%MNY_DF", "3MTH_PUT_IMP_VOL_25DELTA_DFLT",
           "3MTH_PUT_IMP_VOL_10DELTA_DFLT", "HIST_PUT_IMP_VOL"]
CHAIN_FIELDS = ["OPT_PUT_CALL", "OPT_STRIKE_PX", "OPT_EXPIRE_DT", "PX_BID", "PX_ASK", "IVOL_MID",
                "DELTA_MID", "OPEN_INT", "VOLUME"]
CHAIN_ROWS = 400
# (field, worked on the 18 Nov pull?, what it is). Tested on IBM and on ARCC.
OPTION_FIELDS = [
    ("3MTH_IMPVOL_100.0%MNY_DF", True, "3-month implied vol at the money"),
    ("3MTH_IMPVOL_90.0%MNY_DF", True, "3-month implied vol, strike 90% of spot"),
    ("3MTH_IMPVOL_95.0%MNY_DF", False, "95% of spot"),
    ("3MTH_IMPVOL_80.0%MNY_DF", False, "80% of spot. Was 'Invalid Field' on 18 Nov; retest"),
    ("3MTH_IMPVOL_80%MNY_DF", False, "80% without the .0"),
    ("3MTH_IMPVOL_110.0%MNY_DF", False, "110% of spot (call side, control)"),
    ("30DAY_IMPVOL_100.0%MNY_DF", False, "30-day at the money"),
    ("30DAY_IMPVOL_90.0%MNY_DF", False, "30-day, 90% of spot"),
    ("1M_PUT_IMP_VOL_25DELTA_DFLT", False, "1-month 25-delta put"),
    ("3MTH_PUT_IMP_VOL_25DELTA_DFLT", False, "3-month 25-delta put"),
    ("3MTH_PUT_IMP_VOL_10DELTA_DFLT", False, "3-month 10-delta put (deep)"),
    ("HIST_PUT_IMP_VOL", False, "put implied vol, Bloomberg default"),
    ("HIST_CALL_IMP_VOL", False, "call implied vol, Bloomberg default"),
    ("OPEN_INT_TOTAL_PUT", False, "total put open interest (are options traded at all?)"),
    ("OPEN_INT_TOTAL_CALL", False, "total call open interest"),
    ("VOLATILITY_30D", False, "30-day historical vol (control, should always work)"),
    ("DAY_TO_DAY_TOT_RETURN_GROSS_DVDS", False, "daily total return incl. dividends"),
    ("CUR_MKT_CAP", False, "market cap"),
    ("BOOK_VAL_PER_SH", False, "book value per share (BDC NAV check)"),
]
CDS_CHECKS = [
    ("CDS_SPREAD_TICKER_5Y", "JPM US Equity", "JPMorgan's 5-year CDS ticker"),
    ("CDS_SPREAD_TICKER_5Y", "ARCC US Equity", "Ares Capital's 5-year CDS ticker, if one exists"),
    ("PX_LAST", "JPM CDS USD SR 5Y D14 Corp", "guessed CDS ticker form, spread now"),
    ("NAME", "JPM CDS USD SR 5Y D14 Corp", "same, should name the contract"),
]


def bold(sheet, row: int, column: int, value: str) -> None:
    sheet.cell(row=row, column=column, value=value).font = BOLD


def history_blocks(sheet, securities: list[str], fields: list[str], start: str, end: str,
                   options: str, guess: bool = False) -> None:
    """Side-by-side BDH blocks: row 1 security, row 2 fields (editable), BDH from row 3."""
    width = len(fields) + 1
    for i, security in enumerate(securities):
        left = 1 + i * (width + 1)
        bold(sheet, 1, left, security)
        for j, field in enumerate(fields):
            cell = sheet.cell(row=2, column=left + 1 + j, value=field)
            cell.font = BOLD
            if guess:
                cell.fill = GUESS
        first, last = get_column_letter(left + 1), get_column_letter(left + len(fields))
        anchor = get_column_letter(left)
        sheet.cell(row=3, column=left,
                   value=f"=BDH(${anchor}$1,{first}$2:{last}$2,{start},{end},{options})")


def readme(book: Workbook) -> None:
    sheet = book.active
    sheet.title = "README"
    lines = [
        "MF772 private credit: Bloomberg access test (built 19 Nov 2026).",
        "Goal: find out whether this terminal has the option and CDS data before we ask the library",
        "for OptionMetrics or Markit. #N/A results are useful too: they tell us what's missing.",
        "",
        "1. Log in to the Terminal, open this file in Excel, check the Bloomberg tab is on the ribbon.",
        "2. Refresh ONE SHEET AT A TIME, in tab order: click the sheet, Bloomberg > Refresh > Refresh Worksheet.",
        "   Wait until no cell says '#N/A Requesting Data...', then save. Then the next sheet.",
        "3. Before IV_Deep, look at FieldCheck. If a field there says 'Invalid Field', type FLDS <GO> in the",
        "   Terminal, search IMPVOL, then PUT IMP VOL, and screenshot both lists. You can type a correct",
        "   field name into the yellow header cells on IV_Deep and refresh again; the formulas read the header.",
        "4. CDS: on the Terminal, type JPM US Equity CDSD <GO> (or CDSW) and screenshot it. Then try",
        "   ARCC US Equity CDSD <GO>. That shows whether a BDC has a quoted CDS at all.",
        "5. Options: type ARCC US Equity OMON <GO> and screenshot the far-below-spot puts.",
        "   Then ARCC US Equity OVDV <GO> and screenshot the surface (does it go below 90%?).",
        "6. Refresh CDS_Daily only after CDS_Lookup has finished (it uses the ticker found there).",
        "7. If Bloomberg shows a data-limit warning: stop, save, bring back what you have.",
        "8. Bring back the saved .xlsx as it is plus the screenshots. No need to export CSV.",
        "",
        "Rough size: FieldCheck ~45 cells; OptionChain up to 4 x 400 contracts x 9 fields;",
        "IV_Weekly + IV_Deep ~70k points; CDS_Daily ~50k; Prices_2026 ~25k; Market ~12k.",
        "Yellow cells are field names we guessed. Settings holds the dates every sheet uses.",
    ]
    for row, text in enumerate(lines, start=1):
        sheet.cell(row=row, column=1, value=text)
    sheet["A1"].font = BOLD
    sheet.column_dimensions["A"].width = 105


def settings(book: Workbook) -> None:
    sheet = book.create_sheet("Settings")
    rows = [("start (history)", dt.date(2022, 1, 1)), ("end", "=TODAY()"),
            ("start (2026 prices, one month overlap with CRSP)", dt.date(2025, 12, 1))]
    for row, (label, value) in enumerate(rows, start=1):
        sheet.cell(row=row, column=1, value=label)
        cell = sheet.cell(row=row, column=2, value=value)
        cell.number_format = "yyyy-mm-dd"
    sheet.column_dimensions["A"].width = 48
    sheet.column_dimensions["B"].width = 14


def field_check(book: Workbook) -> None:
    sheet = book.create_sheet("FieldCheck")
    for column, value in enumerate(["field", "IBM US Equity", "ARCC US Equity", "worked 18 Nov",
                                    "what it is"], start=1):
        bold(sheet, 1, column, value)
    for row, (field, worked, why) in enumerate(OPTION_FIELDS, start=2):
        cell = sheet.cell(row=row, column=1, value=field)
        if not worked:
            cell.fill = GUESS
        sheet.cell(row=row, column=2, value=f"=BDP($B$1,$A{row})")
        sheet.cell(row=row, column=3, value=f"=BDP($C$1,$A{row})")
        sheet.cell(row=row, column=4, value="yes" if worked else "untested / failed")
        sheet.cell(row=row, column=5, value=why)
    top = len(OPTION_FIELDS) + 3
    for column, value in enumerate(["field", "security", "value now", "what it is"], start=1):
        bold(sheet, top, column, value)
    for row, (field, security, why) in enumerate(CDS_CHECKS, start=top + 1):
        sheet.cell(row=row, column=1, value=field).fill = GUESS
        sheet.cell(row=row, column=2, value=security)
        sheet.cell(row=row, column=3, value=f"=BDP(B{row},A{row})")
        sheet.cell(row=row, column=4, value=why)
    for letter, width in zip("ABCDE", (36, 28, 28, 18, 52)):
        sheet.column_dimensions[letter].width = width


def option_chain(book: Workbook) -> None:
    sheet = book.create_sheet("OptionChain")
    width = len(CHAIN_FIELDS) + 1
    for i, ticker in enumerate(CHAIN_BDCS):
        left = 1 + i * (width + 1)
        anchor = get_column_letter(left)
        bold(sheet, 1, left, f"{ticker} US Equity")
        bold(sheet, 2, left, "contract")
        sheet.cell(row=3, column=left, value=f'=BDS(${anchor}$1,"OPT_CHAIN")')
        for j, field in enumerate(CHAIN_FIELDS):
            column = left + 1 + j
            letter = get_column_letter(column)
            bold(sheet, 2, column, field)
            for row in range(3, 3 + CHAIN_ROWS):
                sheet.cell(row=row, column=column,
                           value=f'=IF(${anchor}{row}="","",BDP(${anchor}{row},{letter}$2))')


def cds(book: Workbook) -> None:
    look = book.create_sheet("CDS_Lookup")
    heads = ["equity", "CDS_SPREAD_TICKER_5Y", "spread: lookup + ' Corp'",
             "spread: lookup + ' Curncy'", "guessed ticker", "spread: guessed", "use this ticker"]
    for column, value in enumerate(heads, start=1):
        bold(look, 1, column, value)
    names = [f"{t} US Equity" for t in CDS_BANKS + BDCS]
    for row, (name, ticker) in enumerate(zip(names, CDS_BANKS + BDCS), start=2):
        look.cell(row=row, column=1, value=name)
        look.cell(row=row, column=2, value=f'=BDP(A{row},"CDS_SPREAD_TICKER_5Y")')
        look.cell(row=row, column=3, value=f'=BDP(B{row}&" Corp","PX_LAST")')
        look.cell(row=row, column=4, value=f'=BDP(B{row}&" Curncy","PX_LAST")')
        look.cell(row=row, column=5, value=f"{ticker} CDS USD SR 5Y D14 Corp")
        look.cell(row=row, column=6, value=f'=BDP(E{row},"PX_LAST")')
        look.cell(row=row, column=7, value=(f'=IF(ISNUMBER(C{row}),B{row}&" Corp",IF(ISNUMBER(D{row}),'
                                            f'B{row}&" Curncy",IF(ISNUMBER(F{row}),E{row},"none")))'))
    for letter, width in zip("ABCDEFG", (18, 24, 22, 22, 30, 16, 30)):
        look.column_dimensions[letter].width = width

    daily = book.create_sheet("CDS_Daily")
    for i, name in enumerate(names):
        left = 1 + i * 3
        anchor, field = get_column_letter(left), get_column_letter(left + 1)
        bold(daily, 1, left, name)
        daily.cell(row=2, column=left, value=f"=CDS_Lookup!G{i + 2}")
        bold(daily, 2, left + 1, "PX_LAST")
        daily.cell(row=3, column=left,
                   value=(f'=BDH(${anchor}$2,{field}$2,Settings!$B$1,Settings!$B$2,'
                          f'"Days=T")'))


def main() -> None:
    book = Workbook()
    readme(book)
    settings(book)
    field_check(book)
    option_chain(book)
    start, end, recent = "Settings!$B$1", "Settings!$B$2", "Settings!$B$3"
    equities = [f"{t} US Equity" for t in BDCS]
    history_blocks(book.create_sheet("IV_Weekly"), equities, KNOWN_IV, start, end, '"Per=W"')
    history_blocks(book.create_sheet("IV_Deep"), equities, DEEP_IV, start, end, '"Per=W"', guess=True)
    cds(book)
    prices = book.create_sheet("Prices_2026")
    history_blocks(prices, equities + [f"{t} US Equity" for t in BANKS],
                   ["PX_LAST", "DAY_TO_DAY_TOT_RETURN_GROSS_DVDS", "CUR_MKT_CAP"],
                   recent, end, '"Days=T"')
    history_blocks(book.create_sheet("Market"), MARKET,
                   ["PX_LAST", "DAY_TO_DAY_TOT_RETURN_GROSS_DVDS"], start, end, '"Days=T"')
    out = HERE / "bloomberg_pull_v3.xlsx"
    book.save(out)
    print(f"wrote {out.name}: {', '.join(book.sheetnames)}")


if __name__ == "__main__":
    main()
