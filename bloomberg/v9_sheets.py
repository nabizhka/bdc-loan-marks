"""The fund, bank and market sheets of bloomberg_pull_v9.xlsx (see build_excel_v9.py)."""
from __future__ import annotations

from pathlib import Path

import pandas as pd
from openpyxl import Workbook
from openpyxl.utils import get_column_letter

from build_excel_v4 import BDCS, BLUE, BOLD, GREY, INPUT, PLAIN, bank_table, bold, history_blocks
from build_excel_v6 import OVERRIDE

HERE = Path(__file__).resolve().parent
ANALYSIS = HERE.parent
SNAP = ANALYSIS / "data" / "snapshots" / "survival-corps" / "pivot"
PANELS = ANALYSIS / "data" / "panels" / "mf772"
QUARTERS = [f"{y}{md}" for y in range(2022, 2027) for md in ("0331", "0630", "0930", "1231")
            if f"{y}{md}" <= "20260930"]
EQUITY_RATINGS = ["RTG_SP_LT_LC_ISSUER_CREDIT", "RTG_MDY_ISSUER", "RTG_MDY_SEN_UNSECURED_DEBT",
                  "RTG_FITCH_LT_ISSUER_DEFAULT"]
NOTE_RATINGS = ["RTG_SP", "RTG_MOODY", "RTG_FITCH"]
DVD_COLS = ["Declared Date", "Ex-Date", "Record Date", "Payable Date", "Dividend Amount",
            "Dividend Frequency", "Dividend Type"]
QUARTER_FIELDS = ["IS_INT_EXPENSE", "BS_CASH_NEAR_CASH_ITEM", "BS_ST_BORROW", "BS_LT_BORROW",
                  "EQY_DPS"]
SHORT_FIELDS = ["SHORT_INT", "SHORT_INT_RATIO"]
BACKFILL = [("CFG", "CCFG1U5 Corp"), ("FCNCA", "CFCNCA1U5 Corp"), ("HBAN", "CHBAN1U5 Corp"),
            ("KEY", "CKEY1U5 Corp"), ("MTB", "CMTB1U5 Corp"), ("TFC", "CTFC1U5 Corp"),
            ("TFC", "CBBT1U5 Corp")]  # generic 5-year tickers, guessed from CBAC1U5 / CJPM1U5
TCBI_FIELDS = ["NAME", "TICKER_AND_EXCH_CODE", "MARKET_STATUS", "PX_LAST", "LAST_UPDATE_DT",
               "ID_BB_GLOBAL", "EQY_PRIM_EXCH"]
# (security, what it is, confirmed?) daily PX_LAST from 2013
CREDIT = [("LUACOAS Index", "Bloomberg US Corporate (IG) OAS", True),
          ("LF98OAS Index", "Bloomberg US Corporate High Yield OAS", True),
          ("LUACTRUU Index", "Bloomberg US Corporate (IG) total return", True),
          ("LF98TRUU Index", "Bloomberg US Corporate High Yield total return", True),
          ("CDX IG CDSI GEN 5Y Corp", "CDX North America IG 5-year, spread", False),
          ("CDX HY CDSI GEN 5Y SPRD Corp", "CDX North America HY 5-year, spread", False),
          ("CDX HY CDSI GEN 5Y PRC Corp", "CDX North America HY 5-year, price", False),
          ("MOVE Index", "ICE BofA MOVE (Treasury implied vol)", True),
          ("SPBDAL Index", "Morningstar LSTA US Leveraged Loan Index, from 2013", True),
          ("CDLITR Index", "Cliffwater Direct Lending Index (guess; quarterly)", False)]


def _snap(name: str) -> pd.DataFrame:
    return pd.read_parquet(sorted(SNAP.glob(f"{name}_*_v001.parquet"))[-1])


def rating_notes(nt: pd.DataFrame) -> list[tuple[str, str]]:
    """One note per fund for the agencies' grades: for a listed fund the note with the most
    priced weeks among those maturing after 2027; for a non-traded fund its earliest registered
    note still outstanding after 2027 (the longest record of grades)."""
    fn = pd.read_parquet(PANELS / "fund_note_week.parquet", columns=["ticker", "cusip", "maturity"])
    fn = fn[pd.to_datetime(fn["maturity"]) > "2027-12-31"]
    top = (fn.groupby(["ticker", "cusip"]).size().rename("weeks").reset_index()
           .sort_values(["weeks", "cusip"], ascending=[False, True]).drop_duplicates("ticker"))
    out = [(t, c) for t, c in zip(top["ticker"], top["cusip"], strict=True) if t in BDCS]
    live = nt[(nt["mtrty_dt"] > "2027-12-31")].sort_values(["reg_s", "registered", "stdt"],
                                                          ascending=[True, False, True])
    out += list(live.drop_duplicates("fund")[["fund", "cusip_id"]].itertuples(index=False,
                                                                              name=None))
    return sorted(out)


def fund_ratings(book: Workbook, nt: pd.DataFrame) -> int:
    """A security, B fund, C route, D field, then one as-of date per column (YYYYMMDD in row 1)."""
    sheet = book.create_sheet("Fund_Ratings")
    for j, head in enumerate(["security", "fund", "route", "field"], start=1):
        bold(sheet, 1, j, head)
    for j, date in enumerate(QUARTERS, start=5):
        bold(sheet, 1, j, date)
    rows = [(f"{t} US Equity", t, "equity", f) for t in BDCS for f in EQUITY_RATINGS]
    rows += [(f"{c} Corp", t, "note", f) for t, c in rating_notes(nt) for f in NOTE_RATINGS]
    for r, values in enumerate(rows, start=2):
        for j, value in enumerate(values, start=1):
            sheet.cell(row=r, column=j, value=value).font = PLAIN
        for j in range(5, 5 + len(QUARTERS)):
            col = get_column_letter(j)
            sheet.cell(row=r, column=j, value=f'=BDP($A{r},$D{r},"{OVERRIDE}",{col}$1)').font = PLAIN
    sheet.freeze_panes = "E2"
    for letter, width in zip("ABCD", (18, 8, 8, 30), strict=True):
        sheet.column_dimensions[letter].width = width
    return len(rows)


def dividends(book: Workbook) -> None:
    """One BDS per fund, 8 columns apart: row 1 security, row 3 our headers, BDS from row 4."""
    sheet = book.create_sheet("Dividends")
    for i, t in enumerate(BDCS):
        left = 1 + i * (len(DVD_COLS) + 1)
        anchor = get_column_letter(left)
        sheet.cell(row=1, column=left, value=f"{t} US Equity").font = BOLD
        sheet.cell(row=2, column=left, value=f"dividends {t}").font = GREY
        for j, head in enumerate(DVD_COLS):
            bold(sheet, 3, left + j, head)
        sheet.cell(row=4, column=left, value=(f'=BDS(${anchor}$1,"DVD_HIST_ALL","DVD_START_DT",'
                                              f'"20210101","DVD_END_DT","20261231")')).font = PLAIN
    sheet.freeze_panes = "A4"


def quarterly(book: Workbook, registry: list) -> None:
    heads = [(f"{t} US Equity", f"fund {t}", False) for t in BDCS]
    sheet = book.create_sheet("Fund_Quarterly2")
    for left, label in history_blocks(sheet, heads, QUARTER_FIELDS, "Settings!$B$8",
                                      "Settings!$B$3", '"Per=Q"'):
        registry.append(("Fund_Quarterly2", left, label, "Settings!$B$9"))
    sheet = book.create_sheet("Fund_Short")
    for left, label in history_blocks(sheet, heads, SHORT_FIELDS, "Settings!$B$1",
                                      "Settings!$B$3", '"Per=M"'):
        registry.append(("Fund_Short", left, label, "Settings!$B$12"))


def bank_cds(book: Workbook, registry: list) -> int:
    """Look up the CDS ticker of every active bank we have no CDS for; weekly history where it
    resolves (a bank with no CDS shows an error block, which is fine)."""
    have = set()
    for name in ("bbg_v3_cds_daily", "bbg_v4_cds_banks"):
        have |= set(_snap(name)["security"].str.split().str[0])
    banks = bank_table()
    banks = banks[banks["active"] & ~banks["ticker"].isin(have | {"BK", "BNY"})]
    look = book.create_sheet("Bank_CDS")
    for j, head in enumerate(["bank", "equity", "CDS_SPREAD_TICKER_5Y", "security"], start=1):
        bold(look, 1, j, head)
    for r, t in enumerate(banks["ticker"], start=2):
        look.cell(row=r, column=1, value=t).font = PLAIN
        look.cell(row=r, column=2, value=f"{t} US Equity").font = PLAIN
        look.cell(row=r, column=3, value=f'=BDP(B{r},"CDS_SPREAD_TICKER_5Y")').font = PLAIN
        look.cell(row=r, column=4,
                  value=f'=IF(ISERROR(C{r}),"none",IF(LEFT(C{r}&" ",1)="#","none",C{r}&" Corp"))')
    for letter, width in zip("ABCD", (8, 16, 22, 18), strict=True):
        look.column_dimensions[letter].width = width
    hist = book.create_sheet("Bank_CDS_Hist")
    heads = [(f"=Bank_CDS!$D${r}", f"bank {t} CDS", False)
             for r, t in enumerate(banks["ticker"], start=2)]
    for left, label in history_blocks(hist, heads, ["PX_LAST"], "Settings!$B$1", "Settings!$B$3",
                                      '"Per=W"'):
        registry.append(("Bank_CDS_Hist", left, label, "Settings!$B$4"))
    back = book.create_sheet("Bank_CDS_Back")
    heads = [(sec, f"bank {t} CDS back-fill", True) for t, sec in BACKFILL]
    for left, label in history_blocks(back, heads, ["PX_LAST"], "Settings!$B$1", "Settings!$B$10",
                                      '"Per=W"'):
        registry.append(("Bank_CDS_Back", left, label, "Settings!$B$11"))
    return len(banks)


def tcbi(book: Workbook, registry: list) -> None:
    check = book.create_sheet("TCBI_Check")
    forms = ["TCBI US Equity", "TCBI UW Equity", "TCBI UQ Equity"]
    bold(check, 1, 1, "security")
    for j, field in enumerate(TCBI_FIELDS, start=2):
        bold(check, 1, j, field)
    for r, form in enumerate(forms, start=2):
        check.cell(row=r, column=1, value=form).font = PLAIN
        for j, field in enumerate(TCBI_FIELDS, start=2):
            check.cell(row=r, column=j, value=f'=BDP($A{r},"{field}")').font = PLAIN
    bold(check, 7, 1, "Type a working TCBI security here (from TCBI <GO>):")
    typed = check["B7"]
    typed.value, typed.font, typed.fill = "TCBI US Equity", BLUE, INPUT
    check.column_dimensions["A"].width = 48
    sheet = book.create_sheet("TCBI")
    heads = [("TCBI US Equity", "bank TCBI price only", False),
             ("TCBI UW Equity", "bank TCBI on Nasdaq", False),
             ('="/bbgid/"&TCBI_Check!$G$2', "bank TCBI by Bloomberg ID", False),
             ("=TCBI_Check!$B$7", "bank TCBI (typed security)", False)]
    for left, label in history_blocks(sheet, heads, ["PX_LAST", "CUR_MKT_CAP"], "Settings!$B$2",
                                      "Settings!$B$3", '"Days=T"'):
        registry.append(("TCBI", left, label, "Settings!$B$5"))


def credit_market(book: Workbook, registry: list) -> int:
    sheet = book.create_sheet("Credit_Market")
    heads = [(sec, label, not ok) for sec, label, ok in CREDIT]
    for left, label in history_blocks(sheet, heads, ["PX_LAST"], "Settings!$B$6", "Settings!$B$3",
                                      '"Days=T"'):
        registry.append(("Credit_Market", left, label, "Settings!$B$7"))
    return len(CREDIT)
