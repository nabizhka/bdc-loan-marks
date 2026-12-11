"""Write bloomberg_pull_v9.xlsx, the last Bloomberg visit (2026-11-21).

    python bloomberg/build_excel_v9.py

What v7 and v8 left open, and everything else the study could still want from the terminal.
Sheets run in priority order, so if the terminal hits its cap, what's done is the part we need.

1. Notes the v8 spill lost. Prospect's BQL list (several hundred retail notes) spilled down over
   the next 12 funds' blocks in v8's List sheet, so MAIN, HTGC, TSLX, GSBD, BBDC, OCSL, NMFC, CGBD,
   TCPC, SLRC and CSWC had no new notes kept. v7's BondList (one column block per fund) listed
   them with Bloomberg IDs, so they go in as fixed rows. Prospect gets its own sheet with room
   for 3,000 rows; only its notes of $50m or more that we don't hold are priced.
2. The non-traded funds' notes, by CUSIP from TRACE's master file
   (scripts/pivot_nontraded_notes_master.py): the only market price those funds have. Where a
   bond has several CUSIPs (144A, Reg S, registered; same fund, coupon and maturity), only the
   one TRACE has carried longest is priced.
3. Fund credit ratings at 19 quarter-ends: issuer fields on each listed fund's equity, and the
   agencies' grades of one note per fund (listed and non-traded), via the as-of override that
   worked in v6.
4. Dividend history per listed fund (BDS DVD_HIST_ALL), quarterly interest expense, cash and
   borrowings, and monthly short interest.
5. Bank CDS: the 5-year CDS ticker for every bank not already covered, with weekly history for
   those that resolve; and guessed generic tickers for the six banks whose CDS starts May 2024.
6. TCBI: its name resolves but v7's 2026 history came back empty, so a few checks.
7. Credit market series from 2013 that FRED no longer carries before Nov 2023 (Bloomberg IG and
   HY OAS and returns), CDX IG and HY, the MOVE index, and the LSTA loan index from 2013.
Gitignored: it holds TRACE CUSIPs.
"""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
from openpyxl import Workbook

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from build_excel_v4 import BOLD, FONT, GREEN, PLAIN, Font, bold, checks, history_blocks  # noqa: E402
from build_excel_v5 import BOND_FIELDS, TERM_FIELDS  # noqa: E402
from build_excel_v8 import NAMES  # noqa: E402
from v9_sheets import bank_cds, credit_market, dividends, fund_ratings, quarterly, tcbi  # noqa: E402

ANALYSIS = HERE.parent
SNAP = ANALYSIS / "data" / "snapshots" / "survival-corps" / "pivot"
PANELS = ANALYSIS / "data" / "panels" / "mf772"
PSEC_SLOTS = 25
PSEC_ROWS = 3000
PSEC_MIN = 50_000_000  # Prospect's retail notes are $1m to $20m each; its market notes are larger
SETTINGS = [("Start weekly", "=DATE(2022,1,1)", "d"), ("Start daily", "=DATE(2025,12,1)", "d"),
            ("End", "=TODAY()", "d"), ("Weeks expected", "=INT((B3-B1)/7)-4", "n"),
            ("Days expected", "=NETWORKDAYS(B2,B3)-10", "n"),
            ("Start, credit market", "=DATE(2013,1,1)", "d"),
            ("Days expected, credit market", "=NETWORKDAYS(B6,B3)-90", "n"),
            ("Start quarterly", "=DATE(2021,10,1)", "d"),
            ("Quarters expected", "=INT((B3-B8)/91.3)-2", "n"),
            ("End, CDS back-fill", "=DATE(2024,6,30)", "d"),
            ("Weeks expected, back-fill", "=INT((B10-B1)/7)-4", "n"),
            ("Months expected", "=INT((B3-B1)/30.4)-2", "n")]


def snap(name: str) -> pd.DataFrame:
    return pd.read_parquet(sorted(SNAP.glob(f"{name}_*_v001.parquet"))[-1])


def fix_notes() -> pd.DataFrame:
    """v7 BondList rows flagged new whose fund's v8 list was overwritten (not PSEC, not already in
    v8 Terms), kept only when the issuer name is the fund's own."""
    bl, terms = snap("bbg_v7_bondlist"), snap("bbg_v8_terms")
    bl = bl[(bl["new"] == "True") & (bl["fund"] != "PSEC") & ~bl["security"].isin(terms["security"])]
    own = [any(n in str(name).upper() for n in NAMES[f]) for f, name in zip(bl["fund"], bl["name"],
                                                                         strict=True)]
    return bl[own][["fund", "id", "security", "cusip"]].reset_index(drop=True)


def nontraded_notes() -> pd.DataFrame:
    m = snap("trace_master_nontraded")
    m = m[(m["mtrty_dt"] >= "2022-01-01") & (m["cnvrb_fl"] == "N")].copy()
    m["registered"] = m["ind_144a"] == "N"
    # one CUSIP per bond: a US one (a Reg S CUSIP starts with a letter) that TRACE has carried
    # longest, since a registered twin is often issued months after its 144A note
    m["reg_s"] = m["cusip_id"].str[0].str.isalpha()
    m = m.sort_values(["fund", "cpn_rt", "mtrty_dt", "reg_s", "stdt", "registered"],
                      ascending=[True, True, True, True, True, False])
    return m.drop_duplicates(["fund", "cpn_rt", "mtrty_dt"]).sort_values(["fund", "mtrty_dt"])


def readme(book: Workbook, n_fix: int, n_nt: int) -> None:
    sheet = book.active
    sheet.title = "README"
    lines = [("MF772: Bloomberg pull v9 (built 21 Nov 2026). The last visit: refresh one sheet at a "
              "time, in tab order, and save after each.", BOLD), ("", None),
             (f"1. PSEC_List, then Terms, Notes_Weekly, Notes_Daily. {n_fix} notes v8 missed, plus up", None),
             (f"   to {PSEC_SLOTS} of Prospect's larger notes. Slots B1 counts the Prospect notes kept.", None),
             (f"2. NT_Terms, then NT_Weekly: {n_nt} notes of the non-traded funds, weekly from 2022.", None),
             ("3. Fund_Ratings (as-of grades, 19 quarter-ends). Dividends. Fund_Quarterly2. Fund_Short.", None),
             ("4. Bank_CDS (lookups), then Bank_CDS_Hist, then Bank_CDS_Back (guessed tickers, yellow).", None),
             ("5. TCBI_Check, then TCBI. If none of the TCBI blocks fills, type TCBI US Equity <GO>,", None),
             ("   then HP <GO>, and note what the screen says (a delisting or a ticker change).", None),
             ("6. Credit_Market. Yellow tickers are guesses; a wrong one just shows an error.", None),
             ("Expected blanks: notes issued after 2022 start late and show 'short' on Checks;", None),
             ("Prospect slots past the last kept note show 'empty'; most banks have no CDS ticker.", None),
             ("If any cell says 'N/A Review', stop and save: this login hit its data limit.", None),
             ("Save as out/bloomberg_pull_v9_filled.xlsx (the plain name works too).", None)]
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
    sheet.column_dimensions["B"].width = 14


def known_sheet(book: Workbook) -> int:
    notes = pd.read_parquet(PANELS / "fund_note_week.parquet", columns=["cusip"])
    have = sorted(set(notes["cusip"].dropna().astype(str)))
    sheet = book.create_sheet("Known")
    bold(sheet, 1, 1, "CUSIP already in fund_note_week")
    for row, cusip in enumerate(have, start=2):
        sheet.cell(row=row, column=1, value=cusip).font = PLAIN
    return len(have)


def psec_list(book: Workbook) -> None:
    """BQL spills ID, name, cpn, maturity into B:E; F:G ask CUSIP and amount; J keeps a note of
    PSEC_MIN or more that we don't hold, maturing after 2022; K numbers the kept rows."""
    sheet = book.create_sheet("PSEC_List")
    heads = ["fund", "BQL: ID", "name()", "cpn()", "maturity()", "ID_CUSIP", "AMT_OUTSTANDING",
             "held already", "in window", "keep", "kept no."]
    for j, head in enumerate(heads, start=1):
        bold(sheet, 1, j, head)
    sheet["B2"] = "=BQL(\"bonds('PSEC US Equity')\",\"name(),cpn(),maturity()\")"
    for r in range(2, 2 + PSEC_ROWS):
        sheet[f"A{r}"] = "PSEC"  # the ingest reads rows by column A
        bond = f'LEN(B{r}&"")>=6'
        sheet[f"F{r}"] = f'=IF({bond},IFERROR(BDP(B{r},"ID_CUSIP"),""),"")'
        sheet[f"G{r}"] = f'=IF({bond},IFERROR(BDP(B{r},"AMT_OUTSTANDING"),""),"")'
        sheet[f"H{r}"] = f'=AND(F{r}<>"",COUNTIF(Known!$A:$A,F{r})>0)'
        sheet[f"I{r}"] = f"=IF(ISNUMBER(E{r}),E{r}>=DATE(2022,1,1),TRUE)"
        sheet[f"J{r}"] = f"=AND({bond},ISNUMBER(G{r}),IFERROR(G{r}>={PSEC_MIN},FALSE),NOT(H{r}),I{r})"
        sheet[f"K{r}"] = f'=IF(J{r},COUNTIF(J$2:J{r},TRUE),"")'
    for letter, width in zip("BCDEFGHIJK", (15, 22, 7, 11, 12, 16, 9, 9, 7, 8), strict=True):
        sheet.column_dimensions[letter].width = width
    sheet.freeze_panes = "A2"


def slots(book: Workbook, fix: pd.DataFrame) -> int:
    sheet = book.create_sheet("Slots")
    last = 1 + PSEC_ROWS
    sheet["A1"], sheet["B1"] = "Prospect notes kept", f"=COUNTIF(PSEC_List!$J$2:$J${last},TRUE)"
    sheet["C1"] = f'=IF(B1>{PSEC_SLOTS},"more than {PSEC_SLOTS}: only the first are priced","")'
    for j, head in enumerate(["slot", "fund", "id", "security", "PSEC_List row"], start=1):
        bold(sheet, 2, j, head)
    for k, r in enumerate(fix.itertuples(), start=1):
        for col, value in zip("ABCD", (k, r.fund, r.id, r.security), strict=True):
            sheet[f"{col}{k + 2}"] = value
    for p in range(1, PSEC_SLOTS + 1):
        k = len(fix) + p
        r = k + 2
        sheet[f"A{r}"] = k
        sheet[f"E{r}"] = f'=IFERROR(MATCH({p},PSEC_List!$K$2:$K${last},0),"")'
        sheet[f"B{r}"] = f'=IF(E{r}="","","PSEC")'
        sheet[f"C{r}"] = f'=IF(E{r}="","",INDEX(PSEC_List!$B$2:$B${last},E{r}))'
        sheet[f"D{r}"] = f'=IF(C{r}="","",IF(ISNUMBER(SEARCH(" ",C{r})),C{r},C{r}&" Corp"))'
    sheet.freeze_panes = "A3"
    return len(fix) + PSEC_SLOTS


def notes(book: Workbook, n_slots: int, registry: list) -> None:
    """v8's layout (Terms, Notes_Weekly, Notes_Daily read from Slots), so v8's ingest path reads it."""
    terms = book.create_sheet("Terms")
    for j, head in enumerate(["fund", "security", *TERM_FIELDS, "ID_CUSIP"], start=1):
        bold(terms, 1, j, head)
    for k in range(1, n_slots + 1):
        r, s = k + 1, k + 2
        terms.cell(row=r, column=1, value=f"=Slots!$B${s}").font = GREEN
        terms.cell(row=r, column=2, value=f"=Slots!$D${s}").font = GREEN
        for j, field in enumerate([*TERM_FIELDS, "ID_CUSIP"], start=3):
            terms.cell(row=r, column=j, value=f'=IF($B{r}="","",BDP($B{r},"{field}"))').font = PLAIN
    heads = [(f"=Slots!$D${k + 2}", f'=Slots!$B${k + 2}&" "&Slots!$C${k + 2}', False)
             for k in range(1, n_slots + 1)]
    for name, start, options, expected in (
            ("Notes_Weekly", "Settings!$B$1", '"Per=W"', "Settings!$B$4"),
            ("Notes_Daily", "Settings!$B$2", '"Days=T"', "Settings!$B$5")):
        sheet = book.create_sheet(name)
        for left, _ in history_blocks(sheet, heads, BOND_FIELDS, start, "Settings!$B$3", options):
            registry.append((name, left, "", expected))


def nontraded(book: Workbook, nt: pd.DataFrame, registry: list) -> None:
    terms = book.create_sheet("NT_Terms")
    for j, head in enumerate(["fund", "CUSIP", "security", "144A", *TERM_FIELDS], start=1):
        bold(terms, 1, j, head)
    for r, n in enumerate(nt.itertuples(), start=2):
        for j, value in enumerate((n.fund, n.cusip_id, f"{n.cusip_id} Corp", n.ind_144a), start=1):
            terms.cell(row=r, column=j, value=value).font = PLAIN
        for j, field in enumerate(TERM_FIELDS, start=5):
            terms.cell(row=r, column=j, value=f'=BDP($C{r},"{field}")').font = PLAIN
    terms.freeze_panes = "E2"
    sheet = book.create_sheet("NT_Weekly")
    heads = [(f"{n.cusip_id} Corp", f"{n.fund} {n.cusip_id}", False) for n in nt.itertuples()]
    for left, label in history_blocks(sheet, heads, ["PX_LAST", "YLD_YTM_MID"], "Settings!$B$1",
                                      "Settings!$B$3", '"Per=W"'):
        registry.append(("NT_Weekly", left, label, "Settings!$B$4"))


def main() -> None:
    fix, nt = fix_notes(), nontraded_notes()
    book = Workbook()
    readme(book, len(fix), len(nt))
    settings(book)
    n_known = known_sheet(book)
    psec_list(book)
    n_slots = slots(book, fix)
    registry: list[tuple[str, int, str, str]] = []
    notes(book, n_slots, registry)
    nontraded(book, nt, registry)
    n_rated = fund_ratings(book, nt)
    dividends(book)
    quarterly(book, registry)
    n_banks = bank_cds(book, registry)
    tcbi(book, registry)
    n_series = credit_market(book, registry)
    checks(book, registry)
    for sheet in book.worksheets:
        for row in sheet.iter_rows():
            for cell in row:
                if cell.value is not None and cell.font.name != FONT:
                    cell.font = Font(name=FONT, bold=cell.font.bold, color=cell.font.color)
    out = HERE / "bloomberg_pull_v9.xlsx"
    book.save(out)
    print(f"wrote {out.name}: {len(book.sheetnames)} sheets; {len(fix)} fixed notes "
          f"({fix['fund'].value_counts().to_dict()}), {PSEC_SLOTS} Prospect slots, {n_known} known "
          f"CUSIPs; {len(nt)} non-traded notes ({nt['fund'].value_counts().to_dict()}); "
          f"{n_rated} rating rows; {n_banks} banks looked up for CDS; {n_series} credit series; "
          f"{len(registry)} history blocks")


if __name__ == "__main__":
    main()
