"""Write bloomberg_pull_v8.xlsx: prices for fund notes we don't have yet, in the same visit as v7.

    python bloomberg/build_excel_v8.py

First drafted 2026-11-20 to read the filled v7 BondList. Rebuilt the same evening so it needs
nothing from v7: the workbook runs its own BQL bond list per fund and picks the new notes with
formulas, so v7 and v8 refresh in one terminal visit. A listed bond is kept when
  - its issuer is the fund: BOND_TO_EQY_TICKER or the bond TICKER is the fund's ticker (or a
    former one), or the issuer NAME contains the fund's name (or a former name). v6's ARCC
    test list held three other issuers' bonds, so this check is needed;
  - its CUSIP is not on the Known sheet (notes with a v5/v6 weekly price within 8 weeks of the
    last date pulled);
  - it matures after 2022-01-01, or has no maturity.
Kept bonds are packed into SLOTS rows on the Slots sheet; Terms (BDP), Notes_Weekly (BDH weekly
from 2022) and Notes_Daily (BDH daily from Dec 2025) read from there, so empty slots past the
last kept bond send no request. listed() and compare() below still read v7's BondList for the
v7 ingest.
"""
from __future__ import annotations

import argparse
import datetime as dt
import re
import sys
from pathlib import Path

import pandas as pd
from openpyxl import Workbook, load_workbook

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from build_excel_v4 import BDCS, BOLD, FONT, GREEN, PLAIN, Font, bold, checks, history_blocks  # noqa: E402
from build_excel_v5 import BOND_FIELDS, TERM_FIELDS  # noqa: E402
from build_excel_v7 import EXTRA, WIDTH  # noqa: E402

SNAP = HERE.parent / "data" / "snapshots" / "survival-corps" / "pivot"
FORMER = {"MFIC": "APOLLO", "OCSL": "FIFTHS", "TSLX": "TPGSPE", "BBDC": "TRIANG",
          "SLRC": "SOLARC"}
COLS = {"NAME": "name", "BOND_TO_EQY_TICKER": "eqy_ticker", "ID_CUSIP": "cusip",
        "ISSUE_DT": "issue_dt", "AMT_OUTSTANDING": "amt_out", "PAYMENT_RANK": "rank"}
ID_LIKE = re.compile(r"^[A-Z0-9]{6,12}( (Corp|Pfd|Govt|Mtge))?$")


def letters(text: object) -> str:
    return re.sub(r"[^A-Z]", "", str(text).upper())[:6]


def listed(path: Path) -> pd.DataFrame:
    rows = list(load_workbook(path, data_only=True, read_only=True)["BondList"]
                .iter_rows(values_only=True))
    out = []
    for i, ticker in enumerate(BDCS):
        left = i * WIDTH
        for r in rows[1:62]:
            cell = r[left] if left < len(r) else None
            if not isinstance(cell, str) or not ID_LIKE.match(cell.strip()):
                continue
            v = [r[left + k] if left + k < len(r) else None for k in range(4 + len(EXTRA))]
            row = {"fund": ticker, "id": cell.strip(), "short_name": v[1], "cpn": v[2],
                   "maturity": v[3]}
            row.update({COLS[f]: v[4 + k] for k, f in enumerate(EXTRA)})
            out.append(row)
    frame = pd.DataFrame(out, columns=["fund", "id", "short_name", "cpn", "maturity",
                                       *COLS.values()])
    for c in ("cusip", "name", "eqy_ticker", "rank"):
        frame[c] = frame[c].where(~frame[c].astype(str).str.startswith("#"))
    frame["maturity"] = pd.to_datetime(frame["maturity"], errors="coerce")
    return frame


def known() -> set[str]:
    """CUSIPs with a Bloomberg weekly price within 8 weeks of the latest date in v5/v6."""
    frames = [pd.read_parquet(sorted(SNAP.glob(f"{n}_*_v001.parquet"))[-1])
              for n in ("bbg_v5_notes_weekly", "bbg_v6_notes_weekly")]
    w = pd.concat(frames, ignore_index=True).dropna(subset=["value"])
    w = w[w["field"] == "PX_LAST"].assign(date=lambda x: pd.to_datetime(x["date"]))
    recent = w[w["date"] >= w["date"].max() - pd.Timedelta(weeks=8)]
    return set(recent["label"].str.split().str[1].dropna())


def issuers() -> dict[str, str]:
    bdc = pd.read_parquet(SNAP / "crsp_daily_bdc_2026-11-18_v002.parquet")
    return bdc.drop_duplicates("ticker").set_index("ticker")["issuernm"].to_dict()


def compare(frame: pd.DataFrame) -> pd.DataFrame:
    names, have = issuers(), known()
    eqy = frame["eqy_ticker"].fillna("").astype(str).str.split().str[0]
    frame["name_ok"] = (eqy.eq(frame["fund"])
                        | pd.Series([letters(n) in (letters(names.get(f, "")), FORMER.get(f))
                                     for n, f in zip(frame["name"], frame["fund"], strict=True)],
                                    index=frame.index))
    frame["already_have"] = frame["cusip"].astype(str).isin(have)
    frame["in_window"] = frame["maturity"].isna() | (frame["maturity"] >= "2022-01-01")
    frame["new"] = frame["name_ok"] & ~frame["already_have"] & frame["in_window"]
    frame["security"] = [i if " " in i else f"{i} Corp" for i in frame["id"]]
    return frame


SLOTS = 150  # kept bonds; v6 saw 15 live bonds for ARCC, the largest fund
BLOCK = 62  # List rows per fund: BQL header plus up to 61 bonds
NAMES = {"ARCC": ["ARES CAPITAL"], "OBDC": ["BLUE OWL CAPITAL CORP", "OWL ROCK CAPITAL CORP"],
         "GBDC": ["GOLUB CAPITAL BDC"], "FSK": ["FS KKR"], "BXSL": ["BLACKSTONE SECURED"],
         "PSEC": ["PROSPECT CAPITAL"], "MAIN": ["MAIN STREET CAP"],
         "HTGC": ["HERCULES CAPITAL"], "TSLX": ["SIXTH STREET SPEC", "TPG SPECIALTY"],
         "GSBD": ["GOLDMAN SACHS BDC"], "BBDC": ["BARINGS BDC", "TRIANGLE CAPITAL"],
         "OCSL": ["OAKTREE SPECIALTY", "FIFTH STREET"],
         "MFIC": ["MIDCAP FINANCIAL INV", "APOLLO INVESTMENT"], "NMFC": ["NEW MOUNTAIN FIN"],
         "CGBD": ["CARLYLE SECURED", "TCG BDC"], "TCPC": ["BLACKROCK TCP", "TCP CAPITAL"],
         "SLRC": ["SLR INVESTMENT", "SOLAR CAPITAL"], "CSWC": ["CAPITAL SOUTHWEST"],
         "TRIN": ["TRINITY CAPITAL"], "FDUS": ["FIDUS INV"], "PFLT": ["PENNANTPARK FLOAT"],
         "CCAP": ["CRESCENT CAPITAL BDC"], "KBDC": ["KAYNE ANDERSON BDC"],
         "MSDL": ["MORGAN STANLEY DIRECT"]}
TICKERS = {"OBDC": ["ORCC"], "MFIC": ["AINV"]}  # former tickers
LIST_HEADS = ["fund", "BQL: ID", "name()", "cpn()", "maturity()", "BOND_TO_EQY_TICKER",
              "TICKER", "NAME", "ID_CUSIP", "issuer ok", "held already", "in window", "keep", "kept no."]


def readme(book: Workbook) -> None:
    sheet = book.active
    sheet.title = "README"
    lines = [(f"MF772: Bloomberg pull v8 (built {dt.date.today():%d %b %Y}). New fund notes; "
              "needs nothing from v7.", BOLD), ("", None),
             ("1. List. Refresh. Each fund's live bonds (BQL), then ticker, name and CUSIP per", None),
             ("   bond, then four checks. 'keep' is TRUE for a fund's own note we don't hold.", None),
             ("2. Slots. Nothing to do: it packs the kept bonds into one list. Cell B1 shows how", None),
             (f"   many were kept. If it is above {SLOTS}, flag it (the rest are not priced).", None),
             ("3. Terms, then Notes_Weekly, then Notes_Daily. Refresh each.", None),
             ("   Blocks past the last kept bond stay blank and show 'empty' on Checks; expected.", None),
             ("4. If a cell shows an 'N/A Review' message, stop: the terminal hit its cap.", None),
             ("5. Save as bloomberg_pull_v8_filled.xlsx into the out folder.", None)]
    for row, (text, font) in enumerate(lines, start=1):
        sheet.cell(row=row, column=1, value=text).font = font or PLAIN
    sheet.column_dimensions["A"].width = 95


def known_sheet(book: Workbook) -> int:
    sheet = book.create_sheet("Known")
    bold(sheet, 1, 1, "CUSIP with a recent v5/v6 weekly price")
    have = sorted(known())
    for row, cusip in enumerate(have, start=2):
        sheet.cell(row=row, column=1, value=cusip).font = PLAIN
    sheet.column_dimensions["A"].width = 40
    return len(have)


def list_sheet(book: Workbook) -> int:
    """One BLOCK of rows per fund: BQL spills ID, name, cpn, maturity into B:E from the block's
    first row; F:I ask BDP per bond row; J:M are the filter; N numbers the kept rows. Returns the last row used."""
    sheet = book.create_sheet("List")
    for j, head in enumerate(LIST_HEADS, start=1):
        bold(sheet, 1, j, head)
    for i, ticker in enumerate(BDCS):
        top = 2 + i * BLOCK
        sheet.cell(row=top, column=2,
                   value=f"=BQL(\"bonds('{ticker} US Equity')\",\"name(),cpn(),maturity()\")"
                   ).font = PLAIN
        tickers = [ticker, *TICKERS.get(ticker, [])]
        eqy_ok = "OR(" + ",".join(f'LEFT(F{{r}}&" ",{len(t) + 1})="{t} "' for t in tickers) + ")"
        tic_ok = "OR(" + ",".join(f'G{{r}}="{t}"' for t in tickers) + ")"
        name_ok = "OR(" + ",".join(f'ISNUMBER(SEARCH("{n}",H{{r}}))' for n in NAMES[ticker]) + ")"
        for r in range(top, top + BLOCK):
            sheet.cell(row=r, column=1, value=ticker).font = PLAIN
            bond = f'LEN(B{r}&"")>=6'
            for col, field in zip("FGHI", ("BOND_TO_EQY_TICKER", "TICKER", "NAME", "ID_CUSIP"),
                                  strict=True):
                sheet[f"{col}{r}"] = f'=IF({bond},IFERROR(BDP(B{r},"{field}"),""),"")'
            sheet[f"J{r}"] = (f"=IF({bond},OR({eqy_ok.format(r=r)},{tic_ok.format(r=r)},"
                              f"{name_ok.format(r=r)}),FALSE)")
            sheet[f"K{r}"] = f'=AND(I{r}<>"",COUNTIF(Known!$A:$A,I{r})>0)'
            sheet[f"L{r}"] = f"=IF(ISNUMBER(E{r}),E{r}>=DATE(2022,1,1),TRUE)"
            sheet[f"M{r}"] = f"=AND(J{r},NOT(K{r}),L{r})"
            sheet[f"N{r}"] = f'=IF(IFERROR(M{r},FALSE),COUNTIF(M$2:M{r},TRUE),"")'
    for letter, width in zip("ABCDEFGHIJKLMN", (7, 15, 22, 7, 11, 18, 8, 30, 12, 9, 9, 9, 7, 8),
                             strict=True):
        sheet.column_dimensions[letter].width = width
    sheet.freeze_panes = "A2"
    return 1 + len(BDCS) * BLOCK


def slots_sheet(book: Workbook, last: int) -> None:
    sheet = book.create_sheet("Slots")
    keep, ids, funds, order = (f"List!${c}$2:${c}${last}" for c in "MBAN")
    sheet["A1"], sheet["B1"] = "kept bonds", f"=COUNTIF({keep},TRUE)"
    sheet["C1"] = f'=IF(B1>{SLOTS},"more than {SLOTS}: flag it","")'
    for j, head in enumerate(["slot", "fund", "id", "security", "List row"], start=1):
        bold(sheet, 2, j, head)
    for k in range(1, SLOTS + 1):
        r = k + 2
        sheet[f"A{r}"] = k
        sheet[f"E{r}"] = f'=IFERROR(MATCH(A{r},{order},0),"")'
        sheet[f"B{r}"] = f'=IF(E{r}="","",INDEX({funds},E{r}))'
        sheet[f"C{r}"] = f'=IF(E{r}="","",INDEX({ids},E{r}))'
        sheet[f"D{r}"] = f'=IF(C{r}="","",IF(ISNUMBER(SEARCH(" ",C{r})),C{r},C{r}&" Corp"))'
    for letter, width in zip("ABCDE", (11, 7, 15, 20, 9), strict=True):
        sheet.column_dimensions[letter].width = width
    sheet.freeze_panes = "A3"


def main() -> None:
    argparse.ArgumentParser(description=__doc__).parse_args()
    book = Workbook()
    readme(book)
    n_known = known_sheet(book)
    slots_sheet(book, list_sheet(book))
    settings = book.create_sheet("Settings")
    for row, (label, value) in enumerate([("Start weekly", "=DATE(2022,1,1)"),
                                          ("Start daily", "=DATE(2025,12,1)"),
                                          ("End", "=TODAY()"),
                                          ("Weeks expected", "=INT((B3-B1)/7)-4"),
                                          ("Days expected", "=NETWORKDAYS(B2,B3)-10")], start=1):
        settings.cell(row=row, column=1, value=label).font = PLAIN
        settings.cell(row=row, column=2, value=value).number_format = (
            "yyyy-mm-dd" if row <= 3 else "#,##0")
    terms = book.create_sheet("Terms")
    for j, head in enumerate(["fund", "security", *TERM_FIELDS, "ID_CUSIP"], start=1):
        bold(terms, 1, j, head)
    for k in range(1, SLOTS + 1):
        r, s = k + 1, k + 2
        terms.cell(row=r, column=1, value=f"=Slots!$B${s}").font = GREEN
        terms.cell(row=r, column=2, value=f"=Slots!$D${s}").font = GREEN
        for j, field in enumerate([*TERM_FIELDS, "ID_CUSIP"], start=3):
            terms.cell(row=r, column=j,
                       value=f'=IF($B{r}="","",BDP($B{r},"{field}"))').font = PLAIN
    heads = [(f"=Slots!$D${k + 2}", f'=Slots!$B${k + 2}&" "&Slots!$C${k + 2}', False)
             for k in range(1, SLOTS + 1)]
    registry: list[tuple[str, int, str, str]] = []
    for name, start, options, expected in (
            ("Notes_Weekly", "Settings!$B$1", '"Per=W"', "Settings!$B$4"),
            ("Notes_Daily", "Settings!$B$2", '"Days=T"', "Settings!$B$5")):
        sheet = book.create_sheet(name)
        for left, label in history_blocks(sheet, heads, BOND_FIELDS, start, "Settings!$B$3",
                                          options):
            registry.append((name, left, "", expected))
    checks(book, registry)
    for sheet in book.worksheets:
        for row in sheet.iter_rows():
            for cell in row:
                if cell.value is not None and cell.font.name != FONT:
                    cell.font = Font(name=FONT, bold=cell.font.bold, color=cell.font.color)
    out = HERE / "bloomberg_pull_v8.xlsx"
    book.save(out)
    print(f"wrote {out.name}: {', '.join(book.sheetnames)}; {len(BDCS)} bond lists, "
          f"{n_known} known CUSIPs, {SLOTS} slots, {len(registry)} history blocks")


if __name__ == "__main__":
    main()
