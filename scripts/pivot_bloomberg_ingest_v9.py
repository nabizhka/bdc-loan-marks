"""Load the filled Bloomberg v9 workbook into snapshots (written 2026-11-21, before it came back).

    python scripts/pivot_bloomberg_ingest_v9.py [--tag 2026-11-2x] [--dry-run]

bloomberg_pull_v9_filled.xlsx (or the plain name) in bloomberg/out/:
  bbg_v9_notes        Notes_Weekly and Notes_Daily (v8 layout, labels "fund <Bloomberg ID>")
  bbg_v9_terms        Terms (fund, security, terms, ID_CUSIP), the key from ID to CUSIP
  bbg_v9_psec_list    every Prospect bond BQL listed, with CUSIP and amount outstanding
  bbg_v9_nt_terms     terms of the non-traded funds' notes (fund, CUSIP, 144A flag)
  bbg_v9_nt_weekly    their weekly price and yield from 2022 (labels "fund CUSIP")
  bbg_v9_fund_ratings as-of grades at 19 quarter-ends: issuer fields on equity, grades on a note
  bbg_v9_dividends    DVD_HIST_ALL per listed fund
  bbg_v9_fund_quarterly2  interest expense, cash, short and long borrowings, DPS (quarterly)
  bbg_v9_fund_short   short interest and days to cover (monthly)
  bbg_v9_bank_cds_lookup  CDS ticker per bank; bbg_v9_bank_cds  weekly CDS, incl. the back-fill
  bbg_v9_tcbi_check, bbg_v9_tcbi   TCBI field checks and daily history
  bbg_v9_credit_market  daily IG/HY OAS and returns, CDX, MOVE, LSTA, from 2013
--dry-run parses and prints counts without writing anything. Bloomberg data is licensed.
"""
from __future__ import annotations

import argparse
import datetime as dt
import re
import sys
from pathlib import Path

import pandas as pd
from openpyxl import load_workbook

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from pivot_bloomberg_ingest import BBG, SNAP, as_date, is_date, read_blocks, save  # noqa: E402
from pivot_bloomberg_ingest_v5 import grade, table  # noqa: E402
from pivot_bloomberg_ingest_v7 import pick  # noqa: E402

DVD_COLS = ["declared", "ex_date", "record", "payable", "amount", "frequency", "type"]
BLOCKS = {"v9_notes": ["Notes_Weekly", "Notes_Daily"], "v9_nt_weekly": ["NT_Weekly"],
          "v9_fund_quarterly2": ["Fund_Quarterly2"], "v9_fund_short": ["Fund_Short"],
          "v9_bank_cds": ["Bank_CDS_Hist", "Bank_CDS_Back"], "v9_tcbi": ["TCBI"],
          "v9_credit_market": ["Credit_Market"]}
TABLES = {"v9_terms": ("Terms", ["security"]), "v9_nt_terms": ("NT_Terms", ["CUSIP"]),
          "v9_bank_cds_lookup": ("Bank_CDS", ["bank"]),
          "v9_tcbi_check": ("TCBI_Check", ["security"])}


def ratings(rows: list[tuple]) -> pd.DataFrame:
    """Fund_Ratings: A security, B fund, C route, D field, then YYYYMMDD columns."""
    dates = [(j, str(v)) for j, v in enumerate(rows[0])
             if v is not None and re.fullmatch(r"\d{8}", str(v))]
    out = []
    for r in rows[1:]:
        if not r or not r[0]:
            continue
        # Fitch uses S&P's letters
        agency = "mdy" if "MDY" in str(r[3]) or "MOODY" in str(r[3]) else "sp"
        for j, stamp in dates:
            cell = r[j] if j < len(r) else None
            if isinstance(cell, str) and cell.endswith("(EXP)"):  # expected grade on a new issue
                cell = cell[:-5]
            text, watch, number = grade(cell, agency)
            out.append({"security": r[0], "fund": r[1], "route": r[2], "field": r[3],
                        "asof": dt.datetime.strptime(stamp, "%Y%m%d").date(),
                        "raw": r[j] if j < len(r) and isinstance(r[j], str) else None,
                        "grade": text, "watch": watch, "grade_num": number})
    return pd.DataFrame(out)


def dividends(rows: list[tuple]) -> pd.DataFrame:
    """Dividends: a block per fund, 8 columns apart, security in row 1, BDS rows from row 4."""
    out = []
    for left, security in enumerate(rows[0]):
        if not isinstance(security, str) or not security.endswith("Equity"):
            continue
        for r in rows[3:]:
            if left >= len(r) or not is_date(r[left]):
                continue
            v = [r[left + k] if left + k < len(r) else None for k in range(len(DVD_COLS))]
            rec = dict(zip(DVD_COLS, v, strict=True))
            for k in ("declared", "ex_date", "record", "payable"):
                rec[k] = as_date(rec[k]) if is_date(rec[k]) else None
            amount = rec["amount"]
            rec["amount"] = float(amount) if isinstance(amount, (int, float)) else None
            out.append({"security": security, "fund": security.split()[0], **rec})
    return pd.DataFrame(out, columns=["security", "fund", *DVD_COLS])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tag", default=dt.date.today().isoformat())
    parser.add_argument("--file", default=None,
                        help="workbook in out/ (default: v9 filled or plain)")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    name = args.file or pick("v9")
    if not (BBG / name).exists():
        return
    started = dt.datetime.now(dt.UTC).isoformat(timespec="seconds")
    book = load_workbook(BBG / name, data_only=True, read_only=True)

    def rows(sheet: str) -> list[tuple]:
        return list(book[sheet].iter_rows(values_only=True))

    def put(snap: str, frame: pd.DataFrame, sheets: list[str],
            keys: list[str] | None = None) -> None:
        if args.dry_run:
            print(f"  {snap}: {len(frame)} rows, {frame.iloc[:, 0].nunique() if len(frame) else 0} "
                  "securities (dry run, not written)")
        elif not (SNAP / f"bbg_{snap}_{args.tag}_v001.parquet").exists():
            save(snap, frame, name, sheets, args.tag, started, keys)

    for snap, sheets in BLOCKS.items():
        frames = [read_blocks(rows(s), 1, 2, 3, 4).assign(sheet=s) for s in sheets]
        put(snap, pd.concat(frames, ignore_index=True), sheets)
    for snap, (sheet, keys) in TABLES.items():
        put(snap, table(rows(sheet), 1).astype("string"), [sheet], keys)
    psec = table(rows("PSEC_List"), 1)
    psec = psec[psec["BQL: ID"].astype(str).str.len() >= 6].astype("string")
    put("v9_psec_list", psec, ["PSEC_List"], ["BQL: ID"])
    graded = ratings(rows("Fund_Ratings"))
    put("v9_fund_ratings", graded, ["Fund_Ratings"], ["security", "field", "asof"])
    put("v9_dividends", dividends(rows("Dividends")), ["Dividends"], ["security", "ex_date"])
    if len(graded):
        unmapped = graded.loc[graded["grade"].notna() & graded["grade_num"].isna(), "grade"]
        print(f"    fund ratings: {graded['grade_num'].notna().sum()} graded cells; "
              f"unmapped text: {sorted(unmapped.unique())[:12]}")


if __name__ == "__main__":
    main()
