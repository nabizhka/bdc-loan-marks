"""Load the filled Bloomberg workbooks v5a, v5b and v6 into snapshots (2026-11-20).

    python scripts/pivot_bloomberg_ingest_v5.py [--tag 2026-11-20]

Same rules as pivot_bloomberg_ingest.py (v3/v4), whose block reader and save step are reused:
values as Excel saved them after the refresh, one long parquet per sheet group in the gitignored
snapshot folder, one manifest row each. Bloomberg data is licensed.

Three kinds of sheet:
  history  BDH blocks (security in row 1, label in row 2, fields in row 3, data from row 4)
  table    one row per security with BDP columns (BondTerms, CDS_Funds, Notes_Retry, Test_Ratings)
  grid     v6 ratings: issuer rows x half-year as-of dates, kept as text. The CreditWatch suffix
           (*-, *+, *) goes to its own column and the grade gets a number (AAA or Aaa = 1 down
           to D = 22). NR, WR, WD and N/A stay missing.
Error strings (#N/A ...) are kept as missing, never filled.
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
from pivot_bloomberg_ingest import BBG, SNAP, read_blocks, save  # noqa: E402

A, B, C = "bloomberg_pull_v5a.xlsx", "bloomberg_pull_v5b.xlsx", "bloomberg_pull_v6.xlsx"
HISTORY = {  # name: (workbook, sheets); all use rows 1/2/3/4
    "v5_rates": (A, ["Rates"]),
    "v5_notes_daily": (A, ["Bonds_Daily"]),
    "v5_notes_weekly": (B, ["Bonds_Weekly"]),
    "v5_cds_funds": (A, ["CDS_Funds_Daily"]),
    "v5_iv_deep": (A, ["IV_Deep"]),
    "v5_fund_weekly": (A, ["Fund_Weekly"]),
    "v5_banks_fix": (A, ["Banks_Fix"]),
    "v6_banks_retry": (C, ["Banks_Retry"]),
    "v6_notes_weekly": (C, ["Notes_Weekly"]),
}
TABLES = {  # name: (workbook, sheet, header row, key columns)
    "v5_note_terms": (A, "BondTerms", 1, ["fund", "CUSIP"]),
    "v5_cds_tickers": (A, "CDS_Funds", 1, ["fund"]),
    "v6_notes_retry": (C, "Notes_Retry", 1, ["fund", "CUSIP"]),
    "v6_test_ratings": (C, "Test_Ratings", 2, ["security"]),
}
GRIDS = {"v6_ratings_sp": (C, "Ratings_SP"), "v6_ratings_mdy": (C, "Ratings_MDY")}
SP = ["AAA", "AA+", "AA", "AA-", "A+", "A", "A-", "BBB+", "BBB", "BBB-", "BB+", "BB", "BB-",
      "B+", "B", "B-", "CCC+", "CCC", "CCC-", "CC", "C", "D"]
MDY = ["Aaa", "Aa1", "Aa2", "Aa3", "A1", "A2", "A3", "Baa1", "Baa2", "Baa3", "Ba1", "Ba2", "Ba3",
       "B1", "B2", "B3", "Caa1", "Caa2", "Caa3", "Ca", "C"]
SCALE = {**{g: i for i, g in enumerate(SP, start=1)}, "SD": 22,
         **{"mdy:" + g: i for i, g in enumerate(MDY, start=1)}}
WATCH = re.compile(r"^\s*([A-Za-z0-9+\-]+?)\s*(\*[+\-]?|\(P\))?\s*$")


def clean(value: object) -> object:
    if isinstance(value, str) and value.startswith("#"):
        return None
    return value


def table(rows: list[tuple], header: int) -> pd.DataFrame:
    names = [str(h) if h is not None else f"col{i}" for i, h in enumerate(rows[header - 1])]
    body = [tuple(clean(v) for v in r) for r in rows[header:] if r and r[0] not in (None, "")]
    frame = pd.DataFrame(body, columns=names)
    return frame.loc[:, [c for c in frame.columns if not c.startswith("col")]]


def grade(text: object, agency: str) -> tuple[str | None, str | None, float | None]:
    if not isinstance(text, str) or text.startswith("#"):
        return None, None, None
    m = WATCH.match(text)
    if not m:
        return text, None, None
    base, watch = m.group(1), m.group(2)
    key = base if agency == "sp" else "mdy:" + base
    return base, watch, SCALE.get(key)


def grid(rows: list[tuple], agency: str) -> pd.DataFrame:
    dates = [(j, v) for j, v in enumerate(rows[0]) if isinstance(v, (str, int)) and
             re.fullmatch(r"\d{8}", str(v))]
    field = rows[1][3]
    out = []
    for r in rows[2:]:
        if not r or not r[0]:
            continue
        for j, stamp in dates:
            text, watch, number = grade(r[j], agency)
            out.append({"equity": r[0], "bond": r[1], "security_used": r[2], "field": field,
                        "asof": dt.datetime.strptime(str(stamp), "%Y%m%d").date(),
                        "raw": r[j] if isinstance(r[j], str) else None,
                        "grade": text, "watch": watch, "grade_num": number})
    return pd.DataFrame(out)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tag", default=dt.date.today().isoformat())
    args = parser.parse_args()
    started = dt.datetime.now(dt.UTC).isoformat(timespec="seconds")
    books = {f: load_workbook(BBG / f, data_only=True, read_only=True) for f in (A, B, C)}
    for name, (file, sheets) in HISTORY.items():
        if (SNAP / f"bbg_{name}_{args.tag}_v001.parquet").exists():
            continue  # written by an earlier run of this tag, with its manifest row
        parts = [read_blocks(list(books[file][s].iter_rows(values_only=True)), 1, 2, 3, 4)
                 .assign(sheet=s) for s in sheets]
        save(name, pd.concat(parts, ignore_index=True), file, sheets, args.tag, started)
    for name, (file, sheet, header, keys) in TABLES.items():
        if (SNAP / f"bbg_{name}_{args.tag}_v001.parquet").exists():
            continue
        frame = table(list(books[file][sheet].iter_rows(values_only=True)), header)
        save(name, frame.astype("string"), file, [sheet], args.tag, started, keys)
    for name, (file, sheet) in GRIDS.items():
        frame = grid(list(books[file][sheet].iter_rows(values_only=True)),
                     "sp" if name.endswith("sp") else "mdy")
        save(name, frame, file, [sheet], args.tag, started, ["equity", "asof"])
        unmapped = frame.loc[frame["grade"].notna() & frame["grade_num"].isna(), "grade"]
        print(f"    {name}: {frame['grade_num'].notna().sum()} graded cells, "
              f"{frame.loc[frame['grade_num'].notna(), 'equity'].nunique()} issuers; "
              f"unmapped text: {sorted(unmapped.unique())[:12]}")


if __name__ == "__main__":
    main()
