"""Load the filled Bloomberg v10 workbook into snapshots (written 2026-11-21, before it came back).

    python scripts/pivot_bloomberg_ingest_v10.py [--tag 2026-11-2x] [--dry-run]

bloomberg_pull_v10_filled.xlsx (or the plain name) in bloomberg/out/:
  bbg_v10_txcp           Texas Capital (old TCBI) daily under TXCP, labels "bank TCBI ..."
  bbg_v10_ocic_terms     terms of the 4 OCIC notes, asked by /cusip/ and /isin/
  bbg_v10_ocic_weekly    their weekly price and yield (labels "OCIC <CUSIP>")
  bbg_v10_ratings_retry  as-of grades of other notes for 6 funds (v9 Fund_Ratings layout)
  bbg_v10_fund_cds_lookup, bbg_v10_fund_cds   CDS ticker and weekly CDS of 22 listed funds
  bbg_v10_fund_income    quarterly interest expense and NII under candidate field names
  bbg_v10_index          Cliffwater Direct Lending Index guesses (monthly)
--dry-run parses and prints counts without writing anything. Bloomberg data is licensed.
"""
from __future__ import annotations

import argparse
import datetime as dt
import sys
from pathlib import Path

import pandas as pd
from openpyxl import load_workbook

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from pivot_bloomberg_ingest import BBG, SNAP, read_blocks, save  # noqa: E402
from pivot_bloomberg_ingest_v5 import table  # noqa: E402
from pivot_bloomberg_ingest_v7 import pick  # noqa: E402
from pivot_bloomberg_ingest_v9 import ratings  # noqa: E402

BLOCKS = {"v10_txcp": ["TXCP"], "v10_ocic_weekly": ["OCIC_Weekly"],
          "v10_fund_cds": ["Fund_CDS_Hist"], "v10_fund_income": ["Fund_Income"],
          "v10_index": ["Index"]}
TABLES = {"v10_ocic_terms": ("OCIC_Terms", ["security"]),
          "v10_fund_cds_lookup": ("Fund_CDS", ["fund"])}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tag", default=dt.date.today().isoformat())
    parser.add_argument("--file", default=None,
                        help="workbook in out/ (default: v10 filled or plain)")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    name = args.file or pick("v10")
    if not (BBG / name).exists():
        print(f"no {name} in {BBG}")
        return
    started = dt.datetime.now(dt.UTC).isoformat(timespec="seconds")
    book = load_workbook(BBG / name, data_only=True, read_only=True)

    def rows(sheet: str) -> list[tuple]:
        return list(book[sheet].iter_rows(values_only=True))

    def put(snap: str, frame: pd.DataFrame, sheets: list[str],
            keys: list[str] | None = None) -> None:
        n = frame.iloc[:, 0].nunique() if len(frame) else 0
        if args.dry_run:
            print(f"  {snap}: {len(frame)} rows, {n} securities (dry run, not written)")
        elif len(frame) == 0:
            print(f"  {snap}: empty, not written")
        elif not (SNAP / f"bbg_{snap}_{args.tag}_v001.parquet").exists():
            save(snap, frame, name, sheets, args.tag, started, keys)

    for snap, sheets in BLOCKS.items():
        frames = [read_blocks(rows(s), 1, 2, 3, 4).assign(sheet=s) for s in sheets]
        put(snap, pd.concat(frames, ignore_index=True), sheets)
    for snap, (sheet, keys) in TABLES.items():
        put(snap, table(rows(sheet), 1).astype("string"), [sheet], keys)
    graded = ratings(rows("Ratings_Retry"))
    put("v10_ratings_retry", graded, ["Ratings_Retry"], ["security", "field", "asof"])
    if len(graded):
        print(f"    ratings retry: {graded['grade_num'].notna().sum()} graded cells, funds "
              f"{sorted(graded.loc[graded['grade_num'].notna(), 'fund'].unique())}")


if __name__ == "__main__":
    main()
