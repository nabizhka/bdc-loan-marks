"""Load the filled Bloomberg v7 and v8 workbooks into snapshots (written 2026-11-20, before they
came back; run once each file is in bloomberg/out/).

    python scripts/pivot_bloomberg_ingest_v7.py [--tag 2026-11-21] [--part v7,v8]

v7 (bloomberg_pull_v7_filled.xlsx):
  bbg_v7_bondlist  every bond BQL listed per fund, with the v8 filter columns (issuer name check,
                   already held, inside the window), read by build_excel_v8.listed/compare
  bbg_v7_banks     BNY (was BK) and the typed TCBI security, daily from Dec 2025
  bbg_v7_fund_quarterly  quarterly assets, liabilities, debt, book value per share and shares
                   for the 24 listed funds (fills SEC gaps: PFLT and KBDC tag no LongTermDebt)
  bbg_v7_ratings_fix  S&P grade of one bond per issuer at 24 half-year dates (2 benchmark issuers
                   with no issuer grade, and the defaulter sample), in the v6 grid layout
  bbg_v7_bench_2026  weekly 2026 PX_LAST and YLD_YTM_MID of one bond per benchmark issuer
                   (TRACE on WRDS ends 2025), appended to bond_week as sample benchmark_2026
v8 (bloomberg_pull_v8_filled.xlsx):
  bbg_v8_notes     Notes_Weekly and Notes_Daily blocks, one long file with a `sheet` column
  bbg_v8_terms     the Terms table
The database picks these up through src/mf772db/io.py OPTIONAL. Bloomberg data is licensed.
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
sys.path.insert(0, str(HERE.parents[1] / "studies" / "survival-corps" / "bloomberg"))
from build_excel_v8 import compare, listed  # noqa: E402
from pivot_bloomberg_ingest import BBG, SNAP, read_blocks, save  # noqa: E402
from pivot_bloomberg_ingest_v5 import grid, table  # noqa: E402


def pick(version: str) -> str:
    """The filled workbook's name in out/: `_filled` if saved that way, else the plain name."""
    for name in (f"bloomberg_pull_{version}_filled.xlsx", f"bloomberg_pull_{version}.xlsx"):
        if (BBG / name).exists():
            return name
    print(f"{version}: no filled workbook in {BBG}, skipped")
    return f"bloomberg_pull_{version}_filled.xlsx"


V7, V8 = pick("v7"), pick("v8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tag", default=dt.date.today().isoformat())
    parser.add_argument("--part", default="v7,v8")
    args = parser.parse_args()
    started = dt.datetime.now(dt.UTC).isoformat(timespec="seconds")
    parts = set(args.part.split(","))

    def fresh(name: str) -> bool:
        return not (SNAP / f"bbg_{name}_{args.tag}_v001.parquet").exists()

    if "v7" in parts and (BBG / V7).exists():
        if fresh("v7_bondlist"):
            bonds = compare(listed(BBG / V7)).astype({"maturity": "string"}).astype("string")
            save("v7_bondlist", bonds, V7, ["BondList"], args.tag, started, ["fund", "id"])
        if fresh("v7_banks"):
            rows = list(load_workbook(BBG / V7, data_only=True, read_only=True)["Banks"]
                        .iter_rows(values_only=True))
            save("v7_banks", read_blocks(rows, 1, 2, 3, 4).assign(sheet="Banks"), V7, ["Banks"],
                 args.tag, started)
        if fresh("v7_fund_quarterly"):
            rows = list(load_workbook(BBG / V7, data_only=True, read_only=True)["Fund_Quarterly"]
                        .iter_rows(values_only=True))
            save("v7_fund_quarterly", read_blocks(rows, 1, 2, 3, 4).assign(sheet="Fund_Quarterly"),
                 V7, ["Fund_Quarterly"], args.tag, started)
        if fresh("v7_ratings_fix"):
            rows = list(load_workbook(BBG / V7, data_only=True, read_only=True)["Ratings_Fix"]
                        .iter_rows(values_only=True))
            save("v7_ratings_fix", grid(rows, "sp"), V7, ["Ratings_Fix"], args.tag, started,
                 ["equity", "asof"])
        if fresh("v7_bench_2026"):
            rows = list(load_workbook(BBG / V7, data_only=True, read_only=True)["Bench_2026"]
                        .iter_rows(values_only=True))
            save("v7_bench_2026", read_blocks(rows, 1, 2, 3, 4).assign(sheet="Bench_2026"), V7,
                 ["Bench_2026"], args.tag, started)
    if "v8" in parts and (BBG / V8).exists():
        book = load_workbook(BBG / V8, data_only=True, read_only=True)
        if fresh("v8_notes"):
            frames = [read_blocks(list(book[s].iter_rows(values_only=True)), 1, 2, 3, 4)
                      .assign(sheet=s) for s in ("Notes_Weekly", "Notes_Daily")]
            save("v8_notes", pd.concat(frames, ignore_index=True), V8,
                 ["Notes_Weekly", "Notes_Daily"], args.tag, started)
        if fresh("v8_terms"):
            terms = table(list(book["Terms"].iter_rows(values_only=True)), 1).astype("string")
            save("v8_terms", terms, V8, ["Terms"], args.tag, started, ["security"])


if __name__ == "__main__":
    main()
