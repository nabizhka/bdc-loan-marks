"""TRACE weekly bond prices for the merged design (2026-11-19), one calendar year per query.

    python scripts/pivot_trace_weekly_pull.py [--tag 2026-11-19] [--years 2014-2025]

Two CUSIP lists, pulled together:
  benchmark  the corporate bonds with Bloomberg terms: fixed coupon, senior unsecured,
             non-convertible, maturing after 2014-01-01 (bloomberg/results)
  bdc        the listed BDCs' own notes, from the phase-1 bond-CRSP link, without Prospect's
             retail notes (InterNotes rarely trade at institutional size)
Each year is saved as its own snapshot with a manifest row, so a timeout costs one year only.
"""
from __future__ import annotations

import argparse
import datetime as dt
import glob
import json
import sys
import time
from pathlib import Path

import pandas as pd

ANALYSIS = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ANALYSIS))
from src import manifest  # noqa: E402
from src.survival import wrds_db  # noqa: E402

QUERIES = ANALYSIS / "queries" / "survival"
SNAP = ANALYSIS / "data" / "snapshots" / "survival-corps" / "pivot"
PHASE1 = ANALYSIS / "data" / "snapshots" / "survival-corps" / "phase1"
TERMS = ANALYSIS / "bloomberg" / "results"
MIN_SIZE = "100000"


def benchmark_cusips() -> list[str]:
    terms = pd.concat([pd.read_excel(f) for f in sorted(glob.glob(str(TERMS / "bbg_terms_*")))])
    maturity = pd.to_datetime(terms["MATURITY"], errors="coerce", format="%m/%d/%Y")
    keep = ((terms["CPN_TYP"] == "FIXED") & (terms["PAYMENT_RANK"] == "Sr Unsecured")
            & (terms["CONVERTIBLE"] == "N") & (maturity >= "2014-01-01"))
    return sorted(terms.loc[keep, "cusip"].astype(str).str[:9].unique())


def bdc_cusips() -> list[str]:
    link = pd.read_parquet(PHASE1 / "bond_link_2026-11-16_v001.parquet")
    bdc = pd.read_parquet(SNAP / "crsp_daily_bdc_2026-11-18_v002.parquet")
    permnos = bdc.loc[bdc["ticker"] != "PSEC", "permno"].unique()
    return sorted(link.loc[link["permno"].isin(permnos), "cusip"].astype(str).str[:9].unique())


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tag", default=dt.date.today().isoformat())
    parser.add_argument("--years", default="2014-2025")
    args = parser.parse_args()
    first, last = (int(y) for y in args.years.split("-"))
    lists = {"benchmark": benchmark_cusips(), "bdc": bdc_cusips()}
    print({k: len(v) for k, v in lists.items()}, flush=True)
    group = {c: k for k, v in lists.items() for c in v}
    cusips = ",".join(f"'{c}'" for c in sorted(group))
    for year in range(first, last + 1):
        path = SNAP / f"trace_weekly_{year}_{args.tag}_v001.parquet"
        if path.exists():
            print(f"  {path.name} exists, skipped", flush=True)
            continue
        params = {"cusips": cusips, "start": f"{year}-01-01", "end": f"{year + 1}-01-01",
                  "min_size": MIN_SIZE}
        started = dt.datetime.now(dt.UTC).isoformat(timespec="seconds")
        clock = time.monotonic()
        frame = wrds_db.run(QUERIES / "pv_trace_weekly.sql", params)
        frame["group"] = frame["cusip_id"].map(group)
        frame.to_parquet(path, index=False)
        script = f"scripts/{Path(__file__).name}"
        manifest.append_row(SNAP / "_manifest.csv", manifest.build_row(
            path, repo_root=ANALYSIS, source="WRDS",
            endpoint="postgres wrds-pgdata.wharton.upenn.edu", query_id="pv_trace_weekly.sql",
            pull_timestamp_utc=started,
            parameters=json.dumps({**{k: v for k, v in params.items() if k != "cusips"},
                                   "cusips": {k: len(v) for k, v in lists.items()}}),
            date_coverage=f"{year}", aggregation_level="bond-week (licensed, gitignored)",
            reproduction=script, collection_script=script, provenance="full",
            notes=f"runtime {time.monotonic() - clock:.0f}s", key_columns=["cusip_id", "wk"]))
        print(f"  {year}: {len(frame)} bond-weeks, {frame['cusip_id'].nunique()} bonds "
              f"({time.monotonic() - clock:.0f}s)", flush=True)


if __name__ == "__main__":
    main()
