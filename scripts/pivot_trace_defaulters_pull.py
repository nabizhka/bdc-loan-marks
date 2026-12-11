"""TRACE weekly prices for the bonds of listed firms that went bankrupt (2026-11-20).

    python scripts/pivot_trace_defaulters_pull.py [--tag 2026-11-20] [--years 2014-2025]

The 229 benchmark issuers almost never default (one delisting in 2014-2025), so the bond side had
no defaulting names with prices. This adds every bond of the issuers with a bankruptcy delisting
(default_narrow in issuer_month) that is in the bond-CRSP link. Terms come from TRACE's own
master file (trace.camasterfile; FISD is not in our WRDS subscription), with the benchmark's
filter where the master file can say: fixed coupon (FXPV), not convertible, maturing on or after
2014-01-01, and senior unsecured (S-NT, S-BND, S-DEB, SRNT). Bonds whose debt type is blank are
kept and labelled "unknown"; any other debt type (secured, subordinated) is left out.
Saves trace_master_defaulters_<tag> and one trace_weekly_defaulters_<year>_<tag> per year, each
with a manifest row. Licensed, gitignored.
"""
from __future__ import annotations

import argparse
import datetime as dt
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
PANELS = ANALYSIS / "data" / "panels" / "mf772"
SENIOR = {"S-NT", "S-BND", "S-DEB", "SRNT"}
MIN_SIZE = "100000"
SCRIPT = "scripts/pivot_trace_defaulters_pull.py"


def defaulter_cusips() -> tuple[list[str], int]:
    months = pd.read_parquet(PANELS / "issuer_month.parquet",
                             columns=["permno", "default_narrow", "trace_bond_issuer"])
    permnos = months.loc[months["default_narrow"] & months["trace_bond_issuer"], "permno"].unique()
    link = pd.read_parquet(PHASE1 / "bond_link_2026-11-16_v001.parquet")
    cusips = link.loc[link["permno"].isin(permnos), "cusip"].astype(str).str[:9].unique()
    return sorted(cusips), len(permnos)


def record(path: Path, query: str, started: str, params: dict, coverage: str, level: str,
           keys: list[str], notes: str) -> None:
    manifest.append_row(SNAP / "_manifest.csv", manifest.build_row(
        path, repo_root=ANALYSIS, source="WRDS",
        endpoint="postgres wrds-pgdata.wharton.upenn.edu", query_id=query,
        pull_timestamp_utc=started, parameters=json.dumps(params), date_coverage=coverage,
        aggregation_level=level, reproduction=SCRIPT, collection_script=SCRIPT,
        provenance="full", notes=notes, key_columns=keys))


def master(cusips: list[str], tag: str) -> pd.DataFrame:
    path = SNAP / f"trace_master_defaulters_{tag}_v001.parquet"
    if path.exists():
        return pd.read_parquet(path)
    started = dt.datetime.now(dt.UTC).isoformat(timespec="seconds")
    listed = ",".join(f"'{c}'" for c in cusips)
    with wrds_db.connect() as con, con.cursor() as cur:
        cur.execute(f"select * from trace.camasterfile where cusip_id in ({listed})")
        raw = pd.DataFrame(cur.fetchall(), columns=[d[0] for d in cur.description])
    # one row per bond: the latest non-missing value of each field across the master history
    terms = raw.sort_values(["cusip_id", "stdt"]).groupby("cusip_id").last().reset_index()
    terms["mtrty_dt"] = pd.to_datetime(terms["mtrty_dt"])
    terms["seniority"] = terms["debt_type_cd"].map(
        lambda c: "senior unsecured" if c in SENIOR else ("unknown" if pd.isna(c) else "other"))
    terms["keep"] = ((terms["cpn_type_cd"] == "FXPV") & (terms["cnvrb_fl"] == "N")
                     & (terms["mtrty_dt"] >= "2014-01-01") & (terms["seniority"] != "other"))
    terms.to_parquet(path, index=False)
    record(path, "trace.camasterfile (inline select)", started, {"cusips": len(cusips)},
           "as of pull", "bond (licensed, gitignored)", ["cusip_id"],
           f"{int(terms['keep'].sum())} of {len(terms)} bonds pass the benchmark filter")
    return terms


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tag", default=dt.date.today().isoformat())
    parser.add_argument("--years", default="2014-2025")
    args = parser.parse_args()
    cusips, issuers = defaulter_cusips()
    terms = master(cusips, args.tag)
    keep = sorted(terms.loc[terms["keep"], "cusip_id"])
    kinds = terms.loc[terms["keep"], "seniority"].value_counts().to_dict()
    print(f"{issuers} bankrupt issuers, {len(cusips)} linked bonds, {len(terms)} in the master "
          f"file, {len(keep)} kept ({kinds})", flush=True)
    listed = ",".join(f"'{c}'" for c in keep)
    first, last = (int(y) for y in args.years.split("-"))
    for year in range(first, last + 1):
        path = SNAP / f"trace_weekly_defaulters_{year}_{args.tag}_v001.parquet"
        if path.exists():
            print(f"  {path.name} exists, skipped", flush=True)
            continue
        params = {"cusips": listed, "start": f"{year}-01-01", "end": f"{year + 1}-01-01",
                  "min_size": MIN_SIZE}
        started = dt.datetime.now(dt.UTC).isoformat(timespec="seconds")
        clock = time.monotonic()
        frame = wrds_db.run(QUERIES / "pv_trace_weekly.sql", params)
        frame["group"] = "defaulter"
        frame.to_parquet(path, index=False)
        record(path, "pv_trace_weekly.sql", started,
               {**{k: v for k, v in params.items() if k != "cusips"}, "cusips": len(keep)},
               f"{year}", "bond-week (licensed, gitignored)", ["cusip_id", "wk"],
               f"runtime {time.monotonic() - clock:.0f}s")
        print(f"  {year}: {len(frame)} bond-weeks, {frame['cusip_id'].nunique()} bonds "
              f"({time.monotonic() - clock:.0f}s)", flush=True)


if __name__ == "__main__":
    main()
