"""TRACE master-file terms for the public notes of the non-traded funds (2026-11-21).

    python scripts/pivot_nontraded_notes_master.py [--tag 2026-11-21]

The 11 non-traded funds have no share price, so their notes are the only market price they
have. Their CUSIPs are not in the bond-CRSP link (no permno), so this finds them by issuer name
in trace.camasterfile (FISD is not in our WRDS subscription). Bloomberg v9 then prices them.
KFIT and OTIC have no notes in the master file. One row per CUSIP: the latest master record.
Saves trace_master_nontraded_<tag>_v001.parquet with a manifest row. Licensed, gitignored.
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import sys
from pathlib import Path

import pandas as pd

ANALYSIS = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ANALYSIS))
from src import manifest  # noqa: E402
from src.survival import wrds_db  # noqa: E402

SNAP = ANALYSIS / "data" / "snapshots" / "survival-corps" / "pivot"
SCRIPT = "scripts/pivot_nontraded_notes_master.py"
FUNDS = {  # issuer_nm pattern in the master file: fund ticker in fund_quarter
    "APOLLO DEBT SOLUTIONS BDC%": "ADS",
    "ARES STRATEGIC INCOME F%": "ASIF",
    "BLACKSTONE PRIVATE CR%": "BCRED",
    "BLUE OWL CR INCOME%": "OCIC",
    "BLUE OWL CREDIT INCOME%": "OCIC",
    "OWL ROCK CORE INCOME%": "OCIC",
    "GOLDMAN SACHS PRIVATE CR%": "GSCR",
    "GOLUB CAP PRIVATE CR%": "GCRED",
    "HPS CORPORATE LENDING%": "HLEND",
    "NORTH HAVEN PRIVATE INCOME%": "NHPIF",
    "OAKTREE STRATEGIC CR%": "OSCF",
}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tag", default=dt.date.today().isoformat())
    args = parser.parse_args()
    path = SNAP / f"trace_master_nontraded_{args.tag}_v001.parquet"
    if path.exists():
        raise FileExistsError(f"{path.name} exists; snapshots are immutable, pass a new --tag")
    started = dt.datetime.now(dt.UTC).isoformat(timespec="seconds")
    where = " or ".join(f"issuer_nm ilike '{p}'" for p in FUNDS)
    query = ("select distinct on (cusip_id) cusip_id, issuer_nm, company_symbol, scrty_ds, "
             "debt_type_cd, cpn_rt, cpn_type_cd, mtrty_dt, ind_144a, cnvrb_fl, grade, stdt, enddt "
             f"from trace.camasterfile where {where} order by cusip_id, enddt desc")
    with wrds_db.connect() as con, con.cursor() as cur:
        cur.execute("set statement_timeout = 240000")
        cur.execute(query)
        frame = pd.DataFrame(cur.fetchall(), columns=[d[0] for d in cur.description])
    upper = frame["issuer_nm"].str.upper()
    frame["fund"] = None
    for pattern, ticker in FUNDS.items():
        frame.loc[upper.str.startswith(pattern.rstrip("%")), "fund"] = ticker
    frame["cpn_rt"] = pd.to_numeric(frame["cpn_rt"], errors="coerce")
    for c in ("mtrty_dt", "stdt", "enddt"):
        frame[c] = pd.to_datetime(frame[c], errors="coerce")
    frame = frame.sort_values(["fund", "mtrty_dt", "cusip_id"]).reset_index(drop=True)
    frame.to_parquet(path, index=False)
    manifest.append_row(SNAP / "_manifest.csv", manifest.build_row(
        path, repo_root=ANALYSIS, source="WRDS",
        endpoint="postgres wrds-pgdata.wharton.upenn.edu",
        query_id="trace.camasterfile (inline select)",
        pull_timestamp_utc=started, parameters=json.dumps({"issuer_patterns": list(FUNDS)}),
        date_coverage=f"maturities {frame['mtrty_dt'].min():%Y-%m-%d} to "
                      f"{frame['mtrty_dt'].max():%Y-%m-%d}",
        aggregation_level="security-level terms (licensed, gitignored)", reproduction=SCRIPT,
        collection_script=SCRIPT, provenance="full",
        notes="latest master record per CUSIP for non-traded BDC issuers",
        key_columns=["cusip_id"]))
    by_fund = frame["fund"].value_counts().to_dict()
    print(f"wrote {path.name}: {len(frame)} notes; by fund {by_fund}")


if __name__ == "__main__":
    main()
