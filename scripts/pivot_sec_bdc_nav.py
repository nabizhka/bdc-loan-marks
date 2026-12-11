"""Quarterly NAV per share, total assets and liabilities of the BDCs from SEC companyfacts.

    python scripts/pivot_sec_bdc_nav.py [--tag 2026-11-19]

One request per BDC (listed and non-traded) to data.sec.gov/api/xbrl/companyfacts. Concepts:
us-gaap:NetAssetValuePerShare, Assets and Liabilities, kept for balance-sheet dates from
2021-12-31 on; one row per fund-date with the three side by side. The 2026-11-18 run pulled
NAV per share for the 24 listed funds only. When several filings report the same date
(a 10-Q and the next 10-K's comparative), the earliest filing is kept: that is the number the
market saw first. Public data, saved next to the holdings snapshot with a manifest row.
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
sys.path.insert(0, str(ANALYSIS / "scripts"))
from pivot_sec_bdc_holdings import BDCS, NONTRADED, SNAP, get  # noqa: E402

from src import manifest  # noqa: E402

# v002 (2026-11-19) adds LongTermDebt, the debt in the 1940 Act asset-coverage test (22 of 24 listed
# funds tag it), for the Black-Cox barrier in the merged design.
CONCEPTS = {"NetAssetValuePerShare": "nav", "Assets": "assets", "Liabilities": "liabilities",
            "LongTermDebt": "debt"}
VERSION = "v002"


def nav_rows(ticker: str, cik: int) -> list[dict]:
    facts = json.loads(get(f"https://data.sec.gov/api/xbrl/companyfacts/CIK{cik:010d}.json"))
    gaap = facts.get("facts", {}).get("us-gaap", {})
    rows = []
    for concept, column in CONCEPTS.items():
        for unit, items in gaap.get(concept, {}).get("units", {}).items():
            for item in items:
                if (item.get("form") in ("10-Q", "10-K") and item["end"] >= "2021-12-31"
                        and "start" not in item):  # balance-sheet instants only
                    rows.append({"ticker": ticker, "cik": cik, "date": item["end"],
                                 "concept": column, "value": item["val"], "unit": unit,
                                 "filed": item["filed"], "accession": item["accn"]})
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tag", default=dt.date.today().isoformat())
    args = parser.parse_args()
    started = dt.datetime.now(dt.UTC).isoformat(timespec="seconds")
    rows = []
    for ticker, cik in (BDCS | NONTRADED).items():
        got = nav_rows(ticker, cik)
        print(f"{ticker}: {len(got)} NAV facts", flush=True)
        rows += got
    long = (pd.DataFrame(rows).sort_values(["ticker", "date", "concept", "filed"])
            .drop_duplicates(["ticker", "date", "concept"], keep="first"))
    frame = long.pivot(index=["ticker", "cik", "date"], columns="concept", values="value")
    first_filed = long.groupby(["ticker", "date"])["filed"].min().rename("filed")
    frame = frame.join(first_filed).reset_index()
    frame = frame[frame["date"].str[5:].isin(["03-31", "06-30", "09-30", "12-31"])]
    path = SNAP / f"sec_bdc_nav_{args.tag}_{VERSION}.parquet"
    if path.exists():
        raise FileExistsError(f"{path.name} exists; snapshots are immutable, pass a new --tag")
    frame.to_parquet(path, index=False)
    script = f"scripts/{Path(__file__).name}"
    manifest.append_row(SNAP / "_manifest.csv", manifest.build_row(
        path, repo_root=ANALYSIS, source="SEC EDGAR companyfacts",
        endpoint="data.sec.gov/api/xbrl/companyfacts", query_id="us-gaap:" + ",".join(CONCEPTS),
        pull_timestamp_utc=started, parameters=json.dumps({"since": "2021-12-31"}),
        date_coverage="balance-sheet dates 2021-12-31 onward", aggregation_level="BDC x quarter",
        reproduction=script, collection_script=script, provenance="full",
        notes="public data; earliest filing kept per fund-date-concept; quarter-ends only",
        key_columns=["ticker", "date"]))
    print(f"wrote {path.name}: {len(frame)} rows, {frame.ticker.nunique()} BDCs")


if __name__ == "__main__":
    main()
