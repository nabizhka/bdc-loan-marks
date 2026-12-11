"""Second pull for the MF772 private-credit pivot (2026-11-19): what the revised proposal added.

    python scripts/pivot_extra_pull.py [--tag 2026-11-19]

1. CRSP daily prices for the two leveraged-loan ETFs, BKLN and SRLN (the loan-market factor).
2. Latest CRSP ticker and CUSIP for every bank in the bank price snapshot (Bloomberg needs them).
3. Free rate curves: FRED daily SOFR and Treasury constant-maturity yields, and the Federal
   Reserve's Gurkaynak-Sack-Wright zero-coupon curve (feds200628.csv). These discount the loan
   cash flows in the implied-intensity step and give the risk-free rate in the Merton step.

Every file lands in the gitignored snapshot folder with a manifest row.
"""
from __future__ import annotations

import argparse
import datetime as dt
import io
import json
import sys
import time
import urllib.request
from pathlib import Path

import pandas as pd

ANALYSIS = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ANALYSIS))
from src import manifest  # noqa: E402
from src.survival import wrds_db  # noqa: E402

QUERIES = ANALYSIS / "queries" / "survival"
SNAP = ANALYSIS / "data" / "snapshots" / "survival-corps" / "pivot"
VERSION = "v001"
LICENSED = "entity-level (licensed, gitignored)"
WRDS_HOST = "postgres wrds-pgdata.wharton.upenn.edu"
AGENT = "academic-research-probe contact@example.org"
FRED = ["SOFR", "DGS1MO", "DGS3MO", "DGS6MO", "DGS1", "DGS2", "DGS3", "DGS5", "DGS7", "DGS10"]
FRED_URL = "https://fred.stlouisfed.org/graph/fredgraph.csv?id={series}&cosd=2018-01-01"
GSW_URL = "https://www.federalreserve.gov/data/yield-curve-tables/feds200628.csv"
ETF_WINDOW = {"tickers": "'BKLN','SRLN'", "start": "2022-01-01", "end": "2025-12-31"}


def now() -> str:
    return dt.datetime.now(dt.UTC).isoformat(timespec="seconds")


def save(name: str, frame: pd.DataFrame, *, source: str, endpoint: str, query_id: str,
         params: dict, tag: str, started: str, coverage: str, keys: list[str]) -> None:
    path = SNAP / f"{name}_{tag}_{VERSION}.parquet"
    if path.exists():
        raise FileExistsError(f"{path.name} exists; snapshots are immutable, pass a new --tag")
    frame.to_parquet(path, index=False)
    script = f"scripts/{Path(__file__).name}"
    manifest.append_row(SNAP / "_manifest.csv", manifest.build_row(
        path, repo_root=ANALYSIS, source=source, endpoint=endpoint, query_id=query_id,
        pull_timestamp_utc=started, parameters=json.dumps(params)[:2000], date_coverage=coverage,
        aggregation_level=LICENSED if source == "WRDS" else "series-level",
        reproduction=script, collection_script=script, provenance="full", notes="",
        key_columns=keys))
    print(f"  wrote {path.name}: {len(frame)} rows", flush=True)


def fetch(url: str) -> str:
    request = urllib.request.Request(url, headers={"User-Agent": AGENT})
    for attempt in range(3):
        try:
            with urllib.request.urlopen(request, timeout=120) as response:
                return response.read().decode("utf-8")
        except OSError:
            if attempt == 2:
                raise
            time.sleep(5)
    raise RuntimeError(url)


def fred_frame() -> pd.DataFrame:
    parts = []
    for series in FRED:
        raw = pd.read_csv(io.StringIO(fetch(FRED_URL.format(series=series))))
        raw.columns = ["date", "value"]
        raw["value"] = pd.to_numeric(raw["value"], errors="coerce")  # FRED writes '.' for holidays
        parts.append(raw.dropna().assign(series=series))
    return pd.concat(parts, ignore_index=True)[["series", "date", "value"]]


def gsw_frame() -> pd.DataFrame:
    text = fetch(GSW_URL)
    lines = text.splitlines()
    header = next(i for i, line in enumerate(lines) if line.startswith("Date,"))
    frame = pd.read_csv(io.StringIO("\n".join(lines[header:])))
    frame = frame.rename(columns={"Date": "date"})
    keep = ["date"] + [c for c in frame.columns if c.startswith(("SVENY", "BETA", "TAU"))]
    frame = frame[keep]
    return frame[frame["date"] >= "2018-01-01"].reset_index(drop=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tag", default=dt.date.today().isoformat())
    args = parser.parse_args()

    started = now()
    etf = wrds_db.run(QUERIES / "pv_crsp_daily_tickers.sql", ETF_WINDOW)
    save("crsp_daily_loan_etf", etf, source="WRDS", endpoint=WRDS_HOST,
         query_id="pv_crsp_daily_tickers.sql", params=ETF_WINDOW, tag=args.tag, started=started,
         coverage=f"{ETF_WINDOW['start']} to {ETF_WINDOW['end']}", keys=["permno", "date"])

    banks = pd.read_parquet(SNAP / "crsp_daily_banks_2026-11-18_v002.parquet")
    params = {"permnos": ",".join(str(p) for p in sorted(banks["permno"].unique()))}
    started = now()
    ids = wrds_db.run(QUERIES / "pv_bank_identifiers.sql", params)
    last = banks.groupby("permno")["date"].max().astype(str)
    ids["crsp_last_date"] = ids["permno"].map(last)
    save("bank_identifiers", ids, source="WRDS", endpoint=WRDS_HOST,
         query_id="pv_bank_identifiers.sql", params={"permnos": f"{len(ids)} permnos"},
         tag=args.tag, started=started, coverage="latest name record", keys=["permno"])

    started = now()
    rates = fred_frame()
    save("fred_rates", rates, source="FRED", endpoint="fred.stlouisfed.org fredgraph.csv",
         query_id=",".join(FRED), params={"cosd": "2018-01-01"}, tag=args.tag, started=started,
         coverage=f"{rates['date'].min()} to {rates['date'].max()}", keys=["series", "date"])

    started = now()
    gsw = gsw_frame()
    save("gsw_zero_curve", gsw, source="Federal Reserve", endpoint=GSW_URL,
         query_id="feds200628", params={"from": "2018-01-01"}, tag=args.tag, started=started,
         coverage=f"{gsw['date'].min()} to {gsw['date'].max()}", keys=["date"])


if __name__ == "__main__":
    main()
