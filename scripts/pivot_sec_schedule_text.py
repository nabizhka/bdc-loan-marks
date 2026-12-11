"""Industry and maturity for every BDC position, from the printed schedule (2026-11-20).

    python scripts/pivot_sec_schedule_text.py [--tag 2026-11-20] [--positions <tag>]

For each filing in the holdings snapshot, the filing's main HTML document (the inline-XBRL
.htm whose stem the extracted *_htm.xml instance shares) is fetched from EDGAR and read by
src/survival/html_schedule.py. Rows join to positions through the XBRL context, so the output
has the snapshot's (accession, identifier) key. Per-filing results are cached in
sec_cache_html/, so a rerun resumes. Public data with a generic User-Agent, saved to the
gitignored snapshot folder with a manifest row. Sector buckets are NOT assigned here; the raw
labels are kept and src/survival/sectors.py maps them in the panel build.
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
sys.path.insert(0, str(ANALYSIS / "scripts"))
from pivot_sec_bdc_holdings import SNAP, get  # noqa: E402

from src import manifest  # noqa: E402
from src.survival import html_schedule  # noqa: E402
from src.survival.sectors import sector_of  # noqa: E402

CACHE = SNAP / "sec_cache_html_v2"  # v002 adds lien_heading, type_column and MM/YY dates
VERSION = "v002"
COLUMNS = ["identifier", "context", "maturity_html", "maturity_text", "industry_column",
           "description", "heading", "sector_heading", "lien_heading", "type_column"]


def document_url(instance: str) -> str:
    return instance.replace("_htm.xml", ".htm") if instance.endswith("_htm.xml") else instance


def one(ticker: str, accession: str, period: str, instance: str) -> pd.DataFrame:
    cached = CACHE / f"{ticker}_{accession}.parquet"
    if cached.exists():
        return pd.read_parquet(cached)
    rows = html_schedule.parse(get(document_url(instance)), period, sector_of) if instance else []
    frame = pd.DataFrame(rows, columns=COLUMNS).assign(accession=accession, ticker=ticker)
    frame["maturity_html"] = pd.to_datetime(frame["maturity_html"]).dt.date
    frame.to_parquet(cached, index=False)
    return frame


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tag", default=dt.date.today().isoformat())
    parser.add_argument("--positions", default="2026-11-19")
    args = parser.parse_args()
    started = dt.datetime.now(dt.UTC).isoformat(timespec="seconds")
    CACHE.mkdir(exist_ok=True)
    source = SNAP / f"sec_bdc_positions_{args.positions}_v001.parquet"
    filings = (pd.read_parquet(source, columns=["ticker", "accession", "period", "instance"])
               .drop_duplicates("accession").sort_values(["ticker", "period"]))
    parts, failed = [], []
    for i, f in enumerate(filings.itertuples(), start=1):
        t0 = time.time()
        try:
            frame = one(f.ticker, f.accession, f.period, f.instance)
        except Exception as error:  # noqa: BLE001 - log and continue; the rerun retries it
            failed.append(f.accession)
            print(f"[{i}/{len(filings)}] {f.ticker} {f.period} FAILED: {error}", flush=True)
            continue
        parts.append(frame)
        print(f"[{i}/{len(filings)}] {f.ticker} {f.period}: {len(frame)} rows, "
              f"{time.time() - t0:.1f}s", flush=True)
    if failed:
        raise SystemExit(f"{len(failed)} filings failed; rerun to retry them: {failed[:5]}")
    out = pd.concat(parts, ignore_index=True)
    path = SNAP / f"sec_bdc_schedule_text_{args.tag}_{VERSION}.parquet"
    if path.exists():
        raise FileExistsError(f"{path.name} exists; snapshots are immutable, pass a new --tag")
    out.to_parquet(path, index=False)
    script = f"scripts/{Path(__file__).name}"
    manifest.append_row(SNAP / "_manifest.csv", manifest.build_row(
        path, repo_root=ANALYSIS, source="SEC EDGAR filing documents (HTML schedule)",
        endpoint="www.sec.gov/Archives/edgar/data/<cik>/<accession>/<doc>.htm",
        query_id="html_schedule.parse", pull_timestamp_utc=started,
        parameters=json.dumps({"positions": source.name}),
        date_coverage=f"{filings['period'].min()} to {filings['period'].max()}",
        aggregation_level="position (public, large)", reproduction=script,
        collection_script=script, provenance="full",
        notes="joined to positions via XBRL context; first occurrence per context kept",
        key_columns=["accession", "context"]))
    print(f"wrote {path.name}: {len(out)} rows from {len(filings)} filings")


if __name__ == "__main__":
    main()
