"""Per-loan holdings of listed and non-traded BDCs from SEC XBRL (MF772 private-credit study).

    python scripts/pivot_sec_bdc_holdings.py [--set all] [--tag 2026-11-19]

For each BDC below, every 10-Q and 10-K whose period ends on or after --since is fetched from
EDGAR. The XBRL instance (`*_htm.xml`) is parsed for contexts on the InvestmentIdentifierAxis
dimension (prefix `us-gaap:` from 2024, `us-gaap-supplement:` before) at the filing's own
balance-sheet date. The fields kept and the parsing rules (incl. the non-accrual flag from XBRL
footnotes) are in src/survival/xbrl_schedule.py. Tagged 2026-11-18 run: value, cost, principal
only; 2026-11-19 run: all fields, plus the non-traded funds.
One filing per period: the original, or an amendment only if the original yields no positions.
Where SEC did not extract the instance (*_htm.xml), facts are read from the inline-XBRL document.

SEC data is public, but the position file is large, so it lives in the gitignored snapshot folder
with a manifest row. Per-filing parses are cached there, so a rerun resumes. A generic
User-Agent is used on purpose (no personal contact details go to the SEC).
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import re
import sys
import time
import urllib.request
from pathlib import Path

import pandas as pd

ANALYSIS = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ANALYSIS))
from src import manifest  # noqa: E402
from src.survival.xbrl_schedule import COLUMNS, NUMERIC, TEXT, parse  # noqa: E402

SNAP = ANALYSIS / "data" / "snapshots" / "survival-corps" / "pivot"
CACHE = SNAP / "sec_cache_v2"  # sec_cache/ holds the 2026-11-18 three-field parses
UA = {"User-Agent": "academic-research-probe contact@example.org"}
BDCS = {  # ticker: CIK, from https://www.sec.gov/files/company_tickers.json on 2026-11-18
    "ARCC": 1287750, "OBDC": 1655888, "GBDC": 1476765, "FSK": 1422183, "BXSL": 1736035,
    "PSEC": 1287032, "MAIN": 1396440, "HTGC": 1280784, "TSLX": 1508655, "GSBD": 1572694,
    "BBDC": 1379785, "OCSL": 1414932, "MFIC": 1278752, "NMFC": 1496099, "CGBD": 1544206,
    "TCPC": 1370755, "SLRC": 1418076, "CSWC": 17313, "TRIN": 1786108, "FDUS": 1513363,
    "PFLT": 1504619, "CCAP": 1633336, "KBDC": 1747172, "MSDL": 1782524,
}
NONTRADED = {  # non-traded (perpetual) BDCs, CIKs from EDGAR company search on 2026-11-19
    "BCRED": 1803498, "HLEND": 1838126, "ADS": 1837532, "OCIC": 1812554, "OTIC": 1869453,
    "ASIF": 1918712, "NHPIF": 1851322, "OSCF": 1872371, "GSCR": 1920145, "KFIT": 1930679,
    "GCRED": 1930087,
}
MANAGER = {
    "ARCC": "Ares", "ASIF": "Ares", "OBDC": "Blue Owl", "OCIC": "Blue Owl", "OTIC": "Blue Owl",
    "GBDC": "Golub", "GCRED": "Golub", "FSK": "KKR/FS", "KFIT": "KKR/FS", "BXSL": "Blackstone",
    "BCRED": "Blackstone", "GSBD": "Goldman Sachs", "GSCR": "Goldman Sachs", "OCSL": "Oaktree",
    "OSCF": "Oaktree", "MFIC": "Apollo", "ADS": "Apollo", "MSDL": "Morgan Stanley",
    "NHPIF": "Morgan Stanley", "HLEND": "HPS", "TCPC": "BlackRock", "PSEC": "Prospect",
    "MAIN": "Main Street", "HTGC": "Hercules", "TSLX": "Sixth Street", "BBDC": "Barings",
    "NMFC": "New Mountain", "CGBD": "Carlyle", "SLRC": "SLR", "CSWC": "Capital Southwest",
    "TRIN": "Trinity", "FDUS": "Fidus", "PFLT": "PennantPark", "CCAP": "Crescent",
    "KBDC": "Kayne Anderson",
}  # HPS was bought by BlackRock in 2025; kept apart from TCPC (separate valuation teams)
LISTED_FROM = {"MSDL": "2024-01-24", "KBDC": "2024-05-22"}  # earlier quarters: non-traded
SUFFIX = re.compile(r"\b(inc|llc|lp|l\.p|corp|corporation|holdings?|co|ltd|the|parent|buyer|"
                    r"intermediate|midco|topco|bidco|acquisition|holdco)\b\.?")


def get(url: str) -> bytes:
    for attempt in range(4):
        try:
            time.sleep(0.15)  # SEC fair-access limit is 10 requests per second
            request = urllib.request.Request(url, headers=UA)
            return urllib.request.urlopen(request, timeout=120).read()
        except Exception:  # noqa: BLE001 - retry any transient network error, then re-raise
            if attempt == 3:
                raise
            time.sleep(5 * (attempt + 1))
    raise AssertionError("unreachable")


def filings(cik: int, since: str) -> list[dict]:
    """Every original 10-Q/10-K with a period of report on or after `since`."""
    sub = json.loads(get(f"https://data.sec.gov/submissions/CIK{cik:010d}.json"))
    pages = [sub["filings"]["recent"]]
    for extra in sub["filings"].get("files", []):
        pages.append(json.loads(get(f"https://data.sec.gov/submissions/{extra['name']}")))
    out = []
    for page in pages:
        for i, form in enumerate(page["form"]):
            if form in ("10-Q", "10-K", "10-Q/A", "10-K/A") and page["reportDate"][i] >= since:
                out.append({"form": form, "period": page["reportDate"][i],
                            "filed": page["filingDate"][i],
                            "accession": page["accessionNumber"][i]})
    unique = {f["accession"]: f for f in out}.values()
    return sorted(unique, key=lambda f: (f["period"], f["form"].endswith("/A"), f["filed"]))


def borrower_key(identifier: str) -> str:
    """Crude borrower name for cross-fund matching: text before the first | , or (."""
    head = re.split(r"\||,|\(| - ", identifier)[0].lower()
    return re.sub(r"[^a-z0-9]", "", SUFFIX.sub("", head))


def instance_url(cik: int, accession: str) -> tuple[str | None, bool]:
    """The extracted XBRL instance; else the inline-XBRL primary document; else nothing."""
    folder = f"https://www.sec.gov/Archives/edgar/data/{cik}/{accession.replace('-', '')}"
    items = json.loads(get(f"{folder}/index.json"))["directory"]["item"]
    names = [it["name"] for it in items if it["name"].endswith("_htm.xml")]
    if names:
        return f"{folder}/{names[0]}", False
    schema = [it["name"] for it in items if it["name"].endswith(".xsd")]
    if schema:  # an inline filing ships its own schema; its main document shares the stem
        main = schema[0][:-4] + ".htm"
        if any(it["name"] == main for it in items):
            return f"{folder}/{main}", True
    return None, False


def pull_one(ticker: str, cik: int, filing: dict) -> pd.DataFrame:
    cached = CACHE / f"{ticker}_{filing['accession']}.parquet"
    if cached.exists():
        return pd.read_parquet(cached)
    url, inline = instance_url(cik, filing["accession"])
    frame = pd.DataFrame(columns=COLUMNS)
    if url:
        frame = parse(get(url).decode("utf-8", "replace"), filing["period"], inline)
    frame = frame.assign(ticker=ticker, cik=cik, instance=url or "", **filing)
    frame.to_parquet(cached, index=False)
    return frame


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--since", default="2022-09-30")
    parser.add_argument("--tag", default=dt.date.today().isoformat())
    parser.add_argument("--only", nargs="*", default=None)
    parser.add_argument("--set", choices=["listed", "nontraded", "all"], default="all")
    args = parser.parse_args()
    CACHE.mkdir(parents=True, exist_ok=True)
    started = dt.datetime.now(dt.UTC).isoformat(timespec="seconds")
    frames, log = [], []
    universe = {"listed": BDCS, "nontraded": NONTRADED, "all": BDCS | NONTRADED}[args.set]
    for ticker, cik in universe.items():
        if args.only and ticker not in args.only:
            continue
        done: set[str] = set()
        for filing in filings(cik, args.since):
            if filing["period"] in done:
                continue
            try:
                frame = pull_one(ticker, cik, filing)
                status = "ok"
            except Exception as error:  # noqa: BLE001 - log and continue; reported in the filing log
                frame, status = pd.DataFrame(), f"error: {error}"
            if len(frame):
                done.add(filing["period"])
            frames.append(frame)
            log.append({"ticker": ticker, **filing, "positions": len(frame), "status": status})
            print(f"{ticker} {filing['form']} {filing['period']}: {len(frame)} positions {status}",
                  flush=True)
    positions = pd.concat([f for f in frames if len(f)], ignore_index=True)
    positions["borrower_key"] = positions["identifier"].map(borrower_key)
    positions["manager"] = positions["ticker"].map(MANAGER)
    listed_from = positions["ticker"].map(LISTED_FROM).fillna("1900-01-01")
    positions["traded"] = positions["ticker"].isin(BDCS) & (positions["period"] >= listed_from)
    out = SNAP / f"sec_bdc_positions_{args.tag}_v001.parquet"
    if out.exists():
        raise FileExistsError(f"{out.name} exists; snapshots are immutable, pass a new --tag")
    positions.to_parquet(out, index=False)
    log_path = SNAP / f"sec_bdc_filings_{args.tag}_v001.csv"
    pd.DataFrame(log).to_csv(log_path, index=False)
    script = f"scripts/{Path(__file__).name}"
    for path, keys, level in ((out, ["ticker", "period", "identifier"], "one row per loan"),
                              (log_path, ["ticker", "accession"], "filing")):
        manifest.append_row(SNAP / "_manifest.csv", manifest.build_row(
            path, repo_root=ANALYSIS, source="SEC EDGAR inline XBRL",
            endpoint="data.sec.gov submissions + Archives *_htm.xml",
            query_id="InvestmentIdentifierAxis facts " + ",".join([*NUMERIC.values(), *TEXT]),
            pull_timestamp_utc=started,
            parameters=json.dumps({"since": args.since, "set": args.set, "bdcs": universe}),
            date_coverage=f"periods {args.since} onward", aggregation_level=level,
            reproduction=script, collection_script=script, provenance="full",
            notes="public data; prior-period comparatives dropped; non_accrual from XBRL footnotes",
            key_columns=keys))
    print(f"wrote {out.name}: {len(positions)} rows")


if __name__ == "__main__":
    main()
