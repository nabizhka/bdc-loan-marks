"""Third non-Bloomberg pull for MF772 (2026-11-20): what the project database still lacked.

    python scripts/pivot_extra_pull_2.py [--tag 2026-11-20] [--part sec,y9c,fred,gsw,ff]

1. sec   SEC companyfacts for every BDC (listed and non-traded): net investment income, total
         investment income, interest expense, distributions per share, shares outstanding,
         unfunded commitments. Kept LONG (one row per fact with its start/end), so the panel
         builder decides how to turn year-to-date facts into quarters. Earliest filing per fact.
2. y9c   FR Y-9C 2026 split of loans to nondepository financial institutions, incl. loans to
         business credit intermediaries (BHCKPV06), from 2026-03-31 (pv_bank_y9c_nbfi_split.sql).
3. fred  The FRED rate list again, now from 2013 (the bond benchmark starts in 2014), plus
         20y/30y Treasuries, Moody's Baa minus 10y, and the ICE BofA IG and HY option-adjusted
         spreads (FRED only serves recent years of the ICE series; whatever it serves is kept).
4. gsw   The Fed's GSW zero curve from 2013-01-01 (the 2026-11-19 snapshot starts in 2018).
5. ff    Ken French daily factors (Mkt-RF, SMB, HML, RF) and momentum, from 2013.
Every file lands in the gitignored snapshot folder with a manifest row.
"""
from __future__ import annotations

import argparse
import datetime as dt
import io
import json
import sys
import zipfile
from pathlib import Path

import pandas as pd

ANALYSIS = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ANALYSIS))
sys.path.insert(0, str(ANALYSIS / "scripts"))
from pivot_extra_pull import (  # noqa: E402
    FRED,
    GSW_URL,
    LICENSED,
    QUERIES,
    SNAP,
    WRDS_HOST,
    fetch,
    now,
)
from pivot_sec_bdc_holdings import BDCS, NONTRADED, get  # noqa: E402

from src import manifest  # noqa: E402
from src.survival import wrds_db  # noqa: E402

VERSION = "v001"
SINCE = "2013-01-01"
SEC_CONCEPTS = {
    "us-gaap": ["NetInvestmentIncome", "GrossInvestmentIncomeOperating",
                "InvestmentIncomeInterestAndDividend", "InvestmentIncomeInterest",
                "InterestExpense", "InterestExpenseDebt", "InterestExpenseNonoperating",
                "InvestmentCompanyDistributionToShareholdersPerShare",
                "CommonStockDividendsPerShareDeclared",
                "DistributionMadeToLimitedPartnerDistributionsPaidPerUnit",
                "InvestmentCompanyInvestmentIncomeLossPerShare", "SharesOutstanding",
                "InvestmentCompanyFinancialCommitmentToInvesteeFutureAmount", "NetAssets",
                "AssetsNet", "StockholdersEquity"],
    "dei": ["EntityCommonStockSharesOutstanding"],
}
# Added 2026-11-21 (part "sec_extra"): the tags the funds use where the list above is empty.
# Interest expense, NII, total debt where LongTermDebt is missing, and total common shares.
SEC_EXTRA = {"us-gaap": ["InterestExpenseOperating", "InterestExpenseBorrowings",
                         "InterestAndDebtExpense", "InvestmentIncomeNet",
                         "DebtLongtermAndShorttermCombinedAmount", "DebtInstrumentCarryingAmount",
                         "LineOfCredit", "CommonStockSharesOutstanding"]}
FRED_EXTRA = ["DGS20", "DGS30", "BAA10Y", "BAMLC0A0CM", "BAMLH0A0HYM2", "BAMLH0A3HYC"]
FRED_URL = "https://fred.stlouisfed.org/graph/fredgraph.csv?id={series}&cosd=" + SINCE
FF = {"ff3": "F-F_Research_Data_Factors_daily_CSV.zip", "mom": "F-F_Momentum_Factor_daily_CSV.zip"}
FF_URL = "https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/ftp/{name}"


def save(name: str, frame: pd.DataFrame, *, source: str, endpoint: str, query_id: str,
         params: dict, tag: str, started: str, coverage: str, keys: list[str]) -> None:
    path = SNAP / f"{name}_{tag}_{VERSION}.parquet"
    if path.exists():
        print(f"  {path.name} exists, skipped")
        return
    frame.to_parquet(path, index=False)
    script = f"scripts/{Path(__file__).name}"
    manifest.append_row(SNAP / "_manifest.csv", manifest.build_row(
        path, repo_root=ANALYSIS, source=source, endpoint=endpoint, query_id=query_id,
        pull_timestamp_utc=started, parameters=json.dumps(params)[:2000], date_coverage=coverage,
        aggregation_level=LICENSED if source == "WRDS" else "series-level",
        reproduction=script, collection_script=script, provenance="full", notes="",
        key_columns=keys))
    print(f"  wrote {path.name}: {len(frame)} rows", flush=True)


def sec_frame(concept_map: dict[str, list[str]] = SEC_CONCEPTS) -> pd.DataFrame:
    rows = []
    for ticker, cik in (BDCS | NONTRADED).items():
        facts = json.loads(get(f"https://data.sec.gov/api/xbrl/companyfacts/CIK{cik:010d}.json"))
        for taxonomy, concepts in concept_map.items():
            space = facts.get("facts", {}).get(taxonomy, {})
            for concept in concepts:
                for unit, items in space.get(concept, {}).get("units", {}).items():
                    for item in items:
                        if item.get("form") not in ("10-Q", "10-K", "10-Q/A", "10-K/A"):
                            continue
                        if item["end"] < "2021-06-30":
                            continue
                        rows.append({"ticker": ticker, "cik": cik, "concept": concept,
                                     "unit": unit, "start": item.get("start"), "end": item["end"],
                                     "value": item["val"], "form": item["form"],
                                     "fy": item.get("fy"), "fp": item.get("fp"),
                                     "filed": item["filed"], "accession": item["accn"]})
        print(f"  {ticker}: {sum(r['ticker'] == ticker for r in rows)} facts", flush=True)
    frame = pd.DataFrame(rows).sort_values(["ticker", "concept", "start", "end", "filed"])
    return frame.drop_duplicates(["ticker", "concept", "unit", "start", "end"], keep="first")


def fred_frame(series_list: list[str]) -> pd.DataFrame:
    parts = []
    for series in series_list:
        try:
            raw = pd.read_csv(io.StringIO(fetch(FRED_URL.format(series=series))))
        except OSError as error:
            print(f"  FRED {series}: {error}; skipped")
            continue
        raw.columns = ["date", "value"]
        raw["value"] = pd.to_numeric(raw["value"], errors="coerce")
        raw = raw.dropna().assign(series=series)
        print(f"  FRED {series}: {raw['date'].min()} to {raw['date'].max()}, {len(raw)} days")
        parts.append(raw)
    return pd.concat(parts, ignore_index=True)[["series", "date", "value"]]


def gsw_frame() -> pd.DataFrame:
    lines = fetch(GSW_URL).splitlines()
    header = next(i for i, line in enumerate(lines) if line.startswith("Date,"))
    frame = pd.read_csv(io.StringIO("\n".join(lines[header:]))).rename(columns={"Date": "date"})
    keep = ["date"] + [c for c in frame.columns if c.startswith(("SVENY", "BETA", "TAU"))]
    return frame.loc[frame["date"] >= SINCE, keep].reset_index(drop=True)


def ff_frame() -> pd.DataFrame:
    import urllib.request
    parts = []
    for key, name in FF.items():
        request = urllib.request.Request(FF_URL.format(name=name),
                                         headers={"User-Agent": "academic-research-probe"})
        with urllib.request.urlopen(request, timeout=120) as response:
            archive = zipfile.ZipFile(io.BytesIO(response.read()))
        text = archive.read(archive.namelist()[0]).decode("latin-1").splitlines()
        start = next(i for i, line in enumerate(text) if line.strip().startswith(","))
        body = [text[start]] + [line for line in text[start + 1:]
                                if len(line.split(",")[0].strip()) == 8
                                and line.split(",")[0].strip().isdigit()]
        frame = pd.read_csv(io.StringIO("\n".join(body)))
        frame = frame.rename(columns={frame.columns[0]: "date"})
        frame.columns = [c.strip() for c in frame.columns]
        frame["date"] = pd.to_datetime(frame["date"].astype(str), format="%Y%m%d").dt.date
        parts.append(frame.set_index("date"))
        print(f"  French {key}: {frame['date'].min()} to {frame['date'].max()}")
    out = parts[0].join(parts[1], how="left").reset_index()
    return out[out["date"] >= dt.date(2013, 1, 1)]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tag", default=dt.date.today().isoformat())
    parser.add_argument("--part", default="sec,y9c,fred,gsw,ff")
    args = parser.parse_args()
    parts = set(args.part.split(","))
    common = {"tag": args.tag}
    if "sec" in parts:
        started, frame = now(), sec_frame()
        save("sec_bdc_fundamentals", frame, source="SEC EDGAR companyfacts",
             endpoint="data.sec.gov/api/xbrl/companyfacts",
             query_id=",".join(f"{t}:{c}" for t, cs in SEC_CONCEPTS.items() for c in cs),
             params={"since_end": "2021-06-30"}, started=started,
             coverage=f"{frame['end'].min()} to {frame['end'].max()}",
             keys=["ticker", "concept", "unit", "start", "end"], **common)
    if "sec_extra" in parts:
        started, frame = now(), sec_frame(SEC_EXTRA)
        save("sec_bdc_fundamentals_extra", frame, source="SEC EDGAR companyfacts",
             endpoint="data.sec.gov/api/xbrl/companyfacts",
             query_id=",".join(f"{t}:{c}" for t, cs in SEC_EXTRA.items() for c in cs),
             params={"since_end": "2021-06-30"}, started=started,
             coverage=f"{frame['end'].min()} to {frame['end'].max()}",
             keys=["ticker", "concept", "unit", "start", "end"], **common)
    if "y9c" in parts:
        window = {"start": "2026-01-01", "end": "2027-01-01"}
        started = now()
        frame = wrds_db.run(QUERIES / "pv_bank_y9c_nbfi_split.sql", window)
        save("bank_y9c_nbfi_split", frame, source="WRDS", endpoint=WRDS_HOST,
             query_id="pv_bank_y9c_nbfi_split.sql", params=window, started=started,
             coverage=f"{frame['qdate'].min()} to {frame['qdate'].max()}",
             keys=["rssd", "qdate"], **common)
    if "fred" in parts:
        started, frame = now(), fred_frame(FRED + FRED_EXTRA)
        save("fred_rates", frame, source="FRED", endpoint="fred.stlouisfed.org fredgraph.csv",
             query_id=",".join(FRED + FRED_EXTRA), params={"cosd": SINCE}, started=started,
             coverage=f"{frame['date'].min()} to {frame['date'].max()}",
             keys=["series", "date"], **common)
    if "gsw" in parts:
        started, frame = now(), gsw_frame()
        save("gsw_zero_curve", frame, source="Federal Reserve", endpoint=GSW_URL,
             query_id="feds200628", params={"from": SINCE}, started=started,
             coverage=f"{frame['date'].min()} to {frame['date'].max()}", keys=["date"], **common)
    if "ff" in parts:
        started, frame = now(), ff_frame()
        save("ff_factors_daily", frame, source="Kenneth R. French Data Library",
             endpoint=FF_URL.format(name="{ff3,mom}"), query_id=",".join(FF.values()),
             params={"from": SINCE}, started=started,
             coverage=f"{frame['date'].min()} to {frame['date'].max()}", keys=["date"], **common)


if __name__ == "__main__":
    main()
