"""WRDS pulls for the MF772 private-credit pivot: bank exposure and daily stock prices.

    python scripts/pivot_wrds_pull.py [--tag 2026-11-18]

1. FR Y-9C loans to nondepository financial institutions (BHCKJ454) with size and capital,
   every bank holding company, 2018-01-01 to 2026-12-31.
2. The WRDS bank-to-CRSP link.
3. CRSP daily prices for the listed BDCs (same tickers as the SEC holdings pull).
4. CRSP daily prices for every linked bank that reported a positive J454 since 2022.

Every result is entity-level licensed data, so it is saved to the local snapshot folder with a
manifest row and is not part of this repository.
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
from pivot_sec_bdc_holdings import BDCS  # noqa: E402

from src import manifest  # noqa: E402
from src.survival import wrds_db  # noqa: E402

QUERIES = ANALYSIS / "queries" / "survival"
SNAP = ANALYSIS / "data" / "snapshots" / "survival-corps" / "pivot"
EXPOSURE_WINDOW = {"start": "2018-01-01", "end": "2027-01-01"}
PRICE_WINDOW = {"start": "2022-01-01", "end": "2025-12-31"}  # CRSP daily ends 2025-12-31


VERSION = "v002"  # v001 (same day) had WRDS duplicate rows and a doubled CGBD; superseded
NOTE = "supersedes v001: dedupes WRDS duplicate (rssd, date) rows and one-row-per-permno names"


def save(name: str, frame: pd.DataFrame, sql: str, params: dict, tag: str, started: str,
         seconds: float, keys: list[str], coverage: str) -> None:
    path = SNAP / f"{name}_{tag}_{VERSION}.parquet"
    if path.exists():
        raise FileExistsError(f"{path.name} exists; snapshots are immutable, pass a new --tag")
    frame.to_parquet(path, index=False)
    script = f"scripts/{Path(__file__).name}"
    manifest.append_row(SNAP / "_manifest.csv", manifest.build_row(
        path, repo_root=ANALYSIS, source="WRDS", endpoint="postgres wrds-pgdata.wharton.upenn.edu",
        query_id=sql, pull_timestamp_utc=started, parameters=json.dumps(params)[:2000],
        date_coverage=coverage, aggregation_level="entity-level (licensed, gitignored)",
        reproduction=script, collection_script=script, provenance="full",
        notes=f"runtime {seconds:.0f}s; {NOTE}", key_columns=keys))
    print(f"  wrote {path.name}: {len(frame)} rows ({seconds:.0f}s)", flush=True)


def run(sql: str, params: dict) -> tuple[pd.DataFrame, str, float]:
    started = dt.datetime.now(dt.UTC).isoformat(timespec="seconds")
    clock = time.monotonic()
    frame = wrds_db.run(QUERIES / sql, params)
    return frame, started, time.monotonic() - clock


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tag", default=dt.date.today().isoformat())
    args = parser.parse_args()
    SNAP.mkdir(parents=True, exist_ok=True)

    print("bank exposure (FR Y-9C J454)")
    exposure, started, secs = run("pv_bank_nbfi_exposure.sql", EXPOSURE_WINDOW)
    save("bank_nbfi_exposure", exposure, "pv_bank_nbfi_exposure.sql", EXPOSURE_WINDOW, args.tag,
         started, secs, ["rssd", "qdate"], "report dates 2018-01-01 to 2026-12-31")

    print("bank to CRSP link")
    link_params = {"start": PRICE_WINDOW["start"]}
    link, started, secs = run("pv_bank_crsp_link.sql", link_params)
    save("bank_crsp_link", link, "pv_bank_crsp_link.sql", link_params, args.tag, started, secs,
         ["rssd", "permco", "dt_start"], "link rows alive on or after 2022-01-01")

    print("BDC daily prices")
    tickers = ",".join(f"'{t}'" for t in BDCS)
    bdc_params = {**PRICE_WINDOW, "tickers": tickers}
    bdc, started, secs = run("pv_crsp_daily_tickers.sql", bdc_params)
    save("crsp_daily_bdc", bdc, "pv_crsp_daily_tickers.sql", bdc_params, args.tag, started, secs,
         ["permno", "date"], f"{PRICE_WINDOW['start']} to {PRICE_WINDOW['end']}")

    print("bank daily prices")
    exposure["qdate"] = pd.to_datetime(exposure["qdate"])
    lenders = exposure.loc[(exposure["qdate"] >= PRICE_WINDOW["start"])
                           & (exposure["nbfi_loans"] > 0), "rssd"].unique()
    permcos = sorted(link.loc[link["rssd"].isin(lenders), "permco"].astype(int).unique())
    print(f"  {len(lenders)} lending BHCs, {len(permcos)} linked permcos")
    bank_params = {**PRICE_WINDOW, "permcos": ",".join(map(str, permcos))}
    banks, started, secs = run("pv_crsp_daily_permcos.sql", bank_params)
    save("crsp_daily_banks", banks, "pv_crsp_daily_permcos.sql", bank_params, args.tag, started,
         secs, ["permno", "date"], f"{PRICE_WINDOW['start']} to {PRICE_WINDOW['end']}")


if __name__ == "__main__":
    main()
