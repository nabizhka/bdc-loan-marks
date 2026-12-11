"""CRSP firm-months and delistings for the H8 physical default model (2026-11-19).

    python scripts/pivot_crsp_hazard_pull.py [--tag 2026-11-19]

Window 2012-01-01 to 2026-01-01: two years of history before the 2014 bond sample starts, for the
trailing return and volatility covariates. Both files are licensed and gitignored.
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import sys
import time
from pathlib import Path

ANALYSIS = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ANALYSIS))
from src import manifest  # noqa: E402
from src.survival import wrds_db  # noqa: E402

QUERIES = ANALYSIS / "queries" / "survival"
SNAP = ANALYSIS / "data" / "snapshots" / "survival-corps" / "pivot"
WINDOW = {"start": "2012-01-01", "end": "2026-01-01"}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tag", default=dt.date.today().isoformat())
    args = parser.parse_args()
    for name, sql, keys in (("crsp_firm_month", "pv_crsp_firm_month.sql", ["permno", "month_end"]),
                            ("crsp_delists", "pv_crsp_delists.sql", ["permno", "delistingdt"])):
        path = SNAP / f"{name}_{args.tag}_v001.parquet"
        if path.exists():
            raise FileExistsError(f"{path.name} exists; snapshots are immutable")
        started = dt.datetime.now(dt.UTC).isoformat(timespec="seconds")
        clock = time.monotonic()
        frame = wrds_db.run(QUERIES / sql, WINDOW)
        frame.to_parquet(path, index=False)
        script = f"scripts/{Path(__file__).name}"
        manifest.append_row(SNAP / "_manifest.csv", manifest.build_row(
            path, repo_root=ANALYSIS, source="WRDS",
            endpoint="postgres wrds-pgdata.wharton.upenn.edu", query_id=sql,
            pull_timestamp_utc=started, parameters=json.dumps(WINDOW),
            date_coverage=f"{WINDOW['start']} to {WINDOW['end']}",
            aggregation_level="firm-month (licensed, gitignored)", reproduction=script,
            collection_script=script, provenance="full",
            notes=f"runtime {time.monotonic() - clock:.0f}s", key_columns=keys))
        print(f"  wrote {path.name}: {len(frame)} rows", flush=True)


if __name__ == "__main__":
    main()
