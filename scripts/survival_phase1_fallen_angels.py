"""Phase 1, H6 coverage: fallen-angel issuer events, validated against S&P where it exists.

    python scripts/survival_phase1_fallen_angels.py pull      # 3 WRDS snapshots
    python scripts/survival_phase1_fallen_angels.py count     # local, seconds

`pull` saves reference metadata (grade history, bond link, S&P ratings) as parquet under
data/snapshots/survival-corps/phase1/ (gitignored, licensed) with a committed _manifest.csv.
`count` reads only those snapshots. The database build uses the bond-to-CRSP link from `pull`.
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
from src.survival import fallen_angels as fa  # noqa: E402
from src.survival import wrds_db  # noqa: E402

QUERIES = ANALYSIS / "queries" / "survival"
SNAP = ANALYSIS / "data" / "snapshots" / "survival-corps" / "phase1"
OUT = ANALYSIS / "outputs" / "survival-corps" / "phase1"
TAG = "2026-11-16"

SNAPSHOTS = {
    "grade_history": ("p1_snap_grade_history.sql", {"start": "2014-01-01"}),
    "bond_link": ("p1_snap_bond_link.sql", {}),
    "sp_ratings": ("p1_snap_sp_ratings.sql", {"start": "2012-01-01", "end": "2017-03-01"}),
}
RULE = {"min_switched": 2, "min_share": 0.5, "gap_days": 365}
WINDOW = ("2014-01-01", "2026-01-01")
SP_WINDOW = ("2014-01-01", "2017-03-01")
MATCH_MONTHS = 3


def snapshot_path(name: str) -> Path:
    return SNAP / f"{name}_{TAG}_v001.parquet"


def pull() -> None:
    SNAP.mkdir(parents=True, exist_ok=True)
    for name, (sql, params) in SNAPSHOTS.items():
        path = snapshot_path(name)
        registered = set()
        if (SNAP / "_manifest.csv").exists():
            registered = set(pd.read_csv(SNAP / "_manifest.csv")["file_path"])
        if str(path.relative_to(ANALYSIS)) in registered:
            print(f"  {path.name} exists and is manifested, skipped (snapshots are immutable)")
            continue
        started = dt.datetime.now(dt.UTC).isoformat(timespec="seconds")
        clock = time.monotonic()
        if path.exists():  # written by a run that crashed before its manifest row
            frame = pd.read_parquet(path)
            started = dt.datetime.fromtimestamp(path.stat().st_mtime, dt.UTC).isoformat(
                timespec="seconds")
        else:
            frame = wrds_db.run(QUERIES / sql, params)
            frame.to_parquet(path, index=False)
        seconds = time.monotonic() - clock
        manifest.append_row(SNAP / "_manifest.csv", manifest.build_row(
            path, repo_root=ANALYSIS, source="WRDS",
            endpoint="postgres wrds-pgdata.wharton.upenn.edu",
            query_id=sql, pull_timestamp_utc=started, parameters=json.dumps(params),
            date_coverage=json.dumps(params) if params else "full table",
            aggregation_level="row-level reference metadata (no prices)",
            reproduction=f"scripts/{Path(__file__).name} pull",
            collection_script=f"scripts/{Path(__file__).name}", provenance="full",
            notes=f"licensed WRDS data, gitignored; runtime {seconds:.0f}s"))
        print(f"  {path.name}: {len(frame):,} rows ({seconds:.0f}s)")


def count() -> None:
    history = pd.read_parquet(snapshot_path("grade_history"))
    link = pd.read_parquet(snapshot_path("bond_link"))
    ratings = pd.read_parquet(snapshot_path("sp_ratings"))
    senior = history[history["debt_type_cd"].notna()]

    results = {}
    for label, frame in (("senior_unsecured", senior), ("incl_no_debt_type", history)):
        months = fa.issuer_events(frame, link, start=WINDOW[0], end=WINDOW[1], **RULE)
        months["year"] = months["mon"].dt.year
        results[label] = months
        by_year = months.groupby("year").agg(
            issuer_months_any_switch=("permco", "size"),
            after_gap_rule=("first_in_gap", "sum"),
            after_share_rule=("passes_share", "sum"),
            events=("is_event", "sum"),
        ).reset_index()
        event_size = (months[months["is_event"]].groupby("year")["n_alive"].median()
                      .rename("median_bonds_alive_at_event"))
        by_year = by_year.merge(event_size, on="year", how="left")
        by_year.to_csv(OUT / f"fallen_angel_events_{label}_{TAG}.csv", index=False)
        print(f"\n{label}:\n{by_year.to_string(index=False)}\n  total events: "
              f"{int(by_year['events'].sum())}")

    falls = fa.sp_falls(ratings)
    falls = falls[(falls["mon"] >= SP_WINDOW[0]) & (falls["mon"] < SP_WINDOW[1])]
    bond_issuers = set(fa.link_issuers(senior.assign(stdt=pd.to_datetime(senior["stdt"])),
                                       link, on_date="stdt")["permco"])
    falls_in_universe = falls[falls["permco"].isin(bond_issuers)]
    rows = []
    for label, months in results.items():
        events = months[months["is_event"] & (months["mon"] >= SP_WINDOW[0])
                        & (months["mon"] < SP_WINDOW[1])]
        rows.append({
            "universe": label, "window": f"{SP_WINDOW[0]} to {SP_WINDOW[1]}",
            "match_months": MATCH_MONTHS,
            "sp_falls_all": len(falls), "sp_falls_bond_issuers": len(falls_in_universe),
            "trace_events": len(events),
            "sp_falls_found_by_trace": fa.match_rate(falls_in_universe, events, MATCH_MONTHS),
            "trace_events_confirmed_by_sp": fa.match_rate(events, falls, MATCH_MONTHS),
        })
    check = pd.DataFrame(rows)
    check.to_csv(OUT / f"fallen_angel_sp_check_{TAG}.csv", index=False)
    print("\nS&P check:\n" + check.to_string(index=False))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["pull", "count"])
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    {"pull": pull, "count": count}[args.mode]()


if __name__ == "__main__":
    main()
