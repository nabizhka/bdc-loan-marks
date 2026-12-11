"""The other XBRL dimensions on each position's context (2026-11-20).

    python scripts/pivot_sec_context_axes.py [--tag 2026-11-20]

The position parser (src/survival/xbrl_schedule.py) keeps every context on the
InvestmentIdentifierAxis and ignores any other axis on it. Some funds print a joint venture's
loan book in their own schedule and tag those rows with a second axis,
InvestmentCompanyNonconsolidatedSubsidiaryAxis, whose member names the venture (New Mountain:
NMFCSeniorLoanProgramIIILLCMember). This re-reads the same 533 filings as the position
snapshot and records, per (accession, identifier), the extra dimensions on its balance-sheet
contexts. rollup.py uses it to label joint-venture rows from the tags, not from names.

Saves sec_bdc_context_axes_<tag>_v001.parquet with a manifest row. Public data; a per-filing
cache makes reruns resume. Generic User-Agent, as in pivot_sec_bdc_holdings.py.
"""
from __future__ import annotations

import argparse
import datetime as dt
import html
import json
import re
import sys
from pathlib import Path

import pandas as pd

ANALYSIS = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ANALYSIS))
sys.path.insert(0, str(ANALYSIS / "scripts"))
from pivot_sec_bdc_holdings import get  # noqa: E402

from src import manifest  # noqa: E402
from src.survival.xbrl_schedule import CONTEXT, EXPLICIT, INSTANT, TYPED  # noqa: E402

SNAP = ANALYSIS / "data" / "snapshots" / "survival-corps" / "pivot"
POSITIONS = SNAP / "sec_bdc_positions_2026-11-19_v001.parquet"
CACHE = SNAP / "sec_cache_axes"
DIM = re.compile(r'dimension="([\w-]+:\w+)"\s*>\s*(?:<[^>]*>\s*)?([^<\s][^<]*?)\s*<', re.S)


def axes(doc: str, period: str) -> pd.DataFrame:
    """One row per (identifier, extra dimension=member) at the balance-sheet date; a row with an
    empty `extra` means the identifier also has a context with no other axis."""
    rows = []
    for _, body in CONTEXT.findall(doc):
        if "InvestmentIdentifierAxis" not in body:
            continue
        instant = INSTANT.search(body)
        member = (TYPED.search(body) or EXPLICIT.search(body)) if instant else None
        if not member or instant.group(1) != period:
            continue
        extra = sorted(f"{d.split(':')[1]}={m.strip()}" for d, m in DIM.findall(body)
                       if not d.endswith("InvestmentIdentifierAxis"))
        rows.append({"identifier": html.unescape(member.group(1)).strip(),
                     "extra": ";".join(extra)})
    return pd.DataFrame(rows, columns=["identifier", "extra"]).drop_duplicates()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tag", default=dt.date.today().isoformat())
    args = parser.parse_args()
    out = SNAP / f"sec_bdc_context_axes_{args.tag}_v001.parquet"
    if out.exists():
        raise FileExistsError(f"{out.name} exists; snapshots are immutable")
    CACHE.mkdir(exist_ok=True)
    started = dt.datetime.now(dt.UTC).isoformat(timespec="seconds")
    filings = (pd.read_parquet(POSITIONS, columns=["ticker", "accession", "period", "instance"])
               .drop_duplicates("accession"))
    frames = []
    for n, f in enumerate(filings.itertuples(index=False), 1):
        cached = CACHE / f"{f.ticker}_{f.accession}.parquet"
        if cached.exists():
            frame = pd.read_parquet(cached)
        else:
            frame = axes(get(f.instance).decode("utf-8", "replace"), str(f.period)[:10])
            frame.to_parquet(cached, index=False)
        frames.append(frame.assign(ticker=f.ticker, accession=f.accession))
        tagged = int(frame["extra"].ne("").sum())
        print(f"{n}/{len(filings)} {f.ticker} {str(f.period)[:10]}: {len(frame)} contexts, "
              f"{tagged} with another axis", flush=True)
    result = pd.concat(frames, ignore_index=True)
    result.to_parquet(out, index=False)
    script = f"scripts/{Path(__file__).name}"
    manifest.append_row(SNAP / "_manifest.csv", manifest.build_row(
        out, repo_root=ANALYSIS, source="SEC EDGAR XBRL",
        endpoint="Archives *_htm.xml (instance URLs from the position snapshot)",
        query_id="context dimensions beside InvestmentIdentifierAxis",
        pull_timestamp_utc=started, parameters=json.dumps({"positions": POSITIONS.name}),
        date_coverage="the position snapshot's filings", aggregation_level="identifier-axis",
        reproduction=script, collection_script=script, provenance="full",
        notes=f"{len(filings)} filings; public data", key_columns=["accession", "identifier",
                                                                    "extra"]))
    print(f"wrote {out.name}: {len(result)} rows")


if __name__ == "__main__":
    main()
