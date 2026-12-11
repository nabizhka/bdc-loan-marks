"""Write the MF772 data dictionary from the built panels and their coverage file.

    python scripts/write_mf772_dictionary.py --tag 2026-11-20

Output: outputs/survival-corps/db/data_dictionary.md (committed; no licensed values, only names,
types, fill rates and descriptions). Fails if a panel column has no description in
src/mf772db/docs.py, so the dictionary cannot fall behind the panels.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

ANALYSIS = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ANALYSIS))
from src.mf772db.docs import describe  # noqa: E402
from src.mf772db.io import OUTPUTS  # noqa: E402

UNIT = {"loan_position": "one row per position per filing (SEC schedule of investments)",
        "loan_quarter": "fund x borrower x quarter, funded tranches summed",
        "fund_quarter": "fund x quarter-end, 35 funds (24 listed, 11 non-traded)",
        "fund_week": "listed fund x week", "fund_daily": "listed fund x trading day",
        "fund_note_week": "BDC note x week x source (TRACE to 2025, Bloomberg to Nov 2026)",
        "bond_week": "benchmark corporate bond x week, 2014-2025",
        "issuer_month": "CRSP common share x month, 2012-2025",
        "bank_week": "listed bank x week, 2022 to Nov 2026", "market_daily": "trading day"}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tag", required=True)
    args = parser.parse_args()
    cov = pd.read_csv(OUTPUTS / f"coverage_{args.tag}.csv")
    build = json.loads((OUTPUTS / f"build_{args.tag}.json").read_text())
    missing, lines = [], [
        f"# MF772 project database: data dictionary (build {args.tag})", "",
        "Panels live in `data/panels/mf772/` (built from licensed data).",
        "Rebuild with `scripts/build_mf772_db.py`, check with `scripts/validate_mf772_db.py`.",
        "Inputs and their hashes are in `build_<tag>.json` next to this file.", ""]
    for panel, info in build["panels"].items():
        part = cov[cov["panel"] == panel]
        first = part.iloc[0]
        lines += [f"## {panel}", "", f"{UNIT[panel]}. {info['rows']:,} rows, "
                  f"{first['entities']:,} entities, {first['start']} to {first['end']}. "
                  f"Key: {', '.join(info['keys'])}.", "",
                  "| column | type | filled | description |", "|---|---|---|---|"]
        for row in part.itertuples():
            text = describe(panel, row.column)
            if text is None:
                missing.append(f"{panel}.{row.column}")
            lines.append(f"| `{row.column}` | {row.dtype} | {row.fill_rate:.0%} | {text} |")
        lines.append("")
    if missing:
        raise SystemExit(f"undocumented columns: {missing}")
    path = OUTPUTS / "data_dictionary.md"
    path.write_text("\n".join(lines))
    print(f"wrote {path.relative_to(ANALYSIS)}")


if __name__ == "__main__":
    main()
