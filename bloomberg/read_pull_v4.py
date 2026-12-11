"""Read a filled bloomberg_pull_v4 workbook back into long CSVs (one row per security, date, field).

    python bloomberg/read_pull_v4.py results/bloomberg_pull_v4_filled.xlsx

Writes out/bbg_v4_<sheet group>.csv (gitignored, licensed) and prints a count per sheet, plus any
block that came back empty or as an error. Uses the values Excel saved, so the file must have been
saved after the Bloomberg refresh finished.
"""
from __future__ import annotations

import argparse
import datetime as dt
from pathlib import Path

import pandas as pd
from openpyxl import load_workbook

HERE = Path(__file__).resolve().parent
OUT = HERE / "out"
GROUPS = {"Prices_BDC": "prices", "Prices_Banks_1": "prices", "Prices_Banks_2": "prices",
          "Market": "market"}


def blocks(sheet) -> list[dict]:
    """Every BDH block: security in row 1, label in row 2, 'date' then fields in row 3."""
    rows = list(sheet.iter_rows(values_only=True))
    if len(rows) < 4:
        return []
    found = []
    header = rows[2]
    for left, value in enumerate(header):
        if value != "date":
            continue
        fields = []
        for name in header[left + 1:]:
            if not name or name == "date":
                break
            fields.append(name)
        records = []
        for row in rows[3:]:
            day = row[left]
            if not isinstance(day, (dt.date, dt.datetime)):
                continue
            for j, field in enumerate(fields, start=1):
                cell = row[left + j]
                if isinstance(cell, (int, float)):
                    records.append((day.date() if isinstance(day, dt.datetime) else day, field, cell))
        found.append({"security": rows[0][left], "label": rows[1][left], "records": records,
                      "first": rows[3][left]})
    return found


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("workbook", type=Path)
    args = parser.parse_args()
    book = load_workbook(args.workbook, data_only=True, read_only=True)
    OUT.mkdir(exist_ok=True)
    frames: dict[str, list[pd.DataFrame]] = {}
    for name, group in GROUPS.items():
        if name not in book.sheetnames:
            print(f"{name}: missing sheet")
            continue
        found = blocks(book[name])
        empty = [b for b in found if not b["records"]]
        for b in found:
            if b["records"]:
                frame = pd.DataFrame(b["records"], columns=["date", "field", "value"])
                frame.insert(0, "label", b["label"])
                frame.insert(0, "security", b["security"])
                frame.insert(0, "sheet", name)
                frames.setdefault(group, []).append(frame)
        print(f"{name}: {len(found) - len(empty)} of {len(found)} blocks filled")
        for b in empty:
            print(f"   empty: {b['security']} ({b['label']}): first cell {b['first']!r}")
    for group, parts in frames.items():
        path = OUT / f"bbg_v4_{group}.csv"
        pd.concat(parts, ignore_index=True).to_csv(path, index=False)
        print(f"wrote {path.relative_to(HERE)}")


if __name__ == "__main__":
    main()
