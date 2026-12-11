"""Load the filled Bloomberg workbooks (v3 access test, v4 revised list) into snapshots.

    python scripts/pivot_bloomberg_ingest.py [--tag 2026-11-19]

Reads the values Excel saved in bloomberg/out/bloomberg_pull_v{3,4}.xlsx.
Every BDH block is a column whose cells below the data row hold dates; its fields are the header
cells to its right. Each sheet group becomes one long parquet (security, label, date, field,
value) in the gitignored snapshot folder with a manifest row. Bloomberg data is licensed.

Then the splice gate: December 2025 is in both CRSP and Bloomberg. For each BDC and bank it
compares daily total returns (Bloomberg's are in percent) and closing prices, and writes the
per-security result to outputs/survival-corps/pivot/bbg_crsp_splice_check_<tag>.csv.
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from openpyxl import load_workbook

ANALYSIS = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ANALYSIS))
from src import manifest  # noqa: E402

BBG = ANALYSIS / "bloomberg" / "out"
SNAP = ANALYSIS / "data" / "snapshots" / "survival-corps" / "pivot"
OUTPUTS = ANALYSIS / "outputs" / "survival-corps" / "pivot"
VERSION = "v001"
# (workbook, sheets, security row, label row or None, field row, first data row), rows 1-based
LAYOUT = {
    "v4_prices_2026": ("bloomberg_pull_v4.xlsx", ["Prices_BDC", "Prices_Banks_1", "Prices_Banks_2"],
                       1, 2, 3, 4),
    "v4_market": ("bloomberg_pull_v4.xlsx", ["Market"], 1, 2, 3, 4),
    "v4_cds_banks": ("bloomberg_pull_v4.xlsx", ["CDS_Optional"], 2, 3, 3, 4),
    "v3_iv_weekly": ("bloomberg_pull_v3.xlsx", ["IV_Weekly"], 1, None, 2, 3),
    "v3_cds_daily": ("bloomberg_pull_v3.xlsx", ["CDS_Daily"], 1, 2, 2, 3),
    "v3_prices_2026": ("bloomberg_pull_v3.xlsx", ["Prices_2026"], 1, None, 2, 3),
    "v3_market": ("bloomberg_pull_v3.xlsx", ["Market"], 1, None, 2, 3),
}


def is_date(value: object) -> bool:
    return isinstance(value, (dt.date, dt.datetime))


def as_date(value: dt.date | dt.datetime) -> dt.date:
    return value.date() if isinstance(value, dt.datetime) else value


def read_blocks(rows: list[tuple], sec_row: int, label_row: int | None, field_row: int,
                data_row: int) -> pd.DataFrame:
    data = rows[data_row - 1:]
    width = max(len(r) for r in rows)
    lefts = [c for c in range(width)
             if any(c < len(r) and is_date(r[c]) for r in data[:60])]
    records = []
    for left in lefts:
        header = rows[field_row - 1]
        fields = []
        for name in header[left + 1:]:
            if not isinstance(name, str) or not name or name == "date":
                break
            fields.append(name)
        security = rows[sec_row - 1][left] if left < len(rows[sec_row - 1]) else None
        label = rows[label_row - 1][left] if label_row and left < len(rows[label_row - 1]) else None
        for r in data:
            if left >= len(r) or not is_date(r[left]):
                continue
            for j, field in enumerate(fields, start=1):
                value = r[left + j] if left + j < len(r) else None
                if isinstance(value, (int, float)) and not isinstance(value, bool):
                    records.append((security, label, as_date(r[left]), field, float(value)))
    return pd.DataFrame(records, columns=["security", "label", "date", "field", "value"])


def option_chain(book) -> pd.DataFrame:
    rows = list(book["OptionChain"].iter_rows(values_only=True))
    out = []
    for left, value in enumerate(rows[0]):
        if not value:
            continue
        fields = [f for f in rows[1][left + 1:left + 10] if f]
        for r in rows[2:]:
            contract = r[left]
            if not contract or str(contract).startswith("#"):
                continue
            rec = {"underlying": value, "contract": contract}
            for j, f in enumerate(fields, start=1):
                cell = r[left + j]
                rec[f] = None if isinstance(cell, str) and cell.startswith("#") else cell
            out.append(rec)
    frame = pd.DataFrame(out)
    for column in frame.columns:
        if column not in ("underlying", "contract", "OPT_PUT_CALL", "OPT_EXPIRE_DT"):
            frame[column] = pd.to_numeric(frame[column], errors="coerce")
    return frame


def save(name: str, frame: pd.DataFrame, source_file: str, sheets: list[str], tag: str,
         started: str, keys: list[str] | None = None) -> None:
    path = SNAP / f"bbg_{name}_{tag}_{VERSION}.parquet"
    if path.exists():
        raise FileExistsError(f"{path.name} exists; snapshots are immutable, pass a new --tag")
    frame.to_parquet(path, index=False)
    dates = frame["date"] if "date" in frame else pd.Series(dtype=object)
    coverage = f"{dates.min()} to {dates.max()}" if len(dates) else "snapshot 2026-11-19"
    script = f"scripts/{Path(__file__).name}"
    manifest.append_row(SNAP / "_manifest.csv", manifest.build_row(
        path, repo_root=ANALYSIS, source="Bloomberg Terminal (Questrom lab, Excel add-in)",
        endpoint=f"bloomberg/out/{source_file}", query_id=",".join(sheets),
        pull_timestamp_utc=started, parameters=json.dumps({"sheets": sheets}),
        date_coverage=coverage, aggregation_level="security-level (licensed, gitignored)",
        reproduction=script, collection_script=script, provenance="full",
        notes="values as saved by Excel after the Bloomberg refresh",
        key_columns=keys or (["security", "date", "field"] if "date" in frame else ["contract"])))
    print(f"  wrote {path.name}: {len(frame)} rows, {frame.iloc[:, 0].nunique()} securities")


def splice_check(prices: pd.DataFrame, tag: str) -> pd.DataFrame:
    """Compare Bloomberg and CRSP on their common December 2025 days."""
    bdc = pd.read_parquet(SNAP / "crsp_daily_bdc_2026-11-18_v002.parquet")
    banks = pd.read_parquet(SNAP / "crsp_daily_banks_2026-11-18_v002.parquet")
    p = prices[prices["date"] <= dt.date(2025, 12, 31)].copy()
    wide = p.pivot_table(index=["label", "date"], columns="field", values="value").reset_index()
    wide["permno"] = wide["label"].str.extract(r"permno (\d+)")[0].astype(float)
    wide["ticker"] = wide["label"].str.extract(r"^BDC (\w+)")[0]
    crsp = pd.concat([bdc[["permno", "ticker", "date", "price", "ret"]],
                      banks[["permno", "date", "price", "ret"]]], ignore_index=True)
    crsp["date"] = pd.to_datetime(crsp["date"]).dt.date
    by_ticker = wide[wide["ticker"].notna()].merge(
        crsp.dropna(subset=["ticker"]).drop(columns="permno"), on=["ticker", "date"])
    by_permno = wide[wide["permno"].notna()].merge(
        crsp.drop(columns="ticker"), on=["permno", "date"])
    both = pd.concat([by_ticker, by_permno], ignore_index=True)
    both["bbg_ret"] = both["DAY_TO_DAY_TOT_RETURN_GROSS_DVDS"] / 100
    both["ret_gap_bp"] = (both["bbg_ret"] - both["ret"]).abs() * 1e4
    both["px_gap"] = (both["PX_LAST"] - both["price"].abs()).abs() / both["price"].abs()
    rows = []
    for label, g in both.groupby("label"):
        g = g.dropna(subset=["bbg_ret", "ret"])
        rows.append({"security": label, "days": len(g),
                     "share_within_1bp": float((g["ret_gap_bp"] <= 1).mean()) if len(g) else np.nan,
                     "median_gap_bp": float(g["ret_gap_bp"].median()) if len(g) else np.nan,
                     "ret_corr": float(g["bbg_ret"].corr(g["ret"])) if len(g) > 2 else np.nan,
                     "max_px_gap_pct": float(g["px_gap"].max() * 100) if len(g) else np.nan})
    out = pd.DataFrame(rows)
    out.to_csv(OUTPUTS / f"bbg_crsp_splice_check_{tag}.csv", index=False)
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tag", default=dt.date.today().isoformat())
    parser.add_argument("--splice-only", action="store_true",
                        help="rerun the splice gate on the saved v4 price snapshot")
    args = parser.parse_args()
    if args.splice_only:
        report(splice_check(pd.read_parquet(
            SNAP / f"bbg_v4_prices_2026_{args.tag}_{VERSION}.parquet"), args.tag))
        return
    started = dt.datetime.now(dt.UTC).isoformat(timespec="seconds")
    books = {name: load_workbook(BBG / name, data_only=True, read_only=True)
             for name in ("bloomberg_pull_v3.xlsx", "bloomberg_pull_v4.xlsx")}
    frames = {}
    for name, (file, sheets, sec, label, field, data) in LAYOUT.items():
        parts = []
        for sheet in sheets:
            rows = list(books[file][sheet].iter_rows(values_only=True))
            parts.append(read_blocks(rows, sec, label, field, data).assign(sheet=sheet))
        frames[name] = pd.concat(parts, ignore_index=True)
        save(name, frames[name], file, sheets, args.tag, started)
    save("v3_option_chain", option_chain(books["bloomberg_pull_v3.xlsx"]),
         "bloomberg_pull_v3.xlsx", ["OptionChain"], args.tag, started)

    report(splice_check(frames["v4_prices_2026"], args.tag))


def report(check: pd.DataFrame) -> None:
    ok = check["share_within_1bp"] >= 0.95
    print(f"splice gate: {int(ok.sum())} of {len(check)} securities have >= 95% of December "
          f"days within 1bp; median return corr {check['ret_corr'].median():.4f}; "
          f"median max price gap {check['max_px_gap_pct'].median():.3f}%")


if __name__ == "__main__":
    main()
