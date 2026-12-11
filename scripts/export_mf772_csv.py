"""Export reproducible CSV copies of the MF772 parquet panels."""

from __future__ import annotations

import argparse
import gzip
import hashlib
import io
import json
import shutil
import sys
from collections.abc import Sequence
from pathlib import Path

import pandas as pd

ANALYSIS = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ANALYSIS))

from src.mf772db.io import OUTPUTS, PANELS  # noqa: E402

GROUPS: dict[str, tuple[str, ...]] = {
    "loans": ("loan_position", "loan_quarter"),
    "funds": ("fund_quarter", "fund_week", "fund_daily", "fund_note_week"),
    "bonds": ("bond_week", "issuer_month"),
    "banks": ("bank_week",),
    "market": ("market_daily",),
}
COMPRESSED = {"bond_week", "issuer_month"}
TIME_COLUMNS = ("period", "date", "week", "month_end")
INDEX_COLUMNS = ("panel", "file", "rows", "cols", "key", "start", "end", "sha256")
CSV_KWARGS = {"index": False, "float_format": "%.10g", "na_rep": "", "lineterminator": "\n"}


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    """Parse the command-line arguments."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tag", required=True, help="MF772 build tag")
    parser.add_argument(
        "--out",
        type=Path,
        default=ANALYSIS / "data" / "csv" / "mf772",
        help="directory for exported CSV files",
    )
    return parser.parse_args(argv)


def sha256(path: Path) -> str:
    """Return the SHA-256 digest of a file."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def datetime_strings(frame: pd.DataFrame) -> pd.DataFrame:
    """Render date-only datetime columns compactly and other datetimes as ISO strings."""
    frame = frame.copy()
    for column in frame.columns:
        values = frame[column]
        if not pd.api.types.is_datetime64_any_dtype(values):
            continue
        present = values.dropna()
        if present.eq(present.dt.normalize()).all():
            frame[column] = values.dt.strftime("%Y-%m-%d")
        else:
            frame[column] = values.map(lambda value: value.isoformat() if pd.notna(value) else None)
    return frame


def date_text(value: object) -> str:
    """Format a timestamp-like value as an ISO calendar date."""
    return "" if pd.isna(value) else pd.Timestamp(value).strftime("%Y-%m-%d")


def time_range(frame: pd.DataFrame) -> tuple[str, str]:
    """Return the first matching panel time column's inclusive calendar range."""
    column = next(name for name in TIME_COLUMNS if name in frame.columns)
    values = pd.to_datetime(frame[column])
    return date_text(values.min()), date_text(values.max())


def write_csv(frame: pd.DataFrame, path: Path) -> None:
    """Write a CSV, using deterministic gzip when requested by the filename."""
    if path.suffix != ".gz":
        frame.to_csv(path, **CSV_KWARGS)
        return
    with path.open("wb") as raw:
        with gzip.GzipFile(fileobj=raw, mode="wb", mtime=0, filename="") as compressed:
            with io.TextIOWrapper(compressed, newline="") as text:
                frame.to_csv(text, **CSV_KWARGS)


def export(tag: str, out: Path) -> None:
    """Export all MF772 panels and their reproducibility index."""
    metadata = json.loads((OUTPUTS / f"build_{tag}.json").read_text(encoding="utf-8"))
    records: list[dict[str, int | str]] = []
    out.mkdir(parents=True, exist_ok=True)

    for group, names in GROUPS.items():
        for name in names:
            keys = metadata["panels"][name]["keys"]
            source = pd.read_parquet(PANELS / f"{name}.parquet")
            rows, cols = source.shape
            order = (
                ["ticker", "period", "identifier", "accession"]
                if name == "loan_position"
                else keys
            )
            exported = source.sort_values(
                order, kind="mergesort", na_position="last"
            ).reset_index(drop=True)
            assert len(exported) == rows
            start, end = time_range(source)
            suffix = ".csv.gz" if name in COMPRESSED else ".csv"
            target = out / group / f"{name}{suffix}"
            target.parent.mkdir(parents=True, exist_ok=True)
            write_csv(datetime_strings(exported), target)
            relative = target.relative_to(out).as_posix()
            records.append(
                {
                    "panel": name,
                    "file": relative,
                    "rows": rows,
                    "cols": cols,
                    "key": "|".join(keys),
                    "start": start,
                    "end": end,
                    "sha256": sha256(target),
                }
            )
            print(f"{name}: {rows} rows -> {relative}")

    index = out / "index.csv"
    pd.DataFrame(records, columns=INDEX_COLUMNS).to_csv(index, **CSV_KWARGS)
    shutil.copyfile(index, OUTPUTS / f"csv_index_{tag}.csv")


def main(argv: Sequence[str] | None = None) -> int:
    """Run the CSV export CLI."""
    args = parse_args(argv)
    export(args.tag, args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
