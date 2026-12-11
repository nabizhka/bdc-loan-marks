"""Snapshot manifest: provenance records for every saved data pull.

One manifest row per snapshot file. File-derived fields (row count, hash, null counts, duplicate
keys) are computed from the file itself, never supplied by hand. Collection metadata (source,
query id, parameters) is supplied by the caller and must trace to a committed .sql file.

Rules: raw snapshots are immutable, so a manifest row is written once per file and never edited
in place. Re-pulling a dataset produces a new versioned file and a new row.
"""
from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any

import pandas as pd

FIELDS: list[str] = [
    "file_path",
    "source",
    "endpoint",
    "query_id",
    "pull_timestamp_utc",
    "parameters",
    "date_coverage",
    "aggregation_level",
    "row_count",
    "column_count",
    "column_names",
    "file_size_bytes",
    "sha256",
    "missing_value_summary",
    "duplicate_key_count",
    "reproduction",
    "collection_script",
    "provenance",
    "notes",
]

PROVENANCE_LEVELS = {"full", "provenance-partial", "legacy-unversioned", "unverified"}


def sha256_of(path: Path) -> str:
    """SHA-256 of the file's bytes, streamed so large snapshots stay cheap."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


def file_facts(path: Path, key_columns: list[str] | None = None) -> dict[str, Any]:
    """Everything about a snapshot that can be derived from the file, not asserted about it."""
    frame = pd.read_parquet(path) if path.suffix == ".parquet" else pd.read_csv(path)
    nulls = {col: int(n) for col, n in frame.isna().sum().items() if n > 0}
    if key_columns:
        missing_keys = [c for c in key_columns if c not in frame.columns]
        if missing_keys:
            raise KeyError(f"{path.name}: declared key columns absent: {missing_keys}")
        duplicate_keys = int(frame.duplicated(subset=key_columns).sum())
    else:
        duplicate_keys = -1  # -1 means "no key declared", distinct from 0 duplicates found
    return {
        "row_count": len(frame),
        "column_count": len(frame.columns),
        "column_names": "|".join(frame.columns),
        "file_size_bytes": path.stat().st_size,
        "sha256": sha256_of(path),
        "missing_value_summary": "none" if not nulls else str(nulls),
        "duplicate_key_count": duplicate_keys,
    }


def build_row(
    path: Path,
    *,
    repo_root: Path,
    source: str,
    endpoint: str,
    query_id: str,
    pull_timestamp_utc: str,
    parameters: str,
    date_coverage: str,
    aggregation_level: str,
    reproduction: str,
    collection_script: str,
    provenance: str,
    notes: str,
    key_columns: list[str] | None = None,
) -> dict[str, Any]:
    """Assemble one manifest row.

    Raises if the file is missing or the provenance level is not recognised.
    """
    if provenance not in PROVENANCE_LEVELS:
        raise ValueError(
            f"provenance must be one of {sorted(PROVENANCE_LEVELS)}, got {provenance!r}"
        )
    if not path.exists():
        raise FileNotFoundError(path)
    row: dict[str, Any] = {
        "file_path": str(path.relative_to(repo_root)),
        "source": source,
        "endpoint": endpoint,
        "query_id": query_id,
        "pull_timestamp_utc": pull_timestamp_utc,
        "parameters": parameters,
        "date_coverage": date_coverage,
        "aggregation_level": aggregation_level,
        "reproduction": reproduction,
        "collection_script": collection_script,
        "provenance": provenance,
        "notes": notes,
    }
    row.update(file_facts(path, key_columns))
    return {field: row[field] for field in FIELDS}


def write_manifest(manifest_path: Path, rows: list[dict[str, Any]]) -> None:
    """Write a manifest from scratch. Use when backfilling; append_row for incremental pulls."""
    pd.DataFrame(rows, columns=FIELDS).to_csv(manifest_path, index=False)


def append_row(manifest_path: Path, row: dict[str, Any]) -> None:
    """Append one row, refusing to re-register a file path already present."""
    if manifest_path.exists():
        existing = pd.read_csv(manifest_path)
        if row["file_path"] in set(existing["file_path"]):
            raise ValueError(f"{row['file_path']} is already manifested; snapshots are immutable")
        combined = pd.concat([existing, pd.DataFrame([row], columns=FIELDS)], ignore_index=True)
    else:
        combined = pd.DataFrame([row], columns=FIELDS)
    combined.to_csv(manifest_path, index=False)


def verify(manifest_path: Path, repo_root: Path) -> list[str]:
    """Check every manifested file still exists and still hashes to its recorded digest."""
    problems: list[str] = []
    manifest = pd.read_csv(manifest_path)
    missing_fields = [f for f in FIELDS if f not in manifest.columns]
    if missing_fields:
        problems.append(f"{manifest_path.name}: manifest missing fields {missing_fields}")
        return problems
    for _, row in manifest.iterrows():
        target = repo_root / str(row["file_path"])
        if not target.exists():
            problems.append(f"{row['file_path']}: manifested but not on disk")
            continue
        actual = sha256_of(target)
        if actual != row["sha256"]:
            problems.append(
                f"{row['file_path']}: sha256 mismatch: manifest {row['sha256'][:12]}…, "
                f"file {actual[:12]}… (snapshot was modified after registration)"
            )
    return problems
