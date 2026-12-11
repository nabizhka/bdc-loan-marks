"""Pinned inputs for the MF772 database, read with a hash check against their manifest rows.

Every panel reads its inputs through `Reader.load(name)`, where `name` is a key of SOURCES. The
exact file is pinned here, so a new pull changes the database only when this table changes.
Each load re-hashes the file and compares it with the manifest's sha256; a mismatch stops the
build. The reader records what it read, and the build writes that list next to the panels.
Bloomberg bond terms (bloomberg/results) predate the manifest; they are
hashed and recorded as unmanifested inputs.
"""
from __future__ import annotations

import glob
from pathlib import Path

import pandas as pd

from src import manifest

ANALYSIS = Path(__file__).resolve().parents[2]
SNAP = ANALYSIS / "data" / "snapshots" / "survival-corps"
PIVOT, PHASE1 = SNAP / "pivot", SNAP / "phase1"
TERMS = ANALYSIS / "bloomberg" / "results"
PANELS = ANALYSIS / "data" / "panels" / "mf772"
OUTPUTS = ANALYSIS / "outputs" / "survival-corps" / "db"

SOURCES: dict[str, str] = {
    # SEC
    "positions": "pivot/sec_bdc_positions_2026-11-19_v001.parquet",
    "schedule_text": "pivot/sec_bdc_schedule_text_2026-11-20_v002.parquet",
    "context_axes": "pivot/sec_bdc_context_axes_2026-11-20_v001.parquet",
    "nav": "pivot/sec_bdc_nav_2026-11-19_v002.parquet",
    "fundamentals": "pivot/sec_bdc_fundamentals_2026-11-20_v001.parquet",
    # CRSP and WRDS
    "crsp_bdc": "pivot/crsp_daily_bdc_2026-11-18_v002.parquet",
    "crsp_banks": "pivot/crsp_daily_banks_2026-11-18_v002.parquet",
    "crsp_loan_etf": "pivot/crsp_daily_loan_etf_2026-11-19_v001.parquet",
    "bank_ids": "pivot/bank_identifiers_2026-11-19_v001.parquet",
    "bank_link": "pivot/bank_crsp_link_2026-11-18_v002.parquet",
    "y9c": "pivot/bank_nbfi_exposure_2026-11-18_v002.parquet",
    "y9c_split": "pivot/bank_y9c_nbfi_split_2026-11-20_v001.parquet",
    "firm_month": "pivot/crsp_firm_month_2026-11-19_v001.parquet",
    "delists": "pivot/crsp_delists_2026-11-19_v001.parquet",
    "bond_link": "phase1/bond_link_2026-11-16_v001.parquet",
    # public rates and factors
    "fred": "pivot/fred_rates_2026-11-20_v001.parquet",
    "gsw": "pivot/gsw_zero_curve_2026-11-20_v001.parquet",
    "ff": "pivot/ff_factors_daily_2026-11-20_v001.parquet",
    # Bloomberg
    "bbg_prices": "pivot/bbg_v4_prices_2026_2026-11-19_v001.parquet",
    "bbg_market": "pivot/bbg_v4_market_2026-11-19_v001.parquet",
    "bbg_cds_v3": "pivot/bbg_v3_cds_daily_2026-11-19_v001.parquet",
    "bbg_cds_v4": "pivot/bbg_v4_cds_banks_2026-11-19_v001.parquet",
    "bbg_cds_funds": "pivot/bbg_v5_cds_funds_2026-11-20_v001.parquet",
    "bbg_iv": "pivot/bbg_v3_iv_weekly_2026-11-19_v001.parquet",
    "bbg_iv_deep": "pivot/bbg_v5_iv_deep_2026-11-20_v001.parquet",
    "bbg_fund_weekly": "pivot/bbg_v5_fund_weekly_2026-11-20_v001.parquet",
    "bbg_rates": "pivot/bbg_v5_rates_2026-11-20_v001.parquet",
    "bbg_banks_fix": "pivot/bbg_v5_banks_fix_2026-11-20_v001.parquet",
    "bbg_note_terms": "pivot/bbg_v5_note_terms_2026-11-20_v001.parquet",
    "bbg_notes_retry": "pivot/bbg_v6_notes_retry_2026-11-20_v001.parquet",
    "bbg_notes_weekly_v5": "pivot/bbg_v5_notes_weekly_2026-11-20_v001.parquet",
    "bbg_notes_weekly_v6": "pivot/bbg_v6_notes_weekly_2026-11-20_v001.parquet",
    "bbg_ratings_sp": "pivot/bbg_v6_ratings_sp_2026-11-20_v001.parquet",
}
TRACE_GLOB = "pivot/trace_weekly_20??_2026-11-19_v001.parquet"
# bonds of bankrupt listed issuers (scripts/pivot_trace_defaulters_pull.py), terms from TRACE
DEFAULTER_GLOB = "pivot/trace_weekly_defaulters_20??_2026-11-20_v001.parquet"
DEFAULTER_TERMS = "pivot/trace_master_defaulters_2026-11-20_v001.parquet"
# Pulls still to come. Panels pick them up when the file exists; until then they are skipped.
OPTIONAL = {"bbg_v7_bondlist": "pivot/bbg_v7_bondlist_*_v001.parquet",
            "bbg_v7_banks": "pivot/bbg_v7_banks_*_v001.parquet",
            "bbg_v7_fund_quarterly": "pivot/bbg_v7_fund_quarterly_*_v001.parquet",
            "bbg_v8_notes": "pivot/bbg_v8_notes_*_v001.parquet",
            "bbg_v8_terms": "pivot/bbg_v8_terms_*_v001.parquet",
            "bbg_v7_ratings_fix": "pivot/bbg_v7_ratings_fix_*_v001.parquet",
            "bbg_v7_bench_2026": "pivot/bbg_v7_bench_2026_*_v001.parquet",
            "bbg_v9_notes": "pivot/bbg_v9_notes_*_v001.parquet",
            "bbg_v9_terms": "pivot/bbg_v9_terms_*_v001.parquet",
            "bbg_v9_nt_weekly": "pivot/bbg_v9_nt_weekly_*_v001.parquet",
            "bbg_v9_nt_terms": "pivot/bbg_v9_nt_terms_*_v001.parquet",
            "bbg_v9_fund_ratings": "pivot/bbg_v9_fund_ratings_*_v001.parquet",
            "bbg_v9_dividends": "pivot/bbg_v9_dividends_*_v001.parquet",
            "bbg_v9_fund_quarterly2": "pivot/bbg_v9_fund_quarterly2_*_v001.parquet",
            "bbg_v9_fund_short": "pivot/bbg_v9_fund_short_*_v001.parquet",
            "bbg_v9_bank_cds": "pivot/bbg_v9_bank_cds_2*_v001.parquet",
            "bbg_v9_credit_market": "pivot/bbg_v9_credit_market_*_v001.parquet",
            "sec_extra": "pivot/sec_bdc_fundamentals_extra_*_v001.parquet",
            "bbg_v10_txcp": "pivot/bbg_v10_txcp_2*_v001.parquet",
            "bbg_v10_ocic_terms": "pivot/bbg_v10_ocic_terms_2*_v001.parquet",
            "bbg_v10_ocic_weekly": "pivot/bbg_v10_ocic_weekly_2*_v001.parquet",
            "bbg_v10_ratings_retry": "pivot/bbg_v10_ratings_retry_2*_v001.parquet",
            "bbg_v10_fund_cds": "pivot/bbg_v10_fund_cds_2*_v001.parquet",
            "bbg_v10_fund_income": "pivot/bbg_v10_fund_income_2*_v001.parquet",
            "bbg_v10_index": "pivot/bbg_v10_index_2*_v001.parquet"}


def _manifest_hashes() -> dict[str, str]:
    out = {}
    for folder in (PIVOT, PHASE1):
        frame = pd.read_csv(folder / "_manifest.csv", dtype=str)
        for path, digest in zip(frame["file_path"], frame["sha256"], strict=True):
            out[str((ANALYSIS / path).resolve())] = digest
    return out


class Reader:
    """Loads pinned snapshots, verifying each against its manifest hash, and logs the reads."""

    def __init__(self) -> None:
        self.hashes = _manifest_hashes()
        self.read: dict[str, dict[str, str]] = {}

    def _check(self, name: str, path: Path, manifested: bool = True) -> None:
        digest = manifest.sha256_of(path)
        want = self.hashes.get(str(path.resolve()))
        if manifested and want is None:
            raise RuntimeError(f"{path.name} has no manifest row")
        if manifested and digest != want:
            raise RuntimeError(f"{path.name}: sha256 differs from its manifest row")
        self.read[name] = {"file": str(path.relative_to(ANALYSIS)), "sha256": digest,
                           "manifested": str(manifested)}

    def load(self, name: str, columns: list[str] | None = None) -> pd.DataFrame:
        path = SNAP / SOURCES[name]
        self._check(name, path)
        return pd.read_parquet(path, columns=columns)

    def optional(self, name: str) -> pd.DataFrame | None:
        hits = sorted(glob.glob(str(SNAP / OPTIONAL[name])))
        if not hits:
            return None
        path = Path(hits[-1])
        self._check(name, path)
        return pd.read_parquet(path)

    def trace(self) -> pd.DataFrame:
        parts = []
        for hit in sorted(glob.glob(str(SNAP / TRACE_GLOB))):
            path = Path(hit)
            self._check(f"trace_{path.name[13:17]}", path)
            parts.append(pd.read_parquet(path))
        return pd.concat(parts, ignore_index=True)

    def defaulters(self) -> tuple[pd.DataFrame | None, pd.DataFrame | None]:
        hits = sorted(glob.glob(str(SNAP / DEFAULTER_GLOB)))
        terms = SNAP / DEFAULTER_TERMS
        if not hits or not terms.exists():
            return None, None
        parts = []
        for hit in hits:
            path = Path(hit)
            self._check(f"trace_defaulters_{path.name[24:28]}", path)
            parts.append(pd.read_parquet(path))
        self._check("trace_master_defaulters", terms)
        return pd.concat(parts, ignore_index=True), pd.read_parquet(terms)

    def bond_terms(self) -> pd.DataFrame:
        parts = []
        for hit in sorted(glob.glob(str(TERMS / "bbg_terms_*.xlsx"))):
            path = Path(hit)
            self._check(f"bbg_terms_{path.stem[10]}", path, manifested=False)
            parts.append(pd.read_excel(path, dtype=str))
        return pd.concat(parts, ignore_index=True)
