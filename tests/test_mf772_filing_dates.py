"""Filing dates for fund-quarters: schedule first, else the snapshot date capped at the deadline."""
from __future__ import annotations

import pandas as pd

from src.mf772db.funds import filing_dates


def _q() -> pd.DataFrame:
    return pd.DataFrame({
        "ticker": ["A", "A", "A", "B", "C"],
        "date": pd.to_datetime(["2022-03-31", "2022-12-31", "2023-03-31", "2022-06-30",
                                "2022-06-30"]),
        "filed": ["2023-05-01", "2023-11-01", "2023-05-02", "2022-08-01", None]})


def _filings() -> pd.DataFrame:
    return pd.DataFrame({"ticker": ["A", "A", "A", "B"],
                         "period": ["2023-03-31", "2023-03-31", "2023-12-31", "2023-06-30"],
                         "form": ["10-Q", "10-Q/A", "10-K", "10-K"],
                         "filed": ["2023-05-04", "2023-05-20", "2024-02-20", "2023-08-25"]})


def test_schedule_wins_and_deadline_caps() -> None:
    out = filing_dates(_q(), _filings()).set_index(["ticker", "date"])
    a = out.loc["A"]
    assert a.loc["2023-03-31", "filed"] == "2023-05-04"          # earliest schedule filing
    assert a.loc["2023-03-31", "filed_source"] == "schedule"
    assert a.loc["2022-03-31", "filed"] == "2022-05-15"          # quarter: +45 days
    assert a.loc["2022-03-31", "filed_source"] == "deadline"
    assert a.loc["2022-12-31", "filed"] == "2023-03-31"          # fiscal year end: +90 days
    b = out.loc["B"]                                             # June fiscal year end
    assert b.loc["2022-06-30", "filed"] == "2022-08-01"          # within 90 days: kept
    assert b.loc["2022-06-30", "filed_source"] == "xbrl"


def test_missing_stays_missing() -> None:
    out = filing_dates(_q(), _filings())
    c = out[out["ticker"] == "C"].iloc[0]
    assert pd.isna(c["filed"]) and pd.isna(c["filed_source"])
