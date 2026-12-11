"""Note prices dated at the filing: the window is the 4 weeks strictly before the filing."""
from __future__ import annotations

import pandas as pd

from src.mf772 import fundnotes as fn


def _weeks() -> pd.DataFrame:
    weeks = pd.date_range("2025-01-03", "2025-03-28", freq="W-FRI")
    return pd.DataFrame({"ticker": "A", "cusip": "X1", "week": weeks, "price": 99.0,
                         "ytm": 5.0, "cpn": 5.0, "ttm_years": 3.0, "spread_gsw_bp": 150.0,
                         "source": "bloomberg"})


def test_window_ends_before_the_filing() -> None:
    qe = pd.DataFrame({"ticker": ["A"], "period": ["2024-12-31"], "asof": ["2025-02-14"]})
    d, funnel = fn.select_notes(_weeks(), qe)
    assert d["week"].max() == pd.Timestamp("2025-02-07")    # filing-day week excluded
    assert "before the filing" in funnel[-2][0]


def test_quarter_end_rule_unchanged_without_asof() -> None:
    w = _weeks()
    w = pd.concat([w.assign(week=w["week"] - pd.Timedelta(weeks=8))], ignore_index=True)
    qe = pd.DataFrame({"ticker": ["A"], "period": ["2024-12-31"]})
    d, funnel = fn.select_notes(w, qe)
    assert d["week"].max() <= pd.Timestamp("2024-12-31")
    assert "to quarter end" in funnel[-2][0]


def test_missing_filing_date_drops_the_quarter() -> None:
    qe = pd.DataFrame({"ticker": ["A"], "period": ["2024-12-31"], "asof": [None]})
    d, _ = fn.select_notes(_weeks(), qe)
    assert d.empty
