"""Phase 5 outcome builder on a hand-made loan schedule."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.mf772 import fundoutcomes as fo  # noqa: E402

P = ["2024-03-31", "2024-06-30", "2024-09-30"]


def schedule() -> tuple[pd.DataFrame, pd.DataFrame]:
    rows = []
    # A: on the book all three filings, marked 1.00 -> 0.90 -> 0.90, principal 100.
    for p, mk in zip(P, (1.00, 0.90, 0.90), strict=True):
        rows.append(("A", p, 100.0, mk, False))
    # B: 1.00 then non-accrual at filing 2 (first_na), principal 300.
    rows += [("B", P[0], 300.0, 1.00, False), ("B", P[1], 300.0, 0.50, True)]
    # C: new at filing 2 at par, must not enter filing 1's outcomes.
    rows += [("C", P[1], 1000.0, 1.00, False), ("C", P[2], 1000.0, 1.00, False)]
    # D: repaid after filing 1 (off the schedule), must not enter either outcome.
    rows += [("D", P[0], 500.0, 0.80, False)]
    q = pd.DataFrame(rows, columns=["borrower_key", "period", "principal", "mark", "non_accrual"])
    q["ticker"] = "FUND"
    q["lien_main"] = "first lien"
    q = q.sort_values(["borrower_key", "period"])
    q["first_na"] = q["non_accrual"] & ~q.groupby("borrower_key")["non_accrual"].shift(
        fill_value=False)
    pos = pd.DataFrame({"ticker": "FUND", "period": P})
    return q.reset_index(drop=True), pos


def test_outcomes_compare_the_same_loans() -> None:
    q, pos = schedule()
    m = fo.matched_loans(q, pos)
    o = fo.outcomes_by_filing(m).set_index("period")
    # Filing 1: A (100, -0.10) and B (300, -0.50) matched; C is new, D left.
    assert set(m.loc[m["period"] == P[0], "borrower_key"]) == {"A", "B"}
    assert np.isclose(o.loc[P[0], "writedown_pts"], 100 * (100 * 0.10 + 300 * 0.50) / 400)
    assert np.isclose(o.loc[P[0], "new_na_rate"], 300 / 400)
    # Filing 2: A (unchanged) and C (unchanged); B is on non-accrual, not at risk.
    assert set(m.loc[m["period"] == P[1], "borrower_key"]) == {"A", "C"}
    assert np.isclose(o.loc[P[1], "writedown_pts"], 0.0)
    assert np.isclose(o.loc[P[1], "new_na_rate"], 0.0)


def test_last_filing_has_no_outcome() -> None:
    q, pos = schedule()
    assert P[2] not in set(fo.matched_loans(q, pos)["period"])


def test_matrix_puts_regressor_first() -> None:
    d = pd.DataFrame({"breach_1y": [0.1, 0.2, 0.3, 0.4], "p_nav": [1.0, 0.9, 1.1, 0.8],
                      "leverage": [0.5, 0.5, 0.6, 0.4], "div_coverage": [1.0, 1.1, 0.9, 1.2],
                      "at_barrier": [0.0, 0.0, 0.0, 0.0], "quarter": ["a", "a", "b", "b"],
                      "ticker": ["X", "Y", "X", "Y"]})
    x, names = fo.matrix(d, "breach_1y")
    assert names[0] == "breach_1y" and names[-1] == "const"
    assert "at_barrier" not in names and x.shape == (4, 6)
