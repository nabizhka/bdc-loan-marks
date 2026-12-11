"""Phase 6 panel builders on hand-made inputs."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.mf772 import fundnotes as fn  # noqa: E402


def notes() -> pd.DataFrame:
    w = pd.to_datetime(["2024-06-14", "2024-06-21", "2024-06-28", "2024-07-05", "2024-05-17"])
    rows = [
        # N1 priced by both sources on 06-28: TRACE must win. N2 last priced 06-21.
        ("F", "N1", w[2], 99.0, "trace"), ("F", "N1", w[2], 98.0, "bloomberg"),
        ("F", "N1", w[1], 97.0, "bloomberg"), ("F", "N2", w[1], 95.0, "bloomberg"),
        # After the quarter end, and more than 4 weeks before it: both out.
        ("F", "N1", w[3], 90.0, "trace"), ("F", "N3", w[4], 90.0, "trace"),
        # G's only note is quoted per $25 of face: out on the units screen.
        ("G", "N4", w[2], 25.0, "trace"),
    ]
    d = pd.DataFrame(rows, columns=["ticker", "cusip", "week", "price", "source"])
    d["cpn"], d["ttm_years"], d["spread_gsw_bp"], d["ytm"] = 5.0, 4.0, 200.0, np.nan
    return d


def test_last_priced_week_in_window() -> None:
    qe = pd.DataFrame({"ticker": ["F", "G"], "period": ["2024-06-30", "2024-06-30"]})
    d, funnel = fn.select_notes(notes(), qe)
    assert list(d["cusip"]) == ["N1"]                     # only the fund's last week, 06-28
    assert d["price"].iloc[0] == 99.0                     # TRACE over Bloomberg
    assert funnel[-1] == ("fund-quarters with notes", 1)  # G drops out on units


def test_mark_intensity_is_principal_weighted() -> None:
    n = 25
    lq = pd.DataFrame({"ticker": "F", "borrower_key": [f"b{i}" for i in range(n + 1)],
                       "period": "2024-06-30", "lien_main": "first lien",
                       "lq_base": [0.1] * n + [5.0]})
    q = lq[["ticker", "borrower_key", "period"]].copy()
    q["principal"] = [1.0] * (n - 1) + [3.0, 100.0]
    q["non_accrual"] = [False] * n + [True]               # the 5.0 loan is on non-accrual
    m = fn.mark_intensity(lq, q)
    assert m["mark_loans"].iloc[0] == n
    assert np.isclose(m["mark_lq"].iloc[0], 0.1)
    lq.loc[0, "lq_base"] = 1.0
    m = fn.mark_intensity(lq, q)
    assert np.isclose(m["mark_lq"].iloc[0], (1.0 + 0.1 * (n - 2) + 0.1 * 3) / (n - 1 + 3))


def test_lead_frame_lines_up_t_and_t_plus_h() -> None:
    g = pd.DataFrame({"ticker": ["F"] * 4 + ["G"] * 2, "qi": [1, 2, 3, 5, 1, 2],
                      "q": ["a", "b", "c", "e", "a", "b"],
                      "dx": [1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
                      "dm": [10.0, 20.0, 30.0, 40.0, 50.0, 60.0]})
    d = fn.lead_frame(g, "dx", "dm", 1)
    # F: t=1 -> y=20, t=2 -> y=30; t=3 has no quarter 4; G: t=1 -> y=60.
    assert list(zip(d["ticker"], d["x"], d["y"], strict=True)) == [
        ("F", 1.0, 20.0), ("F", 2.0, 30.0), ("G", 5.0, 60.0)]
    d2 = fn.lead_frame(g, "dx", "dm", 2)
    assert list(d2["y"]) == [30.0, 40.0] and list(d2["x"]) == [1.0, 3.0]
    m = fn.lead_matrix(d)
    assert m.shape == (3, 4) and np.all(m[:, -1] == 1.0)


def test_trace_print_inconsistent_with_its_yield_is_out() -> None:
    qe = pd.DataFrame({"ticker": ["F"], "period": ["2024-06-30"]})
    n = notes()
    par = fn.yield_price(np.array([5.0]), np.array([5.0]), np.array([4.0]))[0]
    assert abs(par - 100.0) < 1e-6                        # a 5% coupon at a 5% yield is par
    n.loc[n["cusip"] == "N1", "ytm"] = 5.0                # N1 at 99: within 5 points, kept
    assert "N1" in set(fn.select_notes(n, qe)[0]["cusip"])
    n.loc[(n["cusip"] == "N1") & (n["source"] == "trace"), "price"] = 130.0
    d, _ = fn.select_notes(n, qe)                         # TRACE print out, Bloomberg kept
    assert list(d["source"]) == ["bloomberg"] and d["price"].iloc[0] == 98.0
