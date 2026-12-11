"""Known-answer tests for the fallen-angel issuer rule (src/survival/fallen_angels.py)."""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.survival import fallen_angels as fa  # noqa: E402


def _row(cusip: str, grade: str, stdt: str, enddt: str) -> dict:
    return {"cusip_id": cusip, "grade": grade, "stdt": stdt, "enddt": enddt}


def _link(cusips: list[str], permco: int) -> list[dict]:
    return [{"cusip": c, "permco": permco, "link_startdt": "2010-01-01",
             "link_enddt": "2030-12-31"} for c in cusips]


def _world() -> tuple[pd.DataFrame, pd.DataFrame]:
    rows = [
        # Issuer 1: three bonds, two switch in March 2018 -> share 2/3, a real event.
        _row("A1", "I", "2015-01-01", "2018-03-14"), _row("A1", "H", "2018-03-15", "2030-01-01"),
        _row("A2", "I", "2015-01-01", "2018-03-19"), _row("A2", "H", "2018-03-20", "2030-01-01"),
        _row("A3", "I", "2015-01-01", "2030-01-01"),
        # Issuer 1 again in Oct 2018: inside the 365-day gap, so not a new event.
        _row("A3", "H", "2018-10-01", "2030-01-01"),
        # Issuer 2: one of four bonds switches -> share too small, no event.
        _row("B1", "I", "2015-01-01", "2019-06-09"), _row("B1", "H", "2019-06-10", "2030-01-01"),
        _row("B2", "I", "2015-01-01", "2030-01-01"), _row("B3", "I", "2015-01-01", "2030-01-01"),
        _row("B4", "I", "2015-01-01", "2030-01-01"),
        # Issuer 3: H -> I (an upgrade) is never counted.
        _row("C1", "H", "2015-01-01", "2019-01-31"), _row("C1", "I", "2019-02-01", "2030-01-01"),
        _row("C2", "H", "2015-01-01", "2019-01-31"), _row("C2", "I", "2019-02-01", "2030-01-01"),
    ]
    link = (_link(["A1", "A2", "A3"], 1) + _link(["B1", "B2", "B3", "B4"], 2)
            + _link(["C1", "C2"], 3))
    return pd.DataFrame(rows), pd.DataFrame(link)


def test_transitions_only_count_investment_grade_to_high_yield() -> None:
    history, _ = _world()
    switched = fa.transitions(history)
    assert sorted(switched["cusip_id"]) == ["A1", "A2", "A3", "B1"]


def test_issuer_rule_finds_exactly_the_one_real_event() -> None:
    history, link = _world()
    months = fa.issuer_events(history, link, start="2014-01-01", end="2026-01-01")
    events = months[months["is_event"]]
    found = list(zip(events["permco"], events["mon"].dt.strftime("%Y-%m"), strict=True))
    assert found == [(1, "2018-03")]
    march = months[(months["permco"] == 1) & (months["mon"] == "2018-03-01")].iloc[0]
    assert (march["n_switched"], march["n_alive"]) == (2, 3)
    october = months[(months["permco"] == 1) & (months["mon"] == "2018-10-01")].iloc[0]
    assert not october["first_in_gap"]
    issuer_two = months[months["permco"] == 2].iloc[0]
    assert issuer_two["share"] == 0.25 and not issuer_two["is_event"]


def test_sp_falls_and_match_rate() -> None:
    ratings = pd.DataFrame({
        "gvkey": ["g1", "g1", "g2", "g2", "g3", "g3"],
        "datadate": ["2018-02-28", "2018-03-31", "2018-01-31", "2018-02-28",
                     "2018-01-31", "2018-02-28"],
        "splticrm": ["BBB-", "BB+", "BBB", "D", "BB", "B"],
        "permco": [1, 1, 2, 2, 3, 3],
    })
    falls = fa.sp_falls(ratings)
    assert list(falls["permco"]) == [1]  # BBB -> D is default, BB -> B was never IG
    trace = pd.DataFrame({"permco": [1, 9], "mon": pd.to_datetime(["2018-05-01", "2018-05-01"])})
    assert fa.match_rate(falls, trace, window_months=3) == 1.0
    assert fa.match_rate(trace, falls, window_months=3) == 0.5
    assert fa.match_rate(falls, trace, window_months=1) == 0.0
