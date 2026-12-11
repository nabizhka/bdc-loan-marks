"""Fallen-angel issuer events from TRACE master-file grade history (I -> H).

TRACE's master file carries a grade flag per bond (I investment grade, H high yield, N not rated)
with validity dates. A bond-level I -> H change can be a real downgrade, a reclassification, or a
rating withdrawal, so an ISSUER event needs most of the issuer's bonds to switch together:

    event = issuer-month where at least `min_switched` universe bonds switch I -> H,
            and they are at least `min_share` of the issuer's bonds alive that month,
            and the issuer had no switching month in the previous `gap_days` days.

The S&P check (`sp_falls`, `match_rate`) validates the rule where letter ratings exist (to 2017-02).
"""
from __future__ import annotations

import pandas as pd

IG_RATINGS = frozenset({"AAA", "AA+", "AA", "AA-", "A+", "A", "A-", "BBB+", "BBB", "BBB-"})
NOT_A_RATING = frozenset({"SD", "D", "NR", "N.M.", "Suspended"})
FAR_FUTURE = pd.Timestamp("2099-12-31")


def _dates(frame: pd.DataFrame, *columns: str) -> pd.DataFrame:
    frame = frame.copy()
    for column in columns:
        frame[column] = pd.to_datetime(frame[column])
    return frame


def link_issuers(rows: pd.DataFrame, link: pd.DataFrame, on_date: str) -> pd.DataFrame:
    """Attach permco to bond rows, using the link row valid on `on_date`. Unlinked rows drop."""
    link = _dates(link, "link_startdt", "link_enddt")
    merged = rows.merge(link[["cusip", "permco", "link_startdt", "link_enddt"]],
                        left_on="cusip_id", right_on="cusip", how="inner")
    valid = merged[(merged[on_date] >= merged["link_startdt"])
                   & (merged[on_date] <= merged["link_enddt"])]
    keep = [c for c in rows.columns] + ["permco"]
    return valid.drop_duplicates(subset=[*rows.columns])[keep]


def transitions(history: pd.DataFrame) -> pd.DataFrame:
    """Bond-level I -> H changes: one row per (cusip_id, chg_dt)."""
    history = _dates(history, "stdt").sort_values(["cusip_id", "stdt"])
    history["prev_grade"] = history.groupby("cusip_id")["grade"].shift()
    switched = history[(history["prev_grade"] == "I") & (history["grade"] == "H")]
    return switched[["cusip_id", "stdt"]].rename(columns={"stdt": "chg_dt"}).reset_index(drop=True)


def alive_counts(history: pd.DataFrame, link: pd.DataFrame,
                 candidates: pd.DataFrame) -> pd.DataFrame:
    """Distinct universe bonds per (permco, mon) whose master row overlaps that month."""
    history = _dates(history, "stdt", "enddt")
    history["enddt"] = history["enddt"].fillna(FAR_FUTURE)
    linked = link_issuers(history, link, on_date="stdt")
    pairs = candidates[["permco", "mon"]].drop_duplicates().merge(linked, on="permco")
    month_end = pairs["mon"] + pd.offsets.MonthEnd(0)
    overlap = pairs[(pairs["stdt"] <= month_end) & (pairs["enddt"] >= pairs["mon"])]
    counts = overlap.groupby(["permco", "mon"])["cusip_id"].nunique().rename("n_alive")
    return counts.reset_index()


def issuer_events(history: pd.DataFrame, link: pd.DataFrame, *, start: str, end: str,
                  min_switched: int = 2, min_share: float = 0.5,
                  gap_days: int = 365) -> pd.DataFrame:
    """Every issuer-month with a switch, the rule columns, and `is_event`."""
    switched = transitions(history)
    switched = switched[(switched["chg_dt"] >= start) & (switched["chg_dt"] < end)]
    switched = link_issuers(switched, link, on_date="chg_dt")
    switched["mon"] = switched["chg_dt"].dt.to_period("M").dt.to_timestamp()
    months = (switched.groupby(["permco", "mon"])["cusip_id"].nunique()
              .rename("n_switched").reset_index())
    months = months.merge(alive_counts(history, link, months), on=["permco", "mon"], how="left")
    months["share"] = months["n_switched"] / months["n_alive"]
    months = months.sort_values(["permco", "mon"])
    gap = months.groupby("permco")["mon"].diff().dt.days
    months["first_in_gap"] = gap.isna() | (gap > gap_days)
    months["passes_share"] = (months["n_switched"] >= min_switched) & (months["share"] >= min_share)
    months["is_event"] = months["first_in_gap"] & months["passes_share"]
    return months.reset_index(drop=True)


def sp_falls(ratings: pd.DataFrame) -> pd.DataFrame:
    """S&P issuer moves from investment grade to a speculative-grade rating, by permco-month."""
    ratings = _dates(ratings, "datadate").sort_values(["gvkey", "datadate"])
    ratings["prev"] = ratings.groupby("gvkey")["splticrm"].shift()
    fell = ratings[ratings["prev"].isin(IG_RATINGS)
                   & ~ratings["splticrm"].isin(IG_RATINGS)
                   & ~ratings["splticrm"].isin(NOT_A_RATING)]
    fell = fell.assign(mon=fell["datadate"].dt.to_period("M").dt.to_timestamp())
    return fell[["gvkey", "permco", "mon"]].drop_duplicates().reset_index(drop=True)


def match_rate(left: pd.DataFrame, right: pd.DataFrame, window_months: int = 3) -> float:
    """Share of `left` (permco, mon) rows matched by a `right` row for that permco in the window."""
    if left.empty:
        return float("nan")
    pairs = left[["permco", "mon"]].reset_index().merge(right[["permco", "mon"]], on="permco",
                                                         suffixes=("", "_r"))
    months_apart = ((pairs["mon"].dt.year - pairs["mon_r"].dt.year) * 12
                    + (pairs["mon"].dt.month - pairs["mon_r"].dt.month)).abs()
    matched = pairs.loc[months_apart <= window_months, "index"].nunique()
    return matched / len(left)
