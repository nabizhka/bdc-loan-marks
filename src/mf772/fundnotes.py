"""H5 panel: three credit measures per fund and quarter end.

select_notes()     the fund's own notes on its last priced week in the 4 weeks before the filing
note_intensity()   the Phase 4 bond curve fitted per fund-quarter (bondpanel.fit_all)
mark_intensity()   principal-weighted mark-implied intensity over accruing loans (Phase 3)
panel()            notes, marks and breach on one fund-quarter grid, with one-quarter changes
Rules: docs/preregistration.md, "Do the fund's own prices agree, and do they
move first?" (fixed 2026-11-25).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.mf772 import bondcurve, bondpanel, prereg

KEY = ["ticker", "period"]


def yield_price(ytm: np.ndarray, cpn: np.ndarray, ttm: np.ndarray) -> np.ndarray:
    """Clean price per 100 implied by a semiannual yield to maturity (percent)."""
    out = np.full(len(ttm), np.nan)
    for i, (y, c, t) in enumerate(zip(ytm / 100, cpn / 100, ttm, strict=True)):
        if not (np.isfinite(y) and np.isfinite(c) and np.isfinite(t)) or t <= 0 or y <= -1:
            continue
        ts = t - 0.5 * np.arange(int(np.ceil(t * 2)))
        v = (1 + y / 2) ** (-2 * ts[ts > 0])
        dirty = (c / 2 * v).sum() + (1 + y / 2) ** (-2 * t)
        out[i] = 100 * (dirty - bondcurve.accrued(np.array([t]), np.array([c]))[0])
    return out


def select_notes(nw: pd.DataFrame, quarter_ends: pd.DataFrame) -> tuple[pd.DataFrame, list]:
    """quarter_ends: ticker, period (YYYY-MM-DD), optional asof. Coupons are semiannual.

    With an `asof` column (the filing date) the window is the 4 weeks strictly before it, so the
    note price is what the market knew just before the schedule was published (change log
    2026-11-25). Without it the window ends at the period, the first run's rule."""
    d = nw.copy()
    d["week"] = pd.to_datetime(d["week"]).astype("datetime64[ns]")
    funnel = [("note-weeks", len(d))]
    # Change log 2026-11-25, after the first run: notes quoted per $25 or $1 of face (median
    # price below 40) are out, and TRACE rows whose price disagrees with their own yield by
    # more than 5 points (convertibles, bad prints) are out. Bloomberg yields are not used to
    # screen: they disagree with TRACE far more often than Bloomberg prices do.
    med = d.groupby("cusip")["price"].transform("median")
    d = d[med >= prereg.H5_PAR_QUOTED_MIN]
    funnel.append(("quoted per 100 of face (median price 40 or more)", len(d)))
    gap = (d["price"] - yield_price(d["ytm"].to_numpy(float), d["cpn"].to_numpy(float),
                                    d["ttm_years"].to_numpy(float))).abs()
    d = d[(d["source"] != "trace") | ~(gap > prereg.H5_TRACE_YIELD_GAP)]  # no yield: kept
    funnel.append(("TRACE price agrees with its own yield within 5 points", len(d)))
    d = d[d["cpn"].gt(0) & d["ttm_years"].between(*prereg.BOND_TTM)
          & d["price"].between(*prereg.BOND_PRICE)
          & d["spread_gsw_bp"].between(*prereg.BOND_SPREAD_BP)]
    funnel.append(("coupon > 0, 0.5 to 30y, price 20 to 150, spread screen", len(d)))
    # After the screens, one price per note-week: TRACE (transactions) first, Bloomberg otherwise.
    d["src_rank"] = (d["source"] != "trace").astype(int)
    d = d.sort_values(["cusip", "week", "src_rank"]).drop_duplicates(["cusip", "week"])
    d = d.drop(columns="src_rank")
    funnel.append(("one price per note-week (TRACE first)", len(d)))
    asof = "asof" in quarter_ends
    qe = quarter_ends[[*KEY, *(["asof"] if asof else [])]].drop_duplicates(KEY).copy()
    qe["end"] = pd.to_datetime(qe["asof" if asof else "period"]).astype("datetime64[ns]")
    qe = qe.dropna(subset=["end"])[[*KEY, "end"]]
    d = d.merge(qe, on="ticker", how="inner")
    lo = d["end"] - pd.Timedelta(weeks=prereg.H5_NOTE_WINDOW_WEEKS)
    inside = (d["week"] < d["end"]) if asof else (d["week"] <= d["end"])
    d = d[inside & (d["week"] >= lo if asof else d["week"] > lo)]
    last = d.groupby(KEY)["week"].transform("max")
    d = d[d["week"] == last].sort_values([*KEY, "cusip"]).reset_index(drop=True)
    funnel.append((f"notes on the fund's last priced week in the 4 weeks "
                   f"{'before the filing' if asof else 'to quarter end'}", len(d)))
    funnel.append(("fund-quarters with notes", int(d.groupby(KEY).ngroups)))
    return d.drop(columns="end"), funnel


def note_intensity(d: pd.DataFrame, market: pd.DataFrame, workers: int = 8,
                   reach: float = 0.0) -> pd.DataFrame:
    """One row per fund-quarter x recovery: pieces, lq_1y/3y/5y, fit stats."""
    if d.empty:
        return pd.DataFrame(columns=[*KEY, "recovery"])
    return bondpanel.fit_all(d, market, workers=workers, key=KEY, reach=reach)


def mark_intensity(lq: pd.DataFrame, q: pd.DataFrame) -> pd.DataFrame:
    """lq: Phase 3 loan_quarter_lq rows (accruing loans); q: loan_quarter (principal)."""
    pr = q[["ticker", "borrower_key", "period", "principal", "non_accrual"]].assign(
        period=lambda x: x["period"].astype(str))
    m = lq[lq["lien_main"].isin(prereg.LIENS_IN)].merge(
        pr, on=["ticker", "borrower_key", "period"], how="left", validate="one_to_one")
    m = m[~m["non_accrual"].fillna(False).astype(bool) & m["principal"].gt(0)
          & m["lq_base"].notna()]
    g = m.groupby(KEY)
    out = pd.DataFrame({
        "mark_lq": g.apply(lambda x: np.average(x["lq_base"], weights=x["principal"]),
                           include_groups=False),
        "mark_loans": g.size()}).reset_index()
    return out[out["mark_loans"] >= prereg.H5_MIN_LOANS].reset_index(drop=True)


def panel(fq: pd.DataFrame, notes: pd.DataFrame, marks: pd.DataFrame,
          breach: pd.DataFrame, listed: set[str]) -> pd.DataFrame:
    """Fund-quarter grid with note_lq_5y/1y, mark_lq, book_mark, breach_1y and changes."""
    g = fq.assign(period=pd.to_datetime(fq["date"]).dt.strftime("%Y-%m-%d"))[
        ["ticker", "period", "book_mark"]].drop_duplicates(KEY)
    n = notes[np.isclose(notes["recovery"], prereg.H5_NOTE_RECOVERY)].rename(
        columns={"lq_5y": "note_lq_5y", "lq_1y": "note_lq_1y", "n_bonds": "note_n"})
    g = g.merge(n[[*KEY, "note_lq_5y", "note_lq_1y", "note_n", "at_bound"]], on=KEY, how="left")
    g = g.merge(marks, on=KEY, how="left")
    b = breach[breach["status"].isin(["ok", "at or below barrier"])].rename(
        columns={"date": "period"})[[*KEY, "breach_1y"]]
    g = g.merge(b, on=KEY, how="left")
    g["listed"] = g["ticker"].isin(listed)
    g = g.sort_values(KEY).reset_index(drop=True)
    g["q"] = pd.PeriodIndex(g["period"], freq="Q").astype(str)
    # Consecutive quarters only: a change needs the fund's previous quarter in the grid.
    qi = pd.PeriodIndex(g["period"], freq="Q").asi8
    g["qi"] = qi
    prev = g.groupby("ticker")["qi"].shift(1)
    ok = (g["qi"] - prev) == 1
    for c in ("note_lq_5y", "note_lq_1y", "mark_lq", "book_mark", "breach_1y"):
        g[f"d_{c}"] = (g[c] - g.groupby("ticker")[c].shift(1)).where(ok)
    return g


def lead_frame(g: pd.DataFrame, x: str, own: str, h: int) -> pd.DataFrame:
    """Rows at t with y = own's change at t + h (same fund, h quarters on), x and own at t."""
    fut = g[["ticker", "qi", own]].rename(columns={own: "y"})
    fut["qi"] = fut["qi"] - h
    d = g[["ticker", "qi", "q", x, own]].merge(fut, on=["ticker", "qi"], how="inner",
                                               validate="one_to_one")
    d = d.dropna(subset=["y", x, own]).rename(columns={x: "x", own: "own"})
    return d.sort_values(["ticker", "qi"]).reset_index(drop=True)


def lead_matrix(d: pd.DataFrame, quarter_effects: bool = True) -> np.ndarray:
    """[x, own, quarter dummies, constant]; x is column 0."""
    parts = [d[["x", "own"]].astype(float)]
    if quarter_effects:
        parts.append(pd.get_dummies(d["q"], prefix="q", drop_first=True, dtype=float))
    m = pd.concat(parts, axis=1)
    m["const"] = 1.0
    return m.to_numpy(float)
