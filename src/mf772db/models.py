"""Model-based stand-ins for series that can't be pulled (added 2026-11-20). Each goes in its own
column, named "model", and never into an observed column. Each is scored against the observed
series where both exist, and the scores are saved beside the build (model_checks_<tag>.csv).

1. iv3m_100_model: 3-month at-the-money implied vol, for funds or weeks without options (KBDC
   has none). A pooled regression on the 23 funds with options of log IV on log realized vol
   over 1, 3 and 12 months (Corsi 2009's HAR idea, at longer horizons than
   his 1, 5 and 22 days) and the mean log IV of the other funds that week.
   Where a fund has under a year of prices, the same regression without the 12-month term.
   Scored by leaving each fund out in turn and predicting it from the other 22.
2. cds5y_note_model_bp: a five-year CDS-equivalent spread from the fund's own notes. For each
   note-week a flat default intensity h is solved so that the note's dirty price equals its
   coupons and principal discounted on the GSW zero curve, with 40% of par paid at default;
   the fund-week value is the median h over its notes (0.5 to 10 years left, price 40 to 130),
   times (1 - 0.4). A flat intensity gives a par CDS spread of exactly h x (1 - recovery).
3. cds5y_equity_model_bp: CreditGrades (Finger et al. 2002, RiskMetrics technical document),
   from share price, equity vol (iv3m_100, else iv3m_100_model, else rv3m), debt per share
   (last debt figure public by that week / shares from market cap) and the 5-year GSW rate. The
   barrier's mean recovery L and its uncertainty lambda are fitted once on ARCC and OBDC, the
   two funds with traded CDS, through TRAIN_END, and tested on the weeks after it. Equations
   2.11-2.16 and 2.25-2.26 of the technical document (raw/quant/survival-corp/CGtechdoc.pdf);
   its Act/360 scaling is left out (absorbed by the fit).
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.special import log_ndtr, ndtr

RECOVERY = 0.4
TRAIN_END = "2026-08-31"
CDS_FUNDS = ("ARCC", "OBDC")
GSW = {1: "gsw_sveny01", 2: "gsw_sveny02", 3: "gsw_sveny03", 5: "gsw_sveny05",
       7: "gsw_sveny07", 10: "gsw_sveny10", 20: "gsw_sveny20", 30: "gsw_sveny30"}
HAR = ["lrv1m", "lrv3m", "lrv12m", "xiv"]


def _rmse(a: pd.Series, b: pd.Series) -> float:
    return float(np.sqrt(np.mean((a - b) ** 2)))


def _ols(frame: pd.DataFrame, x: list[str], y: str) -> np.ndarray:
    a = np.c_[np.ones(len(frame)), frame[x].to_numpy()]
    return np.linalg.lstsq(a, frame[y].to_numpy(), rcond=None)[0]


def _fit(frame: pd.DataFrame, x: list[str], beta: np.ndarray) -> np.ndarray:
    return np.c_[np.ones(len(frame)), frame[x].to_numpy()] @ beta


def iv_model(week: pd.DataFrame, day: pd.DataFrame) -> tuple[pd.DataFrame, list[dict]]:
    d = day.sort_values(["ticker", "date"])
    logret = np.log1p(d["ret"]).groupby(d["ticker"])
    for name, n in (("rv1m", 21), ("rv12m", 252)):
        d[name] = logret.transform(lambda s, n=n: s.rolling(n, min_periods=int(0.8 * n)).std())
    d[["rv1m", "rv12m"]] *= np.sqrt(252) * 100
    d["week"] = d["date"] + pd.to_timedelta((4 - d["date"].dt.weekday) % 7, unit="D")
    rv = d.groupby(["ticker", "week"])[["rv1m", "rv12m"]].last().reset_index()
    w = week[["ticker", "week", "iv3m_100", "rv3m"]].merge(rv, on=["ticker", "week"], how="left")
    for c in ("iv3m_100", "rv3m", "rv1m", "rv12m"):
        w["l" + c] = np.log(w[c].where(w[c] > 0))
    total = w.groupby("week")["liv3m_100"].agg(["sum", "count"])
    own = w["liv3m_100"].fillna(0)
    n_other = w["week"].map(total["count"]) - w["liv3m_100"].notna()
    w["xiv"] = ((w["week"].map(total["sum"]) - own) / n_other).where(n_other >= 5)  # peer mean
    scores, out = [], pd.Series(np.nan, index=w.index)
    spec = pd.Series(None, index=w.index, dtype=object)
    for x, label in ((HAR, "har+peer"), ([c for c in HAR if c != "lrv12m"], "no 12m vol")):
        train = w.dropna(subset=[*x, "liv3m_100"])
        sq, n = [], 0
        for t in sorted(train["ticker"].unique()):  # leave one fund out
            held = train["ticker"] == t
            pred = _fit(train[held], x, _ols(train[~held], x, "liv3m_100"))
            sq.append(((train.loc[held, "liv3m_100"] - pred) ** 2).sum())
            n += int(held.sum())
        base = _rmse(train["liv3m_100"], train["lrv3m"])
        scores.append({"model": f"iv3m_100_model ({label})", "test": "leave one fund out",
                       "obs": n, "rmse_log": float(np.sqrt(sum(sq) / n)),
                       "rmse_log_rv3m": base})
        rows = w[x].notna().all(axis=1) & out.isna()
        out[rows] = np.exp(_fit(w[rows], x, _ols(train, x, "liv3m_100")))
        spec[rows] = label
    week = week.merge(w[["ticker", "week"]].assign(iv3m_100_model=out, iv_model_spec=spec),
                      on=["ticker", "week"], how="left", validate="one_to_one")
    return week, scores


def _zero(market: pd.DataFrame) -> pd.DataFrame:
    """Weekly GSW zero yields (fraction, continuous) at 1 to 30 years, last day of each week."""
    m = market[["date", *GSW.values()]].dropna(subset=["gsw_sveny05"]).sort_values("date")
    m["week"] = m["date"] + pd.to_timedelta((4 - m["date"].dt.weekday) % 7, unit="D")
    return m.groupby("week")[list(GSW.values())].last().div(100)


def _curve(z: np.ndarray, t: np.ndarray) -> np.ndarray:
    """Zero yield at times t (rows x cols) from rows of the GSW grid, flat beyond the ends."""
    grid = np.array(list(GSW))
    out = np.empty_like(t)
    for i in range(t.shape[0]):
        out[i] = np.interp(t[i], grid, z[i])
    return out


def note_cds(notes: pd.DataFrame, market: pd.DataFrame) -> pd.DataFrame:
    n = notes.dropna(subset=["price", "cpn", "maturity"]).copy()
    n = (n.groupby(["ticker", "cusip", "week"])
         .agg(price=("price", "median"), cpn=("cpn", "first"), maturity=("maturity", "first"))
         .reset_index())
    n["ttm"] = (pd.to_datetime(n["maturity"]) - n["week"]).dt.days / 365.25
    n = n[n["ttm"].between(0.5, 10) & n["price"].between(40, 130)]
    z = _zero(market)
    n = n[n["week"].isin(z.index)].reset_index(drop=True)
    if n.empty:
        return pd.DataFrame(columns=["ticker", "week", "cds5y_note_model_bp", "notes_used"])
    k = np.arange(21)  # coupon k counts back from maturity, semiannual
    times = n["ttm"].to_numpy()[:, None] - 0.5 * k[None, :]
    live = times > 0
    times = np.where(live, times, np.nan)
    accrued = n["cpn"].to_numpy() / 2 * (1 - (n["ttm"].to_numpy() % 0.5) / 0.5)
    dirty = n["price"].to_numpy() + accrued
    flows = np.where(live, n["cpn"].to_numpy()[:, None] / 2, 0.0)
    flows[:, 0] += 100
    y = _curve(z.loc[n["week"]].to_numpy(), np.nan_to_num(times))
    prev = np.where(live, np.nan_to_num(times) - 0.5, 0).clip(min=0)
    mid = (np.nan_to_num(times) + prev) / 2

    def value(h: np.ndarray) -> np.ndarray:
        t = np.nan_to_num(times)
        surv, surv_prev = np.exp(-h[:, None] * t), np.exp(-h[:, None] * prev)
        disc, disc_mid = np.exp(-y * t), np.exp(-y * mid)
        coupons = (flows * disc * surv * live).sum(axis=1)
        default = (RECOVERY * 100 * (surv_prev - surv) * disc_mid * live).sum(axis=1)
        return coupons + default

    lo, hi = np.zeros(len(n)), np.full(len(n), 2.0)
    for _ in range(60):  # bisection: value falls as h rises
        h = (lo + hi) / 2
        above = value(h) > dirty
        lo, hi = np.where(above, h, lo), np.where(above, hi, h)
    n["h"] = np.where(value(np.zeros(len(n))) <= dirty, 0.0, (lo + hi) / 2)
    out = n.groupby(["ticker", "week"]).agg(h=("h", "median"), notes_used=("cusip", "nunique"))
    out["cds5y_note_model_bp"] = out.pop("h") * (1 - RECOVERY) * 1e4
    return out.reset_index()


def creditgrades(s: np.ndarray, vol: np.ndarray, debt: np.ndarray, r: np.ndarray, lam: float,
                 big_l: float, t: float = 5.0) -> np.ndarray:
    """Five-year CreditGrades spread, bp. vol is the equity vol as a fraction."""
    ld = big_l * debt
    sig = vol * s / (s + ld)
    log_d = np.log((s + ld) / ld) + lam ** 2

    def surv(a: np.ndarray) -> np.ndarray:
        return ndtr(-a / 2 + log_d / a) - np.exp(log_d) * ndtr(-a / 2 - log_d / a)

    xi = lam ** 2 / sig ** 2
    z = np.sqrt(0.25 + 2 * r / sig ** 2)

    def g(u: np.ndarray) -> np.ndarray:
        su = sig * np.sqrt(u)
        return (np.exp((z + 0.5) * log_d + log_ndtr(-log_d / su - z * su))
                + np.exp((0.5 - z) * log_d + log_ndtr(-log_d / su + z * su)))

    p0, pt = surv(np.full_like(sig, lam)), surv(np.sqrt(sig ** 2 * t + lam ** 2))
    h = np.exp(r * xi) * (g(t + xi) - g(xi))
    spread = r * (1 - RECOVERY) * (1 - p0 + h) / (p0 - pt * np.exp(-r * t) - h)
    return spread * 1e4


def equity_cds(week: pd.DataFrame, quarter: pd.DataFrame,
               market: pd.DataFrame) -> tuple[pd.DataFrame, list[dict]]:
    w = week.copy()
    w["vol"] = w["iv3m_100"].fillna(w["iv3m_100_model"]).fillna(w["rv3m"]) / 100
    w["cg_vol_source"] = np.select([w["iv3m_100"].notna(), w["iv3m_100_model"].notna(),
                                    w["rv3m"].notna()], ["iv3m_100", "iv3m_100_model", "rv3m"],
                                   None)
    q = quarter.dropna(subset=["debt", "filed"])[["ticker", "filed", "debt"]].copy()
    q["filed"] = pd.to_datetime(q["filed"]).astype("datetime64[ns]")
    w["week"] = w["week"].astype("datetime64[ns]")
    w = pd.merge_asof(w.sort_values("week"), q.sort_values("filed"), left_on="week",
                      right_on="filed", by="ticker", direction="backward")
    shares = w["mktcap_usd"] / w["price"]
    w["dps"] = w["debt"] / shares
    w["r5"] = w["week"].map(_zero(market)["gsw_sveny05"])
    ok = w[["price", "vol", "dps", "r5"]].notna().all(axis=1) & (w["dps"] > 0) & (w["vol"] > 0)
    fit = ok & w["ticker"].isin(CDS_FUNDS) & w["cds5y_bp"].notna()
    train, test = fit & (w["week"] <= TRAIN_END), fit & (w["week"] > TRAIN_END)
    cols = [w.loc[train, c].to_numpy() for c in ("price", "vol", "dps", "r5")]
    best, target = (np.inf, 0.3, 0.5), np.log(w.loc[train, "cds5y_bp"].to_numpy())
    for lam in np.linspace(0.05, 2.5, 99):
        for big_l in np.linspace(0.1, 1.0, 37):
            with np.errstate(all="ignore"):
                err = np.mean((np.log(creditgrades(*cols, lam, big_l)) - target) ** 2)
            if np.isfinite(err) and err < best[0]:
                best = (err, lam, big_l)
    _, lam, big_l = best
    with np.errstate(all="ignore"):
        model = creditgrades(*(w.loc[ok, c].to_numpy() for c in ("price", "vol", "dps", "r5")),
                             lam, big_l)
    w["cds5y_equity_model_bp"] = np.nan
    w.loc[ok, "cds5y_equity_model_bp"] = np.where(np.isfinite(model) & (model > 0), model, np.nan)
    scores = []
    for name, rows in (("train", train), ("test", test)):
        a, b = w.loc[rows, "cds5y_bp"], w.loc[rows, "cds5y_equity_model_bp"]
        scores.append({"model": f"cds5y_equity_model_bp (lambda {lam:.3f}, L {big_l:.3f})",
                       "test": f"{name}, {'through' if name == 'train' else 'after'} {TRAIN_END}",
                       "obs": int(rows.sum()), "rmse_bp": _rmse(a, b),
                       "rmse_log": _rmse(np.log(a), np.log(b)),
                       "corr": float(np.corrcoef(a, b)[0, 1]) if rows.sum() > 2 else np.nan})
    keep = ["ticker", "week", "cds5y_equity_model_bp", "cg_vol_source"]
    week = week.assign(week=week["week"].astype("datetime64[ns]"))
    return week.merge(w[keep], on=["ticker", "week"], how="left", validate="one_to_one"), scores


def score_notes(week: pd.DataFrame) -> list[dict]:
    rows = week[["cds5y_bp", "cds5y_note_model_bp"]].notna().all(axis=1)
    a, b = week.loc[rows, "cds5y_bp"], week.loc[rows, "cds5y_note_model_bp"].clip(lower=1)
    return [{"model": "cds5y_note_model_bp", "test": "all weeks with traded CDS",
             "obs": int(rows.sum()), "rmse_bp": _rmse(a, b), "rmse_log": _rmse(np.log(a),
                                                                               np.log(b)),
             "corr": float(np.corrcoef(a, b)[0, 1]) if rows.sum() > 2 else np.nan}]


def add(week: pd.DataFrame, day: pd.DataFrame, quarter: pd.DataFrame, notes: pd.DataFrame,
        market: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    week, scores = iv_model(week, day)
    week = week.merge(note_cds(notes, market), on=["ticker", "week"], how="left",
                      validate="one_to_one")
    scores += score_notes(week)
    week, cg = equity_cds(week, quarter, market)
    return week, pd.DataFrame(scores + cg)
