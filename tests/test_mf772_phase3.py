"""Phase 3 machinery on cases with a known answer."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.mf772 import calibration, hazard, outcomes  # noqa: E402


def _panel(rows: list[tuple[str, str, bool]]) -> pd.DataFrame:
    q = pd.DataFrame(rows, columns=["borrower_key", "period", "non_accrual"]).assign(ticker="F")
    q = q.sort_values(["borrower_key", "period"])
    prior = q.groupby("borrower_key")["non_accrual"].cummax().groupby(q["borrower_key"]).shift(
        fill_value=False)
    first = q.groupby("borrower_key").cumcount() > 0
    return q.assign(first_na=q["non_accrual"] & ~prior & first)


def test_events_hazard_and_censoring() -> None:
    p = ["2023-03-31", "2023-06-30", "2023-09-30", "2023-12-31", "2024-03-31"]
    q = _panel([("a", p[0], False), ("a", p[1], False), ("a", p[2], True),   # NA at step 2
                ("b", p[0], False), ("b", p[1], False),                      # exits after step 1
                ("c", p[0], False), ("c", p[2], True),                       # gap: censored
                ("d", p[0], False), ("d", p[1], True), ("d", p[2], False),   # cured: not at risk
                ("d", p[3], True)])
    f = outcomes.filing_index(pd.DataFrame({"ticker": "F", "period": p}))
    e = outcomes.events(q, f, (1, 2, 3)).set_index(["borrower_key", "period"])
    assert e.loc[("a", p[0]), ["y_1", "y_2"]].tolist() == [0.0, 1.0]
    assert np.isnan(e.loc[("a", p[0]), "y_3"])            # event came earlier
    assert e.loc[("a", p[1]), "y_1"] == 1.0
    assert e.loc[("b", p[0]), "y_1"] == 0.0 and np.isnan(e.loc[("b", p[0]), "y_2"])
    assert np.isnan(e.loc[("b", p[1]), "y_1"])            # drops off: censored
    assert np.isnan(e.loc[("c", p[0]), "y_1"])            # gap breaks the run
    assert e.loc[("d", p[0]), "y_1"] == 1.0
    assert not e.loc[("d", p[2]), "at_risk"]              # back to accruing, already defaulted
    assert e.loc[("a", p[0]), "vintage"] == "on book at start"


def _sim(n: int, beta: float, seed: int) -> pd.DataFrame:
    """Loans with a constant per-step hazard set by x, observed 4 steps or censored at random."""
    rng = np.random.Generator(np.random.PCG64(seed))
    x = rng.standard_normal(n)
    h = 1 / (1 + np.exp(-(-4.0 + beta * x)))
    d = pd.DataFrame({"borrower_key": rng.integers(0, n // 3, n).astype(str), "x": x,
                      "lq": 0.05 + 0 * x, "g": rng.integers(0, 5, n).astype(str)})
    alive = np.ones(n, bool)
    for k in (1, 2, 3, 4):
        seen = alive & (rng.random(n) > 0.1)                 # 10% exit per step
        ev = seen & (rng.random(n) < h)
        d[f"y_{k}"] = np.where(seen, ev.astype(float), np.nan)
        alive = seen & ~ev
    return d.assign(h=h)


def test_hazard_recovers_beta() -> None:
    d = _sim(60_000, 0.5, 7)
    d["dummy"] = False
    res = hazard.fit(d[d["y_1"].notna()], "y_1", "x", ["g"], ["dummy"], [], "borrower_key")
    assert abs(res["beta"] - 0.5) < 3 * res["se"]
    assert res["auc_model"] > 0.55


def test_calibration_km_matches_planted_hazard() -> None:
    d = _sim(60_000, 0.0, 11)                             # hazard 1/(1+e^4) per step for all
    h = 1 / (1 + np.exp(4.0))
    t = calibration.table(d, [], "lq", (1, 2, 3, 4), reps=100, seed=1)
    for k in (1, 2, 3, 4):
        row = t[t["k"] == k].iloc[0]
        assert abs(row["realized_pd"] - (1 - (1 - h) ** k)) < 0.004 * k
        assert abs(row["lambda_p"] - (-4 * np.log(1 - h))) < 0.012
        assert row["ratio_lo95"] < row["ratio"] < row["ratio_hi95"]
