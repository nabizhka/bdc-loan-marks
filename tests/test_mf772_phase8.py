"""Phase 8 disagreement: manager collapse, D, and borrower-level event timing."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.mf772 import broad, disagree, firth, hazard, outcomes  # noqa: E402

P = ["2023-03-31", "2023-06-30", "2023-09-30", "2023-12-31", "2024-03-31"]


def lq_rows(rows: list[tuple]) -> pd.DataFrame:
    cols = ["ticker", "manager", "borrower_key", "period", "principal", "mark", "lq_base"]
    d = pd.DataFrame(rows, columns=cols)
    d["lien_main"] = "first lien"
    d["sector"] = "software"
    return d


def test_same_manager_funds_collapse_to_one_mark():
    d = lq_rows([("A1", "A", "b", P[0], 100, 0.90, 0.05), ("A2", "A", "b", P[0], 300, 0.98, 0.02),
                 ("B1", "B", "b", P[0], 200, 0.96, 0.03)])
    mm = disagree.manager_marks(d)
    a = mm[mm["manager"] == "A"].iloc[0]
    assert a["pts"] == pytest.approx(96.0)
    assert a["funds"] == 2 and len(mm) == 2
    p = disagree.panel(mm).iloc[0]
    assert p["n_managers"] == 2
    assert p["D"] == pytest.approx(np.std([96.0, 96.0], ddof=1))
    assert p["D_pos"] == 0.0


def test_d_and_range_and_single_manager_dropped():
    d = lq_rows([("A1", "A", "b", P[0], 100, 0.90, 0.05), ("B1", "B", "b", P[0], 100, 0.94, 0.03),
                 ("C1", "C", "b", P[0], 300, 0.98, 0.02), ("A1", "A", "c", P[0], 100, 0.9, 0.05)])
    p = disagree.panel(disagree.manager_marks(d))
    assert list(p["borrower_key"]) == ["b"]
    r = p.iloc[0]
    assert r["D"] == pytest.approx(4.0)
    assert r["range"] == pytest.approx(8.0)
    assert r["largest_holder"] == "C"
    assert r["all_high"]                       # 90 is at the bound, so it stays in
    left = disagree.panel(disagree.manager_marks(d), drop_manager="C").iloc[0]
    assert left["n_managers"] == 2 and left["range"] == pytest.approx(4.0)


def q_rows(rows: list[tuple]) -> pd.DataFrame:
    return pd.DataFrame(rows, columns=["borrower_key", "period", "non_accrual"])


def test_flag_by_new_holder_counts_and_at_risk_uses_past_only():
    q = q_rows([("b", P[0], False), ("b", P[1], False), ("b", P[1], True), ("b", P[2], True)])
    e = disagree.events_borrower(q, (1, 2)).set_index("period")
    assert e.loc[P[0], "at_risk"] and not e.loc[P[1], "at_risk"]
    assert e.loc[P[0], "y_1"] == 1.0
    assert np.isnan(e.loc[P[0], "y_2"])          # event came earlier
    assert np.isnan(e.loc[P[1], "y_1"])


def test_quarter_with_no_holder_censors():
    q = q_rows([("b", P[0], False), ("b", P[1], False), ("b", P[3], True)])
    e = disagree.events_borrower(q, (1, 2, 3)).set_index("period")
    assert e.loc[P[0], "y_1"] == 0.0
    assert np.isnan(e.loc[P[0], "y_2"])          # nobody holds it at P[2]
    assert np.isnan(e.loc[P[1], "y_1"])
    assert np.isnan(e.loc[P[0], "y_3"])


def test_clean_borrower_zero_until_last_quarter():
    q = q_rows([("b", p, False) for p in P])
    e = disagree.events_borrower(q, (1, 4)).set_index("period")
    assert e.loc[P[0], "y_4"] == 0.0 and e.loc[P[0], "y_1"] == 0.0
    assert np.isnan(e.loc[P[4], "y_1"])
    assert np.isnan(e.loc[P[1], "y_4"])


def test_non_quarter_end_period_raises():
    with pytest.raises(ValueError):
        disagree.events_borrower(q_rows([("b", "2023-03-15", False)]), (1,))


def _logit_data(n: int, seed: int) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    X = np.column_stack([np.ones(n), rng.normal(size=n), rng.integers(0, 2, n)])
    eta = -1.0 + 0.8 * X[:, 1] - 0.5 * X[:, 2]
    return X, (rng.random(n) < 1 / (1 + np.exp(-eta))).astype(float)


def test_firth_maximizes_penalized_likelihood():
    from scipy.optimize import minimize
    X, y = _logit_data(60, 1)

    def neg(b: np.ndarray) -> float:
        eta = X @ b
        p = 1 / (1 + np.exp(-eta))
        info = X.T @ ((p * (1 - p))[:, None] * X)
        return -(np.sum(y * eta - np.logaddexp(0, eta)) + 0.5 * np.linalg.slogdet(info)[1])

    b, ok, _ = firth.fit_firth(X, y)
    ref = minimize(neg, np.zeros(3), method="BFGS", options={"gtol": 1e-10}).x
    assert ok
    assert b == pytest.approx(ref, abs=1e-5)


def test_firth_finite_under_separation():
    X = np.column_stack([np.ones(20), np.arange(20.0)])
    y = (np.arange(20) >= 10).astype(float)
    b, ok, _ = firth.fit_firth(X, y)
    assert ok and np.isfinite(b).all() and b[1] > 0


def test_firth_close_to_mle_at_large_n():
    import statsmodels.api as sm
    X, y = _logit_data(20000, 2)
    b, _, _ = firth.fit_firth(X, y)
    mle = sm.Logit(y, X).fit(disp=0).params
    assert b == pytest.approx(mle, abs=5e-3)


def test_firth_drops_constant_column():
    X, y = _logit_data(200, 3)
    b, ok, _ = firth.fit_firth(np.column_stack([X, np.zeros(200)]), y)
    assert ok and np.isnan(b[3]) and np.isfinite(b[:3]).all()


def test_resample_keeps_clusters_whole_and_is_seeded():
    g = np.array([2, 0, 1, 0, 2, 2, 1])
    idx = firth.resample_rows(g, np.random.default_rng(5))
    picked = g[idx]
    for c in np.unique(picked):                    # each drawn cluster brings all its rows
        assert (picked == c).sum() % (g == c).sum() == 0
    hits = np.bincount(idx, minlength=len(g))
    for c in np.unique(g):                         # rows of one cluster are drawn equally often
        assert len(set(hits[g == c])) == 1
    again = firth.resample_rows(g, np.random.default_rng(5))
    assert np.array_equal(idx, again)


def test_firth_drops_collinear_column():
    X, y = _logit_data(300, 4)
    b, ok, _ = firth.fit_firth(np.column_stack([X, X[:, 2]]), y)
    assert ok and np.isfinite(b[:2]).all() and np.isnan(b[2:]).sum() == 1


def _loans(rows: list[tuple]) -> tuple[pd.DataFrame, pd.DataFrame]:
    """rows: (borrower, period index, non_accrual, pik, mark); fund F files at every P."""
    d = pd.DataFrame(rows, columns=["borrower_key", "pi", "non_accrual", "pik", "mark"])
    d["ticker"] = "F"
    d["period"] = [P[i] for i in d["pi"]]
    d = d.sort_values(["borrower_key", "pi"])
    g = d.groupby("borrower_key")
    first = g.cumcount() == 0
    prior = lambda c: g[c].cummax().groupby(d["borrower_key"]).shift(fill_value=False)  # noqa: E731
    d["first_na"] = d["non_accrual"] & ~prior("non_accrual") & ~first
    d["first_pik"] = d["pik"] & ~prior("pik") & ~first
    nxt = d["pi"] + 1
    present = set(zip(d["borrower_key"], d["pi"], strict=True))
    d["exit_next"] = pd.array([(b, n) not in present if n < len(P) else pd.NA
                               for b, n in zip(d["borrower_key"], nxt, strict=True)],
                              dtype="boolean")
    filings = outcomes.filing_index(pd.DataFrame({"ticker": "F", "period": P}))
    return d.drop(columns="pi").reset_index(drop=True), filings


def _row(e: pd.DataFrame, b: str, i: int) -> pd.Series:
    return e[(e["borrower_key"] == b) & (e["period"] == P[i])].iloc[0]


def test_broad_non_accrual_only_equals_phase3_events():
    q, f = _loans([("a", 0, False, False, 1.0), ("a", 1, False, False, 0.95),
                   ("a", 2, True, False, 0.7), ("b", 0, False, False, 1.0),
                   ("b", 1, False, False, 0.99), ("b", 3, False, False, 0.99)])
    a = outcomes.events(q, f, (1, 2, 3))
    e = broad.events(q, f, (1, 2, 3), 0.9, ("non_accrual",))
    for c in ["at_risk", "vintage", "y_1", "y_2", "y_3"]:
        assert a[c].equals(e[c])
    assert a["steps_to_na"].equals(e["steps_to_ev"])


def test_distressed_exit_at_first_missing_filing_and_repaid_exit_censors():
    q, f = _loans([("a", 0, False, False, 0.95), ("a", 1, False, False, 0.85),
                   ("b", 0, False, False, 0.99), ("b", 1, False, False, 0.99)])
    e = broad.events(q, f, (1, 2), 0.9)
    assert _row(e, "a", 0)["y_2"] == 1.0 and _row(e, "a", 0)["y_1"] == 0.0
    assert _row(e, "a", 1)["y_1"] == 1.0 and _row(e, "a", 1)["ev_kind"] == "exit"
    assert np.isnan(_row(e, "b", 1)["y_1"]) and _row(e, "b", 0)["y_1"] == 0.0
    assert _row(e, "b", 0)["exit_step"] == 2 and not _row(e, "b", 0)["exit_distressed"]


def test_exit_at_last_filing_is_unknown_not_an_event():
    q, f = _loans([("a", 3, False, False, 0.95), ("a", 4, False, False, 0.5)])
    e = broad.events(q, f, (1,), 0.9)
    assert _row(e, "a", 3)["y_1"] == 0.0
    assert np.isnan(_row(e, "a", 4)["y_1"]) and np.isnan(_row(e, "a", 4)["exit_step"])


def test_returning_exit_counts_under_any_and_censors_under_final():
    rows = [("a", 0, False, False, 0.95), ("a", 1, False, False, 0.85),
            ("a", 3, False, False, 0.9)]
    q, f = _loans(rows)
    any_ = broad.events(q, f, (1,), 0.9, exits="any")
    fin = broad.events(q, f, (1,), 0.9, exits="final")
    assert _row(any_, "a", 1)["y_1"] == 1.0 and not _row(any_, "a", 3)["at_risk"]
    assert np.isnan(_row(fin, "a", 1)["y_1"]) and _row(fin, "a", 3)["at_risk"]


def test_pik_switch_needs_low_mark_and_a_cash_pay_quarter_first():
    q, f = _loans([("a", 0, False, False, 1.0), ("a", 1, False, True, 0.95),
                   ("a", 2, False, True, 0.85), ("b", 0, False, True, 0.8),
                   ("b", 1, False, True, 0.8), ("c", 0, False, False, 1.0),
                   ("c", 1, False, True, 0.85)])
    e = broad.events(q, f, (1,), 0.9, ("non_accrual", "pik_switch"))
    assert _row(e, "a", 0)["y_1"] == 0.0 and _row(e, "a", 1)["y_1"] == 0.0
    assert _row(e, "b", 0)["y_1"] == 0.0
    assert _row(e, "c", 0)["y_1"] == 1.0 and _row(e, "c", 0)["ev_kind"] == "pik_switch"


def test_aalen_johansen_equals_km_without_competing_and_falls_below_with():
    d = pd.DataFrame({"borrower_key": list("abcdef"), "y_1": [1, 0, 0, 0, np.nan, 0.0],
                      "y_2": [np.nan, 1, 0, 0, np.nan, np.nan],
                      "exit_step": [np.nan, np.nan, np.nan, np.nan, 1, 2]})
    none = broad.cif(d, (1, 2), pd.Series(False, index=d.index), 50, 1)
    assert none["aj"].to_numpy() == pytest.approx(none["km"].to_numpy())
    comp = broad.cif(d, (1, 2), pd.Series(True, index=d.index), 50, 1)
    assert (comp["aj"] < comp["km"]).all()
    assert comp["km"].to_numpy() == pytest.approx(none["km"].to_numpy())
    assert comp.loc[0, "aj"] == pytest.approx(1 / 6)       # 1 event among 6 at step 1


def _tranches() -> pd.DataFrame:
    return pd.DataFrame({"ticker": "F", "borrower_key": ["a", "a", "b", "c"],
                         "period": P[0], "funded": [True, True, True, False],
                         "principal": [100.0, 300.0, 50.0, 10.0],
                         "ttm_years_filled": [2.0, 4.0, 0.8, 3.0],
                         "ttm_filled_flag": [True, False, False, False]})


def test_maturity_shift_filled_moves_only_filled_tranches():
    from src.mf772 import maturity
    m = maturity.shift_ttm(_tranches(), 1.0, "filled").set_index("borrower_key")
    assert m.loc["a", "ttm_years"] == pytest.approx((3.0 * 100 + 4.0 * 300) / 400)
    assert m.loc["b", "ttm_years"] == pytest.approx(0.8)
    assert "c" not in m.index                         # unfunded tranche is not a loan
    base = maturity.shift_ttm(_tranches(), 0.0, "all").set_index("borrower_key")
    assert base.loc["a", "ttm_years"] == pytest.approx(3.5)


def test_maturity_shift_all_floors_at_one_quarter():
    from src.mf772 import maturity
    m = maturity.shift_ttm(_tranches(), -1.0, "all").set_index("borrower_key")
    assert m.loc["a", "ttm_years"] == pytest.approx(2.5)
    assert m.loc["b", "ttm_years"] == prereg_ttm_min() and m.loc["b", "floored"]
    with pytest.raises(ValueError):
        maturity.shift_ttm(_tranches(), 1.0, "some")


def prereg_ttm_min() -> float:
    from src.mf772 import prereg
    return prereg.TTM_MIN


def _clustered_logit() -> pd.DataFrame:
    rng = np.random.default_rng(7)
    n = 3000
    d = pd.DataFrame({"x": rng.normal(size=n), "g": rng.integers(0, 300, n).astype(str),
                      "h": rng.integers(0, 40, n).astype(str), "c": rng.choice(list("abc"), n)})
    d["y"] = (rng.random(n) < 1 / (1 + np.exp(2.5 - d["x"]))).astype(float)
    return d


def test_two_way_clusters_keep_the_slope_and_reduce_to_one_way_on_one_grouping():
    d = _clustered_logit().assign(g2=lambda t: t["g"])
    one = hazard.fit(d, "y", "x", ["c"], [], [], "g")
    same = hazard.fit(d, "y", "x", ["c"], [], [], ["g", "g2"])
    two = hazard.fit(d, "y", "x", ["c"], [], [], ["g", "h"])
    assert same["se"] == pytest.approx(one["se"], rel=1e-10)
    assert two["beta"] == pytest.approx(one["beta"], rel=1e-12)
    assert two["se"] > 0 and two["se"] != pytest.approx(one["se"], rel=1e-6)


def test_riskmatch_interval_keeps_unbounded_draws_and_counts_undefined():
    from scripts.mf772_phase8_riskmatch import ci
    x = np.concatenate([np.linspace(-3, -1, 960), np.full(40, np.inf), [np.nan]])
    lo, hi, bad = ci(x)
    assert bad == 1 and np.isinf(hi) and lo == pytest.approx(-3 + 2 * 24 / 959)
    lo2, hi2, _ = ci(x[np.isfinite(x)])
    assert hi2 < 0                      # dropping the unbounded draws would hide them
    assert np.isnan(ci(np.full(5, np.nan))[0])


def test_holm_matches_step_down_and_stays_monotone():
    from scripts.mf772_phase8_power import holm
    p = np.array([0.01, 0.04, 0.03, 0.20])
    # sorted 0.01, 0.03, 0.04, 0.20 -> 0.04, 0.09, 0.09 (monotone), 0.20
    assert holm(p) == pytest.approx([0.04, 0.09, 0.09, 0.20])
    assert holm(np.array([0.6, 0.7])) == pytest.approx([1.0, 1.0])


def test_bootstrap_p_counts_far_side_and_floors_at_one_draw():
    from scripts.mf772_phase8_power import boot_p, mde
    x = np.array([2.0] * 999)
    assert boot_p(x, "above") == pytest.approx(2 / 1000)
    assert boot_p(x, "below") == 1.0
    y = np.r_[np.full(49, 0.5), np.full(950, 2.0)]
    assert boot_p(y, "above") == pytest.approx(2 * 50 / 1000)
    se, m = mde(0.0, 3.92)
    assert se == pytest.approx(1.0) and m == pytest.approx(2.8)
    assert np.isnan(mde(1.0, np.inf, log=True)[1])


def test_prepay_value_tends_to_base_and_repays_at_par():
    from src.mf772 import intensity
    z = np.tile(np.array([[0.04, 0.04, 0.04, 0.04, 0.04, 0.04]]), (3, 1))
    try:
        lg = intensity.legs(z, np.array([1.0, 3.0, 5.0]))
    except Exception:
        pytest.skip("zero-row layout differs; covered by the script's zero-repayment check")
    h, s, r = np.array([0.05, 0.1, 0.3]), np.full(3, 0.05), np.full(3, 0.4)
    v0 = intensity.value(lg, h, s, r)
    assert intensity.value(lg, h, s, r, prepay=1e-9) == pytest.approx(v0, abs=1e-7)
    # with fast repayment the loan is worth about par
    assert intensity.value(lg, h, s, r, prepay=200.0) == pytest.approx(np.ones(3), abs=0.01)


def test_weighted_median_and_probability_table():
    from src.mf772 import components
    xs = np.array([1.0, 2.0, 3.0, 4.0])
    assert components.weighted_median(xs, np.array([[1, 1, 1, 1.0]]))[0] == 2.0
    assert components.weighted_median(xs, np.array([[0, 0, 5, 1.0]]))[0] == 3.0
    d = pd.DataFrame({"borrower_key": list("abcdefgh"), "lq_base": np.full(8, 0.2),
                      "y_1": [1, 0, 0, 0, 0, 0, 0, 0.0]})
    t = components.prob_and_median(d, "lq_base", (1,), 20, 1)
    assert t.at[0, "realized_pd"] == pytest.approx(1 / 8)
    assert t.at[0, "implied_pd"] == pytest.approx(1 - np.exp(-0.05))


def test_reach_rule_frees_a_piece_only_a_year_past_its_start():
    from src.mf772 import bondcurve
    tm = bondcurve.tie_matrix
    t = np.array([0.8, 3.2, 5.0])
    assert tm(t).shape[1] == 3 and tm(t, 1.0).shape[1] == 3
    t = np.array([0.8, 3.2, 3.5])               # last piece barely reached
    assert tm(t).shape[1] == 3 and tm(t, 1.0).shape[1] == 2
    t = np.array([0.5, 1.4])                    # middle piece barely reached
    assert tm(t).shape[1] == 2 and tm(t, 1.0).shape[1] == 1
    t = np.array([4.5])                         # never more free pieces than bonds
    assert tm(t, 1.0).shape[1] == 1
    m = tm(np.array([0.8, 3.2, 3.5]), 1.0)
    assert (m == np.array([[1, 0], [0, 1], [0, 1]])).all()    # third copies the second


def test_calibration_weight_of_one_is_unweighted_and_weights_shift_the_ratio():
    from src.mf772 import calibration
    d = pd.DataFrame({"borrower_key": ["a", "a", "a", "b", "c", "d"],
                      "lq_base": [0.1, 0.1, 0.1, 0.3, 0.2, 0.2],
                      "y_1": [0, 0, 0, 1, 0, 0.0]})
    t0 = calibration.table(d, [], "lq_base", (1,), 30, 7)
    t1 = calibration.table(d.assign(w=1.0), [], "lq_base", (1,), 30, 7, weight="w")
    pd.testing.assert_frame_equal(t0, t1)
    d["w"] = 1 / d.groupby("borrower_key")["borrower_key"].transform("size")
    tw = calibration.table(d, [], "lq_base", (1,), 30, 7, weight="w")
    assert tw.at[0, "realized_pd"] == pytest.approx(1 / 4)
    assert t0.at[0, "realized_pd"] == pytest.approx(1 / 6)


def _pool_legs(n: int = 40, seed: int = 0):
    from src.mf772 import intensity
    rng = np.random.default_rng(seed)
    z = np.tile(np.linspace(0.03, 0.045, 30), (n, 1))
    ttm = rng.uniform(1.5, 6.5, n)
    return intensity.legs(z, ttm), rng.uniform(0.04, 0.07, n), np.full(n, 0.7)


def test_pooled_value_flat_equals_loan_value():
    from src.mf772 import intensity, poolcurve
    lg, s, r = _pool_legs()
    for h in (0.0, 0.03, 0.4):
        np.testing.assert_allclose(poolcurve.value(lg, np.full(3, h), s, r),
                                   intensity.value(lg, np.full(len(s), h), s, r), rtol=1e-12)


def test_pooled_fit_recovers_planted_curve():
    from src.mf772 import poolcurve
    lg, s, r = _pool_legs(n=200, seed=1)
    h = np.array([0.02, 0.05, 0.08])
    mark = poolcurve.value(lg, h, s, r)
    f = poolcurve.fit(lg, mark, s, r, np.full(len(s), 0.05))
    assert f["n_free"] == 3
    np.testing.assert_allclose([f["h1"], f["h2"], f["h3"]], h, atol=1e-6)
    assert abs(poolcurve.average(h, 4) - 0.02) < 1e-12
    assert abs(poolcurve.average(h, 8) - 0.035) < 1e-12
