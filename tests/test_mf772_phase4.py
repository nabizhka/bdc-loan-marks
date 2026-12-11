"""Phase 4: bond pricing identities, the piece-tying rule, curve and hazard recovery."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.mf772 import bondcurve, calibration, firmhazard  # noqa: E402
from src.mf772.curves import TENORS  # noqa: E402


def _z(n: int, level: float = 0.03) -> np.ndarray:
    return np.full((n, len(TENORS)), level)


def test_riskless_price_and_accrued() -> None:
    ttm, cpn = np.array([2.25, 5.0]), np.array([0.05, 0.04])
    g = bondcurve.group(_z(2), ttm, cpn)
    v, _ = bondcurve.value_jac(g, np.zeros(3), 0.4)
    for i in range(2):
        t = ttm[i] - 0.5 * np.arange(int(np.ceil(ttm[i] / 0.5)))[::-1]
        want = (cpn[i] / 2 * np.exp(-0.03 * t)).sum() + np.exp(-0.03 * ttm[i])
        assert abs(v[i] - want) < 1e-12
    acc = bondcurve.accrued(ttm, cpn)
    assert abs(acc[0] - 0.05 / 2 * 0.5) < 1e-12 and abs(acc[1]) < 1e-12


def test_jacobian_matches_finite_difference() -> None:
    g = bondcurve.group(_z(4), np.array([0.8, 2.5, 6.0, 12.0]), np.full(4, 0.05))
    h = np.array([0.02, 0.03, 0.05])
    _, jac = bondcurve.value_jac(g, h, 0.4)
    eps = 1e-7
    for p in range(3):
        dh = np.zeros(3)
        dh[p] = eps
        num = (bondcurve.value_jac(g, h + dh, 0.4)[0] - bondcurve.value_jac(g, h - dh, 0.4)[0])
        assert np.allclose(jac[:, p], num / (2 * eps), atol=1e-7)


def test_tie_rule() -> None:
    assert bondcurve.tie_matrix(np.array([0.7, 0.9])).shape[1] == 1
    assert bondcurve.tie_matrix(np.array([0.7, 2.0, 2.9])).shape[1] == 2
    assert bondcurve.tie_matrix(np.array([10.0])).shape[1] == 1
    m = bondcurve.tie_matrix(np.array([0.7, 8.0]))
    assert m.shape[1] == 2 and m[2, 1] == 1.0 and m[1, 1] == 1.0


def test_curve_recovers_planted_pieces() -> None:
    h = np.array([0.01, 0.02, 0.04])
    ttm = np.array([0.7, 1.5, 2.5, 4.0, 7.0, 10.0])
    g = bondcurve.group(_z(6), ttm, np.full(6, 0.045))
    dirty = bondcurve.value_jac(g, h, 0.4)[0]
    f = bondcurve.fit(g, dirty, 0.4, np.full(6, 0.02))
    assert np.allclose([f["h1"], f["h2"], f["h3"]], h, atol=1e-7)
    assert abs(f["lq_5y"] - (0.01 + 2 * 0.02 + 2 * 0.04) / 5) < 1e-7


def test_hazard_term_structure_constant_covariate() -> None:
    rng = np.random.Generator(np.random.PCG64(7))
    firms, months = 6000, 80
    x0 = rng.normal(0, 1, firms)
    p = 1 / (1 + np.exp(-(-5.0 + 0.7 * x0)))
    dead = rng.random((firms, months)) < p[:, None]
    first = np.where(dead.any(axis=1), dead.argmax(axis=1), months - 1)
    fi, ti = np.nonzero(np.arange(months)[None, :] <= first[:, None])
    start = pd.Period("2012-01", "M")
    m = pd.DataFrame({"permno": fi, "ret_12m": x0[fi],
                      "month_end": pd.PeriodIndex([start + int(k) for k in ti]).to_timestamp("M"),
                      "vol_12m": rng.normal(0, 1, len(fi)),
                      "log_rel_size": rng.normal(0, 1, len(fi)),
                      "price": np.exp(rng.normal(0, 1, len(fi))),
                      "evt": dead.any(axis=1)[fi] & (ti == first[fi]),
                      "spac_name": False, "young_at_delist": False})
    d = firmhazard.panel(m, "evt")
    bounds = firmhazard.winsor_bounds(d)
    params, _ = firmhazard.fit_lags(d, bounds, lags=(1, 12, 24))
    grid = pd.DataFrame({"ret_12m": [0.0], "vol_12m": 0.0, "log_rel_size": 0.0,
                         "log_price_cap": 0.0})
    got = firmhazard.lambda_p(firmhazard.design(grid, bounds), params, horizons_y=(1,))
    true = -12 * np.log1p(-1 / (1 + np.exp(5.0)))
    assert abs(got["lp_1y"].iloc[0] / true - 1) < 0.2


def test_model_ratio_table_pooled() -> None:
    d = pd.DataFrame({"permno": [1, 1, 2, 3], "lq_1y": [0.02, 0.04, 0.03, 0.01],
                      "lp_1y": [0.01, 0.01, 0.01, 0.01]})
    t, draws = calibration.model_ratio_table(d, [], {"1y": ("lq_1y", "lp_1y")}, 200, 1, "permno")
    assert abs(t["ratio"].iloc[0] - 2.5) < 1e-12 and draws["1y"].shape == (200, 1)
