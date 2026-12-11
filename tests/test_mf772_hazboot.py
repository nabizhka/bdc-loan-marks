"""One-step firm-cluster bootstrap of the hazard logits tracks the exact refit."""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.mf772 import firmhazard, hazboot, prereg


def _panel(seed: int = 0, firms: int = 400, months: int = 40) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    n = firms * months
    d = pd.DataFrame({"permno": np.repeat(np.arange(firms), months)})
    for c in prereg.LP_COVARIATES:
        d[c] = rng.normal(size=firms)[d["permno"]] + rng.normal(size=n)
    eta = -4 + 0.8 * d[prereg.LP_COVARIATES[0]] - 0.5 * d[prereg.LP_COVARIATES[1]]
    for j in prereg.LP_LAGS:
        d[f"y_{j}"] = (rng.random(n) < 1 / (1 + np.exp(-(eta - 0.01 * j)))).astype(float)
    return d


def test_one_step_matches_exact_refit() -> None:
    d = _panel()
    bounds = {c: (-np.inf, np.inf) for c in prereg.LP_COVARIATES}
    params, _ = firmhazard.fit_lags(d, bounds)
    inf = hazboot.influence(d, bounds, params)
    w = hazboot.weights(len(inf.firms), 8, seed=1)
    g = inf.firms.get_indexer(d["permno"])
    for r in range(len(w)):
        exact, _ = firmhazard.fit_lags(d.iloc[np.repeat(np.arange(len(d)), w[r][g].astype(int))],
                                       bounds)
        step = hazboot.draw_params(inf, w[r])
        for j in params:
            move = (exact[j] - params[j]).abs().max()
            assert (step[j] - exact[j]).abs().max() < 0.25 * move + 1e-3


def test_unit_weights_give_the_point_estimate() -> None:
    d = _panel(1, firms=100, months=20)
    bounds = {c: (-np.inf, np.inf) for c in prereg.LP_COVARIATES}
    params, _ = firmhazard.fit_lags(d, bounds)
    inf = hazboot.influence(d, bounds, params)
    step = hazboot.draw_params(inf, np.ones(len(inf.firms)))
    for j in params:
        assert np.allclose(step[j], params[j])
