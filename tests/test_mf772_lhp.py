"""Known-answer checks of the large-pool tranche model (Phase 8 section 12)."""
from __future__ import annotations

import numpy as np

from src.mf772 import lhp, prereg


def test_whole_pool_is_expected_loss() -> None:
    for rho in (0.0, 0.1, 0.3, 0.6):
        assert np.isclose(lhp.tranche_el(0.0, 1.0, 0.2, rho, 0.4), 0.2 * 0.4, rtol=1e-6)


def test_zero_correlation_is_deterministic() -> None:
    # loss is lgd * p = 0.12 for sure: a 0.10 attachment loses (0.12 - 0.10) / 0.90
    assert np.isclose(lhp.tranche_el(0.10, 1.0, 0.3, 0.0, 0.4), 0.02 / 0.90)
    assert lhp.tranche_el(0.20, 1.0, 0.3, 0.0, 0.4) == 0.0


def test_quadrature_matches_closed_form() -> None:
    for a, d, p, rho in ((0.0, 0.03, 0.05, 0.2), (0.03, 0.07, 0.05, 0.2),
                         (0.45, 1.0, 0.5, 0.3), (0.3, 1.0, 0.4, 0.1)):
        assert np.isclose(lhp.tranche_el(a, d, p, rho, 0.4),
                          lhp.tranche_el_closed(a, d, p, rho, 0.4), rtol=1e-4, atol=1e-8)


def test_senior_loss_rises_with_correlation() -> None:
    el = [lhp.tranche_el(0.3, 1.0, 0.4, r, 0.5) for r in (0.05, 0.1, 0.2, 0.3, 0.5)]
    assert all(np.diff(el) > 0)


def test_finite_pool_simulation_agrees() -> None:
    p, rho, lgd, a = 0.45, 0.2, 0.45, 0.10
    loss = lhp.simulate_pool(prereg.LHP_SIM_NAMES, p, rho, lgd, prereg.LHP_SIM_REPS,
                             prereg.SEED_LHP)
    tr = np.clip(loss - a, 0, 1 - a) / (1 - a)
    se = tr.std(ddof=1) / np.sqrt(len(tr))
    assert abs(tr.mean() - lhp.tranche_el(a, 1.0, p, rho, lgd)) < 4 * se + 1e-3


def test_implied_corr_recovers_planted() -> None:
    p, lgd, a, t = 0.45, 0.45, 0.10, 5.0
    target = lhp.loss_rate(lhp.tranche_el(a, 1.0, p, 0.25, lgd), t)
    roots = lhp.implied_corr(target, a, p, lgd, t)
    assert len(roots) == 1 and abs(roots[0] - 0.25) < 1e-5


def test_implied_lgd_recovers_planted_and_bound() -> None:
    p, rho, a, t = 0.57, 0.2, 0.46, 5.0
    target = lhp.loss_rate(lhp.tranche_el(a, 1.0, p, rho, 0.7), t)
    assert abs(lhp.implied_lgd(target, a, p, rho, t) - 0.7) < 1e-6
    # loss given default below the attachment can never reach the tranche
    assert lhp.tranche_el(a, 1.0, p, rho, a - 0.01) == 0.0
