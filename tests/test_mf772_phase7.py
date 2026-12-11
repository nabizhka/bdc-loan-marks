"""Phase 7a bank-shock builders on hand-made inputs."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.mf772 import bankshock as bs  # noqa: E402


def test_daily_returns_compound_to_friday_weeks() -> None:
    md = pd.DataFrame({"date": pd.to_datetime(["2024-06-10", "2024-06-14", "2024-06-17"]),
                       "x": [1.0, 2.0, -1.0]})
    w = bs.weekly_returns(md, ("x",))
    assert list(w["week"]) == list(pd.to_datetime(["2024-06-14", "2024-06-21"]))
    assert np.isclose(w["x"].iloc[0], 1.01 * 1.02 - 1) and np.isclose(w["x"].iloc[1], -0.01)


def test_fund_index_weights_by_last_week_value() -> None:
    wk = pd.to_datetime(["2024-06-07", "2024-06-14"])
    fw = pd.DataFrame({"ticker": ["A", "A", "B", "B"], "week": [wk[0], wk[1]] * 2,
                       "ret_week": [0.0, 0.10, 0.0, -0.10], "mktcap_usd": [3.0, 9.0, 1.0, 9.0]})
    ix = bs.fund_index(fw)
    assert list(ix["week"]) == [wk[1]]                    # the first week has no lagged weight
    assert np.isclose(ix["fund_ret"].iloc[0], (3 * 0.10 + 1 * -0.10) / 4)


def test_shock_is_orthogonal_and_unit_sd() -> None:
    rng = np.random.default_rng(0)
    Z = pd.DataFrame(rng.normal(size=(200, 3)), columns=["a", "b", "c"])
    y = pd.Series(Z @ [0.5, 1.0, -0.3] + rng.normal(size=200))
    s, _ = bs.orthogonal_shock(y, Z)
    assert np.isclose(s.std(ddof=1), 1.0)
    assert np.allclose(Z.to_numpy().T @ s.to_numpy(), 0.0, atol=1e-8)


def test_design_interaction_lines_up_by_week() -> None:
    rng = np.random.default_rng(1)
    rows = [(b, w) for b in range(6) for w in range(8)]
    d = pd.DataFrame(rows, columns=["permno", "week"])
    s = pd.Series(rng.normal(size=8))
    d["s"] = s[d["week"]].to_numpy()
    d["e"] = rng.normal(size=len(d))
    d["log_mc_lag"] = rng.normal(size=len(d))
    d["r"] = 0.7 * d["s"] * d["e"] + 0.2 * d["e"] + rng.normal(scale=1e-3, size=len(d))
    z = bs.design(d, "r")
    b, *_ = np.linalg.lstsq(z["X"], z["y"], rcond=None)
    assert abs(b[0] - 0.7) < 0.01 and z["df_absorbed"] == 6 + 8 - 1


def _loans() -> pd.DataFrame:
    rows = [  # (fund, manager, traded, borrower, mark)
        ("NT1", "M1", False, "b1", 0.98), ("L1", "M1", True, "b1", 0.96),   # same manager
        ("L2", "M2", True, "b1", 0.80),                                       # other manager
        ("NT1", "M1", False, "b2", 0.99), ("L1", "M1", True, "b2", 0.99),   # same manager only
    ]
    d = pd.DataFrame(rows, columns=["ticker", "manager", "traded", "borrower_key", "mark"])
    d["period"], d["principal"], d["non_accrual"] = "2024-06-30", 1.0, False
    d["lien_main"], d["tranches"] = "first lien", 1
    return d


def test_across_keeps_only_listed_funds_of_other_managers() -> None:
    from src.mf772 import crossmarks as cm
    a = cm.across(cm.sample(_loans()))
    assert sorted(a["ticker"]) == ["L2", "NT1"]           # b1 only; L1 is NT1's own manager
    w = cm.within(cm.sample(_loans()))
    assert sorted(set(w["cell"].str.split("|").str[1])) == ["b1", "b2"]


def test_stress_flag_leaves_the_fund_out() -> None:
    from src.mf772 import crossmarks as cm
    d = cm.sample(_loans())
    b1 = d[d["borrower_key"] == "b1"].set_index("ticker")
    assert np.isclose(b1.loc["L2", "others_mean"], 97.0)  # (98 + 96) / 2
    assert b1.loc["L2", "stress"] == 0.0
    assert np.isclose(b1.loc["NT1", "others_mean"], 88.0) # (96 + 80) / 2, not counting 98
    assert b1.loc["NT1", "stress"] == 1.0
