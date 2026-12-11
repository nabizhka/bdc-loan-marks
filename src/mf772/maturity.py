"""Phase 8 section 3: a loan's maturity rebuilt from its tranches with a shift.

The database's loan maturity is the principal-weighted mean of its funded tranches'
`ttm_years_filled` (src/mf772db/loans.py). shift_ttm() moves either the filled tranches only
(the rule as written) or every tranche by `shift` years, rebuilds that mean, and floors it at
one quarter. Rules: preregistration.md, Phase 8 section 3 and its 2026-11-26 change-log entry.
"""
from __future__ import annotations

import pandas as pd

from . import prereg

KEY = ["ticker", "borrower_key", "period"]


def shift_ttm(pos: pd.DataFrame, shift: float, which: str) -> pd.DataFrame:
    """pos: loan_position rows. Returns KEY, ttm_years (shifted, floored), floored (bool)."""
    if which not in prereg.MAT_SHIFT_WHICH:
        raise ValueError(f"which must be one of {prereg.MAT_SHIFT_WHICH}")
    t = pos[pos["funded"].astype(bool) & pos["borrower_key"].str.len().gt(0)].copy()
    move = t["ttm_filled_flag"].astype(bool) if which == "filled" else True
    ttm = t["ttm_years_filled"] + shift * move
    has = t["ttm_years_filled"].notna()
    t["w_ttm"] = (ttm * t["principal"]).where(has)
    t["w_has"] = t["principal"].where(has, 0)
    g = t.groupby(KEY, sort=False)[["w_ttm", "w_has"]].sum(min_count=1)
    ttm = g["w_ttm"] / g["w_has"].where(g["w_has"] > 0)
    out = pd.DataFrame({"ttm_years": ttm.clip(lower=prereg.TTM_MIN),
                        "floored": ttm < prereg.TTM_MIN}).reset_index()
    return out
