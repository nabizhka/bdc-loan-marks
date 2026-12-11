"""Bond ratio intervals that carry the realized-default model's own uncertainty (Phase 4).

The first run held the all-firm hazard fixed and resampled only bond issuers. Here one draw of
firm weights w (multinomial over every CRSP firm in the hazard panel) moves both parts at once:
  - the hazard coefficients, by a one-step Newton update from the full fit,
    beta* = beta + H^-1 sum_i (w_i - 1) s_i, per lag, with firm score sums s_i and Hessian H;
  - the bond ratio sums, weighting each issuer-month by its firm's w.
Bond issuers are CRSP permnos, so this is one firm-cluster bootstrap. Winsor bounds stay fixed.
`exact_check` compares the one-step draws with full refits on the same weights.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy import sparse

from src.mf772 import firmhazard, prereg


@dataclass
class Influence:
    firms: pd.Index                      # permno order of the weight vector
    params: dict[int, pd.Series]
    score: dict[int, np.ndarray]         # firms x k, summed score per firm
    hinv: dict[int, np.ndarray]          # k x k


def influence(d: pd.DataFrame, bounds: dict, params: dict[int, pd.Series]) -> Influence:
    firms = pd.Index(np.sort(d["permno"].unique()))
    score, hinv = {}, {}
    for j, b in params.items():
        s = d[d[f"y_{j}"].notna()]
        x = firmhazard.design(s, bounds).to_numpy(float)
        y = s[f"y_{j}"].to_numpy(float)
        p = 1 / (1 + np.exp(-x @ b.to_numpy(float)))
        g = firms.get_indexer(s["permno"])
        m = sparse.csr_matrix((np.ones(len(g)), (g, np.arange(len(g)))), shape=(len(firms), len(g)))
        score[j] = np.asarray(m @ (x * (y - p)[:, None]))
        hinv[j] = np.linalg.inv((x * (p * (1 - p))[:, None]).T @ x)
    return Influence(firms, params, score, hinv)


def draw_params(inf: Influence, w: np.ndarray) -> dict[int, pd.Series]:
    return {j: b + inf.hinv[j] @ (inf.score[j].T @ (w - 1.0)) for j, b in inf.params.items()}


def weights(n: int, reps: int, seed: int) -> np.ndarray:
    rng = np.random.Generator(np.random.PCG64(seed))
    return rng.multinomial(n, np.full(n, 1 / n), size=reps).astype(float)


def ratio_draws(bond: pd.DataFrame, x: pd.DataFrame, inf: Influence, by: list[str],
                w: np.ndarray, horizons: tuple[int, ...] = prereg.BOND_HORIZONS_Y
                ) -> tuple[pd.DataFrame, dict[str, np.ndarray]]:
    """bond: issuer-months with permno, lq_{t}y, lp_{t}y and the `by` columns; x: their design
    rows (same index). Returns the point table and draws {"{t}y": reps x cells}."""
    cell = (bond[by].astype(str).agg(" | ".join, axis=1) if by
            else pd.Series("all", index=bond.index))
    cells = pd.Index(sorted(cell.unique()))
    c = cells.get_indexer(cell)
    onehot = sparse.csr_matrix((np.ones(len(c)), (np.arange(len(c)), c)),
                               shape=(len(c), len(cells)))
    g = inf.firms.get_indexer(bond["permno"])
    if (g < 0).any():
        raise ValueError("bond issuer-months whose firm is not in the hazard panel")
    draws = {f"{t}y": np.empty((len(w), len(cells))) for t in horizons}
    for r in range(len(w)):
        lp = firmhazard.lambda_p(x, draw_params(inf, w[r]), horizons)
        wr = w[r][g]
        for t in horizons:
            q = onehot.T @ (wr * bond[f"lq_{t}y"].to_numpy(float))
            p = onehot.T @ (wr * lp[f"lp_{t}y"].to_numpy(float))
            with np.errstate(divide="ignore", invalid="ignore"):
                draws[f"{t}y"][r] = q / p
    rows = []
    for i, name in enumerate(cells):
        s = bond[c == i]
        for t in horizons:
            dk = draws[f"{t}y"][:, i]
            dk = dk[np.isfinite(dk)]
            lo, hi = np.quantile(dk, [0.025, 0.975], method="inverted_cdf")
            rows.append({"cell": name, "horizon": f"{t}y", "rows": len(s),
                         "clusters": s["permno"].nunique(), "mean_lq": s[f"lq_{t}y"].mean(),
                         "mean_lp": s[f"lp_{t}y"].mean(),
                         "ratio": s[f"lq_{t}y"].sum() / s[f"lp_{t}y"].sum(),
                         "ratio_lo95": lo, "ratio_hi95": hi})
    out = pd.DataFrame(rows)
    if by:
        parts = out["cell"].str.split(" | ", regex=False, expand=True)
        for j, name in enumerate(by):
            out.insert(j, name, parts[j])
        out = out.drop(columns="cell")
    return out, draws


def exact_check(d: pd.DataFrame, bounds: dict, inf: Influence, bond: pd.DataFrame,
                x: pd.DataFrame, w: np.ndarray, horizon: int = 5) -> pd.DataFrame:
    """Pooled ratio at `horizon` under the one-step and the full refit, on the same weights."""
    g = inf.firms.get_indexer(d["permno"])
    gb = inf.firms.get_indexer(bond["permno"])
    lq = bond[f"lq_{horizon}y"].to_numpy(float)
    rows = []
    for r in range(len(w)):
        rep = np.repeat(np.arange(len(d)), w[r][g].astype(int))
        params, _ = firmhazard.fit_lags(d.iloc[rep], bounds)
        wb = w[r][gb]
        out = {"draw": r}
        for label, p in (("one_step", draw_params(inf, w[r])), ("exact", params)):
            lp = firmhazard.lambda_p(x, p, (horizon,))[f"lp_{horizon}y"].to_numpy(float)
            out[label] = float((wb * lq).sum() / (wb * lp).sum())
        rows.append(out)
    return pd.DataFrame(rows)
