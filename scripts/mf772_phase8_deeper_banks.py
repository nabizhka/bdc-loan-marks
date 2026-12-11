"""Phase 8 section 10, bank side: the raw fund shock with exposure-scaled index controls, and the
orthogonal shock fitted on an expanding window.

    python scripts/mf772_phase8_deeper_banks.py

Rules: preregistration.md, Phase 8 section 10 and its change-log entry of 2026-11-26 ("deeper
checks"), item (4). Robustness only; the Phase 7 verdicts stand. Writes aggregates to
outputs/survival-corps/phase8/:
  deeper_banks.csv          base and the two variants, returns and CDS
  deeper_banks_summary.json
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ANALYSIS = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ANALYSIS))
from scripts import mf772_phase7_banks as ph7  # noqa: E402
from src.mf772 import absorb, prereg  # noqa: E402
from src.mf772 import bankshock as bs  # noqa: E402
from src.mf772db.io import PANELS  # noqa: E402

OUT = ANALYSIS / "outputs" / "survival-corps" / "phase8"
ORTHO = list(prereg.H6_ORTHO)
MIN_WEEKS = 52


def expanding_shock(y: pd.Series, Z: pd.DataFrame) -> pd.Series:
    """Week t's residual from a fit on all weeks up to and including t, over the SD of that
    fit's residuals; weeks before the MIN_WEEKS-th usable one are missing."""
    ok = (y.notna() & Z.notna().all(axis=1)).to_numpy()
    idx = np.flatnonzero(ok)
    A = np.column_stack([np.ones(ok.sum()), Z[ok].to_numpy(float)])
    yy = y[ok].to_numpy(float)
    out = pd.Series(np.nan, index=y.index)
    for i in range(MIN_WEEKS - 1, len(idx)):
        b, *_ = np.linalg.lstsq(A[: i + 1], yy[: i + 1], rcond=None)
        e = yy[: i + 1] - A[: i + 1] @ b
        out.iloc[idx[i]] = e[-1] / e.std(ddof=1)
    return out


def shocks() -> tuple[pd.DataFrame, pd.DataFrame]:
    bw = pd.read_parquet(PANELS / "bank_week.parquet")
    fw = pd.read_parquet(PANELS / "fund_week.parquet",
                         columns=["ticker", "week", "ret_week", "mktcap_usd"])
    md = pd.read_parquet(PANELS / "market_daily.parquet")
    wk = bs.weekly_returns(md, tuple(ORTHO)).merge(bs.fund_index(fw), on="week", how="inner")
    wk = wk.sort_values("week").reset_index(drop=True)
    sh = pd.DataFrame({"week": wk["week"]})
    sh["s"] = bs.orthogonal_shock(wk["fund_ret"], wk[ORTHO])[0]
    sh["s_raw"] = wk["fund_ret"] / wk["fund_ret"].std(ddof=1)
    sh["s_expanding"] = expanding_shock(wk["fund_ret"], wk[ORTHO])
    for c in ORTHO:
        sh[c] = wk[c]
    return bw, sh


def design(d: pd.DataFrame, y: str, s: str, e_controls: tuple[str, ...] = ()) -> dict:
    """bs.design with exposure-times-index controls added (not multiplied by the shock)."""
    cols = [y, s, "e", "log_mc_lag", *e_controls]
    x = d.dropna(subset=cols)
    X = np.column_stack([x[s] * x["e"], x["e"], x[s] * x["log_mc_lag"],
                         *[x["e"] * x[c] for c in e_controls]])
    yy = x[y].to_numpy(float)
    bank, week = x["permno"].to_numpy(), x["week"].to_numpy()
    Z = absorb.demean(np.column_stack([yy, X]), bank, week)
    return {"y": Z[:, 0], "X": Z[:, 1:], "groups": week, "bank": bank,
            "df_absorbed": absorb.n_effects(bank, week), "n": len(x),
            "banks": int(x["permno"].nunique()), "weeks": int(x["week"].nunique())}


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    bw, sh = shocks()
    d = bs.panel(bw, sh)
    rows = []
    for y, sign in (("r", 1), ("dcds", -1)):
        specs = [("base (Phase 7)", "s", ()),
                 ("raw fund return, exposure x index controls", "s_raw", tuple(ORTHO)),
                 ("orthogonal shock on an expanding window", "s_expanding", ())]
        for label, s, ctrl in specs:
            z = design(d, y, s, ctrl)
            r = ph7.row(label, y, z, sign, False)
            rows.append(r | {"role": "base" if label.startswith("base") else "robustness",
                             "supported": bool(r["lo"] > 0) if sign > 0 else bool(r["hi"] < 0)})
            print(f"{y} {label}: {r['coef']:.4g} [{r['lo']:.4g}, {r['hi']:.4g}] n={r['n']}",
                  flush=True)
    out = pd.DataFrame(rows)
    saved = json.loads((ANALYSIS / "outputs" / "survival-corps" / "phase7" /
                        "banks_summary.json").read_text())
    for y, key in (("r", "returns_base"), ("dcds", "cds_base")):
        got = float(out.loc[(out["outcome"] == y) & (out["role"] == "base"), "coef"].iloc[0])
        if not np.isclose(got, saved[key]["coef"], rtol=1e-9):
            raise ValueError(f"{y}: base row differs from Phase 7")
    out.to_csv(OUT / "deeper_banks.csv", **ph7.FMT)
    corr = float(sh[["s", "s_expanding"]].dropna().corr().iloc[0, 1])
    summary = {"corr_full_vs_expanding_shock": corr,
               "expanding_weeks": int(sh["s_expanding"].notna().sum()),
               "rows": out[["outcome", "spec", "coef", "lo", "hi", "p", "n", "supported"]]
               .to_dict("records")}
    (OUT / "deeper_banks_summary.json").write_text(json.dumps(summary, indent=2, default=float)
                                                   + "\n")
    print(json.dumps(summary, indent=2, default=float))


if __name__ == "__main__":
    main()
