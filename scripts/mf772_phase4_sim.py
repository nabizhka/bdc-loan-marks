"""Phase 4 simulation checks: the bond curve and the realized-hazard model recover planted
answers, before either touches real bonds or defaults.

    python scripts/mf772_phase4_sim.py

Writes outputs/survival-corps/phase4/sim_checks.csv and sim_summary.json (synthetic only).
Exits 1 if any check fails.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ANALYSIS = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ANALYSIS))
from src.mf772 import bondcurve, firmhazard, prereg  # noqa: E402
from src.mf772.curves import zero_rows  # noqa: E402
from src.mf772db.io import PANELS  # noqa: E402

OUT = ANALYSIS / "outputs" / "survival-corps" / "phase4"
SHAPES = {"flat 1%": (0.01, 0.01, 0.01), "rising": (0.004, 0.012, 0.03),
          "falling (distress)": (0.25, 0.12, 0.07)}
NOISE_PTS = (0.03, 0.10)    # clean-price noise, points per 100 of face
DATE = "2019-06-28"


def curve_check(rng: np.random.Generator, issuers: int = 150) -> list[dict]:
    market = pd.read_parquet(PANELS / "market_daily.parquet")
    z1 = zero_rows(market, pd.Series([pd.Timestamp(DATE)]))
    rows = []
    for shape, h in SHAPES.items():
        h = np.array(h)
        for noise in (0.0, *NOISE_PTS):
            for i in range(issuers):
                n = int(rng.integers(3, 15))
                ttm = rng.uniform(0.6, 25.0, n)
                cpn = rng.uniform(0.02, 0.07, n)
                g = bondcurve.group(np.repeat(z1, n, axis=0), ttm, cpn)
                rec = prereg.BOND_RECOVERY_BASE
                dirty = bondcurve.value_jac(g, h, rec)[0] + rng.normal(0, noise / 100, n)
                h0 = np.full(n, h.mean())
                f = bondcurve.fit(g, dirty, rec, h0)
                for t in prereg.BOND_HORIZONS_Y:
                    true = float(bondcurve.overlap(np.array(t, float)) @ h / t)
                    rows.append({"check": "curve", "shape": shape, "noise_pts": noise,
                                 "issuer": i, "horizon_y": t, "true": true,
                                 "got": f[f"lq_{t}y"], "n_bonds": n, "n_free": f["n_free"]})
    return rows


def hazard_check(rng: np.random.Generator, firms: int = 20000, months: int = 96) -> list[dict]:
    a, b, g = -6.0, 0.8, 0.01            # p = sigmoid(a + b x_t), x drifts by g a month
    x0 = rng.normal(0, 1, firms)
    t = np.arange(months)
    x = x0[:, None] + g * t[None, :]
    p = 1 / (1 + np.exp(-(a + b * x)))
    dead = rng.random((firms, months)) < p
    first = np.where(dead.any(axis=1), dead.argmax(axis=1), months - 1)
    defaulted = dead.any(axis=1)
    keep = t[None, :] <= first[:, None]
    fi, ti = np.nonzero(keep)
    start = pd.Period("2012-01", "M")
    m = pd.DataFrame({"permno": fi, "ret_12m": x[fi, ti],
                      "month_end": pd.PeriodIndex([start + int(k) for k in ti]).to_timestamp("M")})
    for c in ("vol_12m", "log_rel_size"):
        m[c] = rng.normal(0, 1, len(m))
    m["price"] = np.exp(rng.normal(0, 1, len(m)))
    m["evt"] = defaulted[fi] & (ti == first[fi])
    m["spac_name"] = False
    m["young_at_delist"] = False
    d = firmhazard.panel(m, "evt")
    bounds = firmhazard.winsor_bounds(d)
    params, _ = firmhazard.fit_lags(d, bounds)
    grid = pd.DataFrame({"ret_12m": np.linspace(-1.2, 1.2, 13), "vol_12m": 0.0,
                         "log_rel_size": 0.0, "log_price_cap": 0.0})
    got = firmhazard.lambda_p(firmhazard.design(grid, bounds), params)
    rows = []
    for t_y in prereg.BOND_HORIZONS_Y:
        j = np.arange(1, 12 * t_y + 1)
        for k, xv in enumerate(grid["ret_12m"]):
            pj = 1 / (1 + np.exp(-(a + b * (xv + g * j))))
            true = -np.log1p(-pj).sum() / t_y
            rows.append({"check": "hazard", "shape": "drifting covariate", "noise_pts": np.nan,
                         "issuer": k, "horizon_y": t_y, "true": true,
                         "got": float(got[f"lp_{t_y}y"].iloc[k]), "n_bonds": np.nan,
                         "n_free": np.nan})
    return rows


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    rng = np.random.Generator(np.random.PCG64(prereg.SEED_BOND_SIM))
    frame = pd.DataFrame(curve_check(rng) + hazard_check(rng))
    frame["abs_error"] = (frame["got"] - frame["true"]).abs()
    frame["rel_error"] = frame["abs_error"] / frame["true"]
    frame.to_csv(OUT / "sim_checks.csv", index=False, float_format="%.10g", lineterminator="\n")
    c = frame[frame["check"] == "curve"]
    exact = c[(c["noise_pts"] == 0) & (c["n_free"] == bondcurve.N_PIECES)]
    noisy = c[c["noise_pts"] > 0]
    # The ratio is a ratio of means, so what matters is the bias of the mean across issuers.
    bias = noisy.groupby(["noise_pts", "shape", "horizon_y"]).agg(
        true=("true", "first"), mean_got=("got", "mean"), median_rel_error=("rel_error", "median"))
    bias["mean_bias_rel"] = bias["mean_got"] / bias["true"] - 1
    bias.reset_index().to_csv(OUT / "sim_curve_bias.csv", index=False, float_format="%.10g",
                              lineterminator="\n")
    hz = frame[frame["check"] == "hazard"]
    long = bias.reset_index()
    long = long[long["horizon_y"] > 1]
    res = {"curve_noiseless_max_abs_error_all_pieces_free": float(exact["abs_error"].max()),
           "curve_noiseless_cases_with_tied_pieces": int((c["noise_pts"] == 0).sum()
                                                         - len(exact)),
           "curve_max_abs_mean_bias_3y_5y": float(long["mean_bias_rel"].abs().max()),
           "curve_mean_bias_1y": {f"{n} pts, {s}": float(v) for (n, s, t), v in
                                  bias["mean_bias_rel"].items() if t == 1},
           "hazard_max_rel_error": float(hz["rel_error"].max()),
           "hazard_median_rel_error": float(hz["rel_error"].median())}
    checks = {"curve_exact": res["curve_noiseless_max_abs_error_all_pieces_free"] < 1e-6,
              "curve_mean_3y_5y": res["curve_max_abs_mean_bias_3y_5y"] < 0.05,
              "hazard": res["hazard_max_rel_error"] < 0.15}
    res["checks"] = checks
    res["pass"] = all(checks.values())
    (OUT / "sim_summary.json").write_text(json.dumps(res, indent=2) + "\n")
    print(json.dumps(res, indent=2))
    sys.exit(0 if res["pass"] else 1)


if __name__ == "__main__":
    main()
