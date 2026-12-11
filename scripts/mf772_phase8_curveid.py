"""Phase 8 section 7: identifying the last piece of a curve.

    python scripts/mf772_phase8_curveid.py

A curve piece is free only if a bond reaches prereg.CURVE_ID_REACH_Y past its start; otherwise it
takes the piece before. Bond ratios and the fund-note rank and lead tests rerun under the rule
(robustness rows; the base results stay the base); the bond curve simulation redrawn from real
issuer-month structures; ratios without fits at a bound. Rules: preregistration.md, Phase 8
section 7 and its change-log entry of 2026-11-26. Writes aggregates to
outputs/survival-corps/phase8/:
  curveid_changed.csv     curves whose free pieces change, by market and pieces before/after
  curveid_bond_ratio.csv  bond ratio pooled and by rating, Phase 4 rule and this rule, with and
                          without fits at a bound
  curveid_notes_rank.csv, curveid_notes_lead.csv   Phase 6 base tests under the rule
  curveid_sim.csv         simulated bias at 1, 3 and 5 years by rule, group, shape and noise
  curveid_summary.json
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ANALYSIS = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ANALYSIS))
from scripts import mf772_phase3_loans as ph3  # noqa: E402
from scripts import mf772_phase4_bonds as ph4  # noqa: E402
from scripts import mf772_phase6_rank as ph6  # noqa: E402
from scripts.mf772_phase4_sim import NOISE_PTS, SHAPES  # noqa: E402
from src.mf772 import bondcurve, bondpanel, prereg  # noqa: E402
from src.mf772.curves import zero_rows  # noqa: E402
from src.mf772db.io import PANELS  # noqa: E402

OUT = ANALYSIS / "outputs" / "survival-corps" / "phase8"
KEY = bondpanel.KEY
REACH = prereg.CURVE_ID_REACH_Y
REC = prereg.BOND_RECOVERY_BASE
FIT_COLS = ["h1", "h2", "h3", "lq_1y", "lq_3y", "lq_5y", "n_bonds", "n_free", "at_bound",
            "rmse_price_pts", "rmse_spread_bp", "success"]


def n_free(ttm: np.ndarray, reach: float) -> int:
    return int(bondcurve.tie_matrix(np.asarray(ttm, float), reach).shape[1])


def changed(d: pd.DataFrame, key: list[str]) -> pd.DataFrame:
    g = d.groupby(key, sort=False)["ttm_years"]
    out = g.agg(before=lambda t: n_free(t.to_numpy(), 0.0),
                after=lambda t: n_free(t.to_numpy(), REACH)).reset_index()
    return out


def bonds(market: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, dict]:
    b = pd.read_parquet(PANELS / "bond_week.parquet")
    b["week"] = pd.to_datetime(b["week"]).astype("datetime64[ns]")
    d, _ = bondpanel.select(b, prereg.BOND_SAMPLE)
    d["month"] = d["month"].astype("datetime64[ns]")
    ch = changed(d, KEY)
    moved = ch[ch["before"] != ch["after"]]
    p = pd.read_csv(ph4.DERIVED)
    p["month"] = pd.to_datetime(p["month"]).astype("datetime64[ns]")
    base = p[p["recovery"] == REC].reset_index(drop=True)
    # check: an unchanged curve refitted under the rule gives the Phase 4 fit
    keep = ch[ch["before"] == ch["after"]].merge(base[KEY], on=KEY).head(40)
    sub = d.merge(keep[KEY], on=KEY).sort_values([*KEY, "cusip"]).reset_index(drop=True)
    chk = bondpanel.fit_all(sub, market, recoveries=(REC,), reach=REACH).merge(
        base, on=KEY, suffixes=("", "_ph4"))
    if not np.allclose(chk["lq_5y"], chk["lq_5y_ph4"], rtol=1e-8, atol=1e-12):
        raise ValueError("an unchanged curve refitted under the rule differs from Phase 4")
    sub = d.merge(moved[KEY], on=KEY).sort_values([*KEY, "cusip"]).reset_index(drop=True)
    new = bondpanel.fit_all(sub, market, recoveries=(REC,), reach=REACH)
    rule = base.drop(columns=FIT_COLS).merge(new[[*KEY, *FIT_COLS]], on=KEY, how="left")
    hit = rule["lq_1y"].notna()
    for c in FIT_COLS:
        rule[c] = rule[c].where(hit, base[c])
    m = pd.read_parquet(PANELS / "issuer_month.parquet")
    m["month_end"] = pd.to_datetime(m["month_end"]).astype("datetime64[ns]")
    _, _, model = ph4.lambda_p(m, prereg.LP_EVENT)
    rows = []
    for label, frame in (("Phase 4 rule", base), ("reach rule", rule)):
        for sample, f in (("all fits", frame), ("fits at a bound out",
                                                frame[~frame["at_bound"].astype(bool)])):
            f = f.reset_index(drop=True)
            for by in ([], ["rating_group"]):
                t, _ = ph4.ratios(f, by, model)
                rows.append(t.drop(columns=[c for c in ("cell",) if c in t])
                            .assign(rule=label, sample=sample, issuer_months=len(f)))
    tab = pd.concat(rows, ignore_index=True)
    stats = {"issuer_months_selected": len(ch), "changed": len(moved),
             "changed_in_panel": int(hit.sum()), "refit_check_rows": len(chk)}
    return tab, ch.assign(market="bonds"), rule, stats


def notes(market: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, dict]:
    x = ph6.load()
    k = ["ticker", "period"]
    ch = changed(x["notes"], k)
    g, fits = ph6.build(x, market, reach=REACH)
    _, fits0 = ph6.build(x, market)
    same = ch[ch["before"] == ch["after"]][k]
    a = fits.merge(same, on=k).sort_values([*k, "recovery"]).reset_index(drop=True)
    b = fits0.merge(same, on=k).sort_values([*k, "recovery"]).reset_index(drop=True)
    if not np.allclose(a["lq_5y"], b["lq_5y"], rtol=1e-8, atol=1e-12):
        raise ValueError("an unchanged note curve refitted under the rule differs")
    r, _ = ph6.rank_rows(g, "reach rule")
    leads = ph6.lead_rows(g, "reach rule")
    return (pd.DataFrame(r), pd.DataFrame(leads), ch.assign(market="fund notes"),
            {"fund_quarters": len(ch), "changed": int((ch["before"] != ch["after"]).sum())})


def simulate(d: pd.DataFrame, base: pd.DataFrame, market: pd.DataFrame) -> pd.DataFrame:
    rng = np.random.Generator(np.random.PCG64(prereg.SEED_CURVE_SIM))
    rows = []
    idx = d.groupby(KEY, sort=False).indices
    for grp in sorted(base["rating_group"].dropna().unique()):
        keys = base.loc[base["rating_group"] == grp, KEY].reset_index(drop=True)
        pick = keys.iloc[rng.integers(0, len(keys), prereg.CURVE_SIM_REPS)]
        for draw, (_, kk) in enumerate(pick.iterrows()):
            bb = d.iloc[idx[(kk["permno"], kk["month"])]]
            ttm, cpn = bb["ttm_years"].to_numpy(float), bb["cpn"].to_numpy(float) / 100
            z = zero_rows(market, bb["week"])
            g = bondcurve.group(z, ttm, cpn)
            moved = n_free(ttm, 0.0) != n_free(ttm, REACH)
            for shape, h in SHAPES.items():
                h = np.array(h)
                clean = bondcurve.value_jac(g, h, REC)[0]
                for noise in (0.0, *NOISE_PTS):
                    dirty = clean + rng.normal(0, noise / 100, len(ttm))
                    h0 = np.full(len(ttm), h.mean())
                    for rule, reach in (("Phase 4 rule", 0.0), ("reach rule", REACH)):
                        f = bondcurve.fit(g, dirty, REC, h0, reach)
                        for t in prereg.BOND_HORIZONS_Y:
                            true = float(bondcurve.overlap(np.array(t, float)) @ h / t)
                            rows.append({"rating_group": grp, "draw": draw, "shape": shape,
                                         "noise_pts": noise, "rule": rule, "horizon_y": t,
                                         "true": true, "got": f[f"lq_{t}y"],
                                         "n_free": f["n_free"], "changed": moved})
        print(f"simulated {grp}", flush=True)
    s = pd.DataFrame(rows)
    s["rel"] = s["got"] / s["true"] - 1
    out = []
    for sub, f in (("all draws", s), ("draws the rule changes", s[s["changed"]])):
        a = f.groupby(["rule", "rating_group", "shape", "noise_pts", "horizon_y"]).agg(
            draws=("rel", "size"), mean_bias_rel=("rel", "mean"),
            median_abs_rel_error=("rel", lambda r: r.abs().median())).reset_index()
        out.append(a.assign(subset=sub))
    return pd.concat(out, ignore_index=True)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    market = pd.read_parquet(PANELS / "market_daily.parquet")
    btab, bch, _, bstats = bonds(market)
    print("bonds done", flush=True)
    rk, ld, nch, nstats = notes(market)
    print("notes done", flush=True)
    b = pd.read_parquet(PANELS / "bond_week.parquet")
    b["week"] = pd.to_datetime(b["week"]).astype("datetime64[ns]")
    d, _ = bondpanel.select(b, prereg.BOND_SAMPLE)
    d["month"] = d["month"].astype("datetime64[ns]")
    p = pd.read_csv(ph4.DERIVED)
    p["month"] = pd.to_datetime(p["month"]).astype("datetime64[ns]")
    sim = simulate(d, p[p["recovery"] == REC], market)
    cc = pd.concat([bch, nch], ignore_index=True).groupby(["market", "before", "after"]).size()
    tables = {"curveid_changed": cc.rename("curves").reset_index(),
              "curveid_bond_ratio": btab, "curveid_notes_rank": rk, "curveid_notes_lead": ld,
              "curveid_sim": sim}
    for name, t in tables.items():
        t.to_csv(OUT / f"{name}.csv", **ph3.FMT)
    pooled = btab[btab["rating_group"].isna()] if "rating_group" in btab else btab
    summary = {"bonds": bstats, "notes": nstats,
               "bond_pooled": {f"{r['rule']} | {r['sample']} | {r['horizon']}":
                               [float(r["ratio"]), float(r["ratio_lo95"]), float(r["ratio_hi95"])]
                               for r in pooled.to_dict("records")},
               "notes_rank_base_pair": rk[(rk["a"] == "note_lq_5y") & (rk["b"] == "breach_1y")]
               [["mean_rho", "lo95", "hi95", "p_perm"]].to_dict("records"),
               "notes_lead_h1": ld[ld["quarter_effects"].astype(bool)
                                   & (ld["direction"] == "market leads") & (ld["h"] == 1)]
               [["x", "coef", "lo95", "hi95", "p_boot"]].to_dict("records")}
    (OUT / "curveid_summary.json").write_text(json.dumps(summary, indent=2, default=float) + "\n")
    print(json.dumps(summary, indent=2, default=float))


if __name__ == "__main__":
    main()
