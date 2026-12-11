"""Phase 6: do a fund's note, breach and mark measures rank funds alike, and move first (H5)?

    python scripts/mf772_phase6_rank.py --tag 2026-11-21 --sim   # gate, no values
    python scripts/mf772_phase6_rank.py --tag 2026-11-21         # the tests

Inputs: the panels, data/csv/mf772/derived/{loan_quarter_lq,fund_quarter_breach}.csv.
Settings: src/mf772/prereg.py, H5 block (fixed 2026-11-25, before any note intensity).
Writes aggregates only, to outputs/survival-corps/phase6/:
  sim_checks.csv, sample.csv, note_fit_quality.csv, h5_rank.csv, h5_rank_by_quarter.csv,
  h5_lead.csv, cds_check.csv, summary.json
and the fund-quarter panel to data/csv/mf772/derived/fund_quarter_h5.csv (gitignored).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ANALYSIS = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ANALYSIS))
from src.mf772 import fundnotes as fn  # noqa: E402
from src.mf772 import prereg, rankagree, wildboot  # noqa: E402
from src.mf772db.io import PANELS  # noqa: E402

DERIVED = ANALYSIS / "data" / "csv" / "mf772" / "derived"
OUT = ANALYSIS / "outputs" / "survival-corps" / "phase6"
FMT = {"index": False, "float_format": "%.10g", "lineterminator": "\n"}
PAIRS = [("note_lq_5y", "breach_1y", "listed"), ("note_lq_5y", "mark_lq", "listed"),
         ("note_lq_5y", "mark_lq", "all"), ("breach_1y", "mark_lq", "listed")]
LEADS = [("note_lq_5y", "mark_lq"), ("breach_1y", "mark_lq")]


def load() -> dict:
    fq = pd.read_parquet(PANELS / "fund_quarter.parquet")
    fw = pd.read_parquet(PANELS / "fund_week.parquet", columns=["ticker", "week", "cds5y_bp"])
    nw = pd.read_parquet(PANELS / "fund_note_week.parquet")
    q = pd.read_parquet(PANELS / "loan_quarter.parquet",
                        columns=["ticker", "borrower_key", "period", "principal", "non_accrual"])
    lq = pd.read_csv(DERIVED / "loan_quarter_lq.csv",
                     usecols=["ticker", "borrower_key", "period", "lien_main", "lq_base"])
    breach = pd.read_csv(DERIVED / "fund_quarter_breach.csv")
    qe = fq.assign(period=pd.to_datetime(fq["date"]).dt.strftime("%Y-%m-%d"),
                   asof=fq["filed"])[[*fn.KEY, "asof"]]
    notes, funnel = fn.select_notes(nw, qe)          # 4 weeks before the filing
    notes_qe, _ = fn.select_notes(nw, qe[fn.KEY])    # first run: 4 weeks to quarter end
    listed = set(fw["ticker"].unique())
    return {"fq": fq, "fw": fw, "nw": nw, "q": q, "lq": lq, "breach": breach,
            "breach_qe": pd.read_csv(DERIVED / "fund_quarter_breach_qe.csv"),
            "notes": notes, "notes_qe": notes_qe, "funnel": funnel, "listed": listed}


def skeleton(x: dict) -> pd.DataFrame:
    """The grid with availability only: which fund-quarters have each measure. No values."""
    have_n = x["notes"].groupby(fn.KEY).size().rename("n").reset_index()
    cnt = x["lq"].merge(x["q"].assign(period=lambda d: d["period"].astype(str)),
                        on=["ticker", "borrower_key", "period"], how="left")
    cnt = cnt[cnt["lien_main"].isin(prereg.LIENS_IN) & ~cnt["non_accrual"].fillna(False)
              .astype(bool) & cnt["principal"].gt(0)].groupby(fn.KEY).size()
    have_m = cnt[cnt >= prereg.H5_MIN_LOANS].rename("m").reset_index()
    g = fn.panel(x["fq"], pd.DataFrame(columns=[*fn.KEY, "recovery", "lq_5y", "lq_1y",
                                                 "n_bonds", "at_bound"]),
                 pd.DataFrame(columns=[*fn.KEY, "mark_lq", "mark_loans"]), x["breach"],
                 x["listed"])
    g = g.merge(have_n, on=fn.KEY, how="left").merge(have_m, on=fn.KEY, how="left")
    g["note_lq_5y"] = np.where(g["n"].notna(), 0.0, np.nan)
    g["mark_lq"] = np.where(g["m"].notna(), 0.0, np.nan)
    g["breach_1y"] = np.where(g["breach_1y"].notna(), 0.0, np.nan)
    return g


def _ar_field(funds: int, quarters: int, rng: np.random.Generator) -> np.ndarray:
    """Fund components AR(1) at H5_SIM_AR plus a common quarter shock, unit variance."""
    r = prereg.H5_SIM_AR
    e = rng.normal(size=(funds, quarters))
    z = np.empty_like(e)
    z[:, 0] = e[:, 0]
    for t in range(1, quarters):
        z[:, t] = r * z[:, t - 1] + np.sqrt(1 - r * r) * e[:, t]
    return z + rng.normal(size=quarters)[None, :]


def simulate(g: pd.DataFrame) -> pd.DataFrame:
    rng = np.random.Generator(np.random.PCG64(prereg.SEED_H5))
    funds = sorted(g["ticker"].unique())
    qs = sorted(g["qi"].unique())
    fi = g["ticker"].map({f: i for i, f in enumerate(funds)}).to_numpy()
    ti = g["qi"].map({t: i for i, t in enumerate(qs)}).to_numpy()
    rows = []
    a, b, sample = PAIRS[0]
    base = (g[g["listed"]] if sample == "listed" else g).rename(columns={"q": "quarter"})
    mask = base[[a, b]].notna().all(axis=1).to_numpy()
    for planted, label in ((0.0, "rank test size"), (prereg.H5_SIM_RHO, "rank test power")):
        hits = []
        for i in range(prereg.H5_SIM_REPS):
            u, v = _ar_field(len(funds), len(qs), rng), _ar_field(len(funds), len(qs), rng)
            v = planted * u + np.sqrt(1 - planted ** 2) * v
            s = base.assign(a=np.where(mask, u[fi[base.index], ti[base.index]], np.nan),
                            b=np.where(mask, v[fi[base.index], ti[base.index]], np.nan))
            r = rankagree.perm_test(s, "a", "b", reps=199, seed=prereg.SEED_H5 + i + 1,
                                    min_n=prereg.H5_MIN_FUNDS)
            hits.append(r["p"] < 0.05)
        rate = float(np.mean(hits))
        lo, hi = prereg.H4_SIM_SIZE
        rows.append({"check": label, "planted": planted, "datasets": prereg.H5_SIM_REPS,
                     "rate": rate, "passes": (lo <= rate <= hi) if planted == 0.0 else True})
    for x, own in LEADS[:1]:
        cover, rej = [], []
        for i in range(prereg.H5_SIM_REPS):
            u, v = _ar_field(len(funds), len(qs), rng), _ar_field(len(funds), len(qs), rng)
            s = g[["ticker", "qi", "q"]].copy()
            s[f"d_{x}"] = np.where(g[x].notna(), u[fi, ti], np.nan)
            s[f"d_{own}"] = np.where(g[own].notna(), v[fi, ti], np.nan)
            ok = (s["qi"] - s.groupby("ticker")["qi"].shift(1)) == 1
            for c in (f"d_{x}", f"d_{own}"):
                s[c] = (s[c] - s.groupby("ticker")[c].shift(1)).where(ok)
            d = fn.lead_frame(s, f"d_{x}", f"d_{own}", 1)
            m = fn.lead_matrix(d)
            gr = pd.factorize(d["ticker"])[0]
            for planted, out in ((0.0, rej), (1.0, cover)):
                y = d["y"].to_numpy(float) + planted * d["x"].to_numpy(float)
                r = wildboot.wild_cluster_t(y, m, gr, 0, reps=999, seed=prereg.SEED_H5 + i + 1)
                out.append((r["lo"] > 0 or r["hi"] < 0) if planted == 0.0
                           else r["lo"] <= 1.0 <= r["hi"])
        size, cov = float(np.mean(rej)), float(np.mean(cover))
        rows.append({"check": "lead regression size", "planted": 0.0,
                     "datasets": prereg.H5_SIM_REPS, "rate": size,
                     "passes": prereg.H4_SIM_SIZE[0] <= size <= prereg.H4_SIM_SIZE[1]})
        rows.append({"check": "lead regression coverage", "planted": 1.0,
                     "datasets": prereg.H5_SIM_REPS, "rate": cov,
                     "passes": cov >= prereg.H4_SIM_COVER})
    return pd.DataFrame(rows)


def build(x: dict, market: pd.DataFrame, notes: pd.DataFrame | None = None,
          breach: pd.DataFrame | None = None, reach: float = 0.0) -> tuple:
    notes = x["notes"] if notes is None else notes
    breach = x["breach"] if breach is None else breach
    fits = fn.note_intensity(notes, market, reach=reach)
    marks = fn.mark_intensity(x["lq"], x["q"])
    g = fn.panel(x["fq"], fits, marks, breach, x["listed"])
    g["book_disc"] = 1.0 - g["book_mark"]
    g["d_book_disc"] = -g["d_book_mark"]
    return g, fits


def rank_rows(g: pd.DataFrame, label: str, pairs: list = PAIRS) -> tuple[list, list]:
    rows, byq = [], []
    for a, b, sample in pairs:
        s = g[g["listed"]] if sample == "listed" else g
        s = s.rename(columns={"q": "quarter"})
        qs = rankagree.quarter_spearman(s, a, b, min_n=prereg.H5_MIN_FUNDS)
        pt = rankagree.perm_test(s, a, b, reps=prereg.H5_PERM_REPS, seed=prereg.SEED_H5,
                                 min_n=prereg.H5_MIN_FUNDS)
        ci = rankagree.cluster_boot_ci(s, a, b, reps=prereg.H5_BOOT_REPS, seed=prereg.SEED_H5,
                                       min_n=prereg.H5_MIN_FUNDS)
        used = s.dropna(subset=[a, b])
        used = used[used["quarter"].isin(qs["quarter"])]
        rows.append({"spec": label, "a": a, "b": b, "sample": sample, "quarters": len(qs),
                     "funds": used["ticker"].nunique(), "fund_quarters": len(used),
                     "mean_rho": pt["stat"], "lo95": ci["lo"], "hi95": ci["hi"], "p_perm": pt["p"],
                     "supported": bool(pt["stat"] > 0 and pt["p"] < 0.05)})
        byq.append(qs.assign(spec=label, a=a, b=b, sample=sample))
    return rows, byq


def lead_rows(g: pd.DataFrame, label: str, leads: list = LEADS) -> list:
    rows = []
    for mkt, mark in leads:
        for direction, x, own in (("market leads", mkt, mark), ("marks lead", mark, mkt)):
            for h in prereg.H5_LEADS if direction == "market leads" else (1,):
                for qfe in (True, False):
                    d = fn.lead_frame(g, f"d_{x}", f"d_{own}", h)
                    if qfe is False:  # common timing, description only: means across funds
                        m = d.groupby("qi")[["x", "own", "y"]].mean()
                        rows.append({"spec": label, "direction": direction, "x": x, "y": own,
                                     "h": h, "quarter_effects": False, "rows": len(m),
                                     "funds": d["ticker"].nunique(),
                                     "coef": float(np.corrcoef(m["x"], m["y"])[0, 1])
                                     if len(m) > 2 else np.nan, "stat": "corr of means"})
                        continue
                    gr = pd.factorize(d["ticker"])[0]
                    r = wildboot.wild_cluster_t(d["y"].to_numpy(float), fn.lead_matrix(d), gr, 0,
                                                reps=prereg.H5_LEAD_BOOT_REPS, seed=prereg.SEED_H5)
                    rows.append({"spec": label, "direction": direction, "x": x, "y": own, "h": h,
                                 "quarter_effects": True, "rows": len(d),
                                 "funds": d["ticker"].nunique(), "coef": r["coef"], "se": r["se"],
                                 "lo95": r["lo"], "hi95": r["hi"], "p_boot": r["p_boot"],
                                 "stat": "OLS b, wild cluster bootstrap-t",
                                 "supported": bool(r["lo"] > 0)})
    return rows


def cds_check(x: dict, g: pd.DataFrame, market: pd.DataFrame) -> pd.DataFrame:
    """Weekly traded CDS against the note-implied 5y spread equivalent, ARCC and OBDC."""
    fw = x["fw"].dropna(subset=["cds5y_bp"]).copy()
    fw["week"] = pd.to_datetime(fw["week"]).astype("datetime64[ns]")
    out = []
    for t in sorted(fw["ticker"].unique()):
        c = fw[fw["ticker"] == t]
        nw = x["nw"][x["nw"]["ticker"] == t].copy()
        nw["week"] = pd.to_datetime(nw["week"]).astype("datetime64[ns]")
        wk = pd.DataFrame({"ticker": t, "period": c["week"].dt.strftime("%Y-%m-%d")})
        n, _ = fn.select_notes(nw[nw["week"].isin(c["week"])], wk)
        n = n[n["week"].dt.strftime("%Y-%m-%d") == n["period"]]
        f = fn.note_intensity(n, market)
        f = f[np.isclose(f["recovery"], prereg.H5_NOTE_RECOVERY)]
        f["note_bp"] = f["lq_5y"] * (1 - prereg.H5_NOTE_RECOVERY) * 1e4
        m = c.assign(period=c["week"].dt.strftime("%Y-%m-%d")).merge(f, on=fn.KEY)
        out.append({"ticker": t, "weeks": len(m), "first": m["period"].min(),
                    "last": m["period"].max(), "cds_mean_bp": m["cds5y_bp"].mean(),
                    "note_mean_bp": m["note_bp"].mean(),
                    "corr_levels": m["cds5y_bp"].corr(m["note_bp"]),
                    "corr_changes": m["cds5y_bp"].diff().corr(m["note_bp"].diff())})
    return pd.DataFrame(out)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--tag", required=True, help="database build tag the inputs come from")
    ap.add_argument("--sim", action="store_true", help="run only the simulation gate")
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    x = load()
    pd.DataFrame(x["funnel"], columns=["step", "rows"]).to_csv(OUT / "sample.csv", **FMT)
    if args.sim:
        sim = simulate(skeleton(x))
        sim.to_csv(OUT / "sim_checks.csv", **FMT)
        print(sim.to_string(index=False))
        sys.exit(0 if sim["passes"].all() else 1)
    if not pd.read_csv(OUT / "sim_checks.csv")["passes"].all():
        sys.exit("simulation gate has not passed; run with --sim first")
    market = pd.read_parquet(PANELS / "market_daily.parquet")
    g, fits = build(x, market)
    g.to_csv(DERIVED / "fund_quarter_h5.csv", **FMT)
    base = fits[np.isclose(fits["recovery"], prereg.H5_NOTE_RECOVERY)]
    base.describe(percentiles=[0.5, 0.9]).T.reset_index().rename(columns={"index": "stat"})[
        lambda d: d["stat"].isin(["n_bonds", "n_free", "rmse_price_pts", "rmse_spread_bp",
                                  "lq_1y", "lq_5y"])].to_csv(OUT / "note_fit_quality.csv", **FMT)

    from scripts.build_mf772_db import Reader  # licensed term list, read locally only
    inst = set(Reader().load("bbg_note_terms")["CUSIP"].astype(str))
    g_inst, _ = build(x, market, x["notes"][x["notes"]["cusip"].isin(inst)])
    one = g.assign(note_lq_5y=g["note_lq_1y"], d_note_lq_5y=g["d_note_lq_1y"])
    book = g.assign(mark_lq=g["book_disc"], d_mark_lq=g["d_book_disc"])
    g_qe, _ = build(x, market, x["notes_qe"], x["breach_qe"])
    variants = [("base", g), ("note 1y", one), ("book mark", book),
                ("institutional notes", g_inst), ("PSEC dropped", g[g["ticker"] != "PSEC"]),
                ("from 2023Q4", g[g["period"] >= prereg.H5_WIDE_FROM]),
                ("dated at quarter end (first rule)", g_qe)]
    ranks, byq, leads = [], [], []
    for label, v in variants:
        r, b = rank_rows(v, label)
        ranks += r
        byq += b
        leads += lead_rows(v, label)
        print(f"{label} done", flush=True)
    h5r, h5l = pd.DataFrame(ranks), pd.DataFrame(leads)
    h5r.to_csv(OUT / "h5_rank.csv", **FMT)
    pd.concat(byq, ignore_index=True).to_csv(OUT / "h5_rank_by_quarter.csv", **FMT)
    h5l.to_csv(OUT / "h5_lead.csv", **FMT)
    cds_check(x, g, market).to_csv(OUT / "cds_check.csv", **FMT)
    b_r = h5r[(h5r["spec"] == "base")]
    b_l = h5l[(h5l["spec"] == "base") & h5l["quarter_effects"].astype(bool)
              & (h5l["direction"] == "market leads") & (h5l["h"] == 1)]
    summary = {"tag": args.tag,
               "rank": b_r[["a", "b", "sample", "mean_rho", "p_perm", "supported"]]
               .to_dict("records"),
               "lead_h1": b_l[["x", "coef", "lo95", "hi95", "supported"]].to_dict("records")}
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2, default=float) + "\n")
    print(h5r[["spec", "a", "b", "sample", "quarters", "mean_rho", "lo95", "hi95", "p_perm"]]
          .to_string(index=False))
    cols = ["spec", "direction", "x", "h", "rows", "coef", "lo95", "hi95"]
    print(h5l[h5l["quarter_effects"].astype(bool)][cols].to_string(index=False))


if __name__ == "__main__":
    main()
