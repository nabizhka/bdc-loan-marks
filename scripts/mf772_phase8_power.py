"""Phase 8 sections 8 and 9: power behind every null, and a Holm adjustment over the primary tests.

    python scripts/mf772_phase8_power.py

Rules: preregistration.md, Phase 8 sections 8 and 9 and the change-log entry of 2026-11-26
("power behind every null and the Holm adjustment"). Reads saved phase outputs; only the three
ratio tests are rebuilt from their bootstrap draws (same seeds) to get a p-value. Description
only; no verdict changes. Writes aggregates to outputs/survival-corps/phase8/:
  tests_holm.csv     the 13 primary tests: estimate, interval, raw p, Holm p, verdict
  power_mde.csv      2.8 standard errors behind every null (SE = interval width / 3.92)
  power_late_cells.csv the 8 cells of the "marks move late" test with their bootstrap p
  power_summary.json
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
from src.mf772 import calibration, prereg  # noqa: E402
from src.mf772db.io import PANELS  # noqa: E402

SC = ANALYSIS / "outputs" / "survival-corps"
OUT = SC / "phase8"
LATE_BUCKETS = (0.16, 0.32)


def boot_p(draws: np.ndarray, side: str) -> float:
    """Two-sided bootstrap p for 'ratio above 1' (side='above') or 'below 1': the count of draws
    on the far side of 1 from the hypothesis, as min(1, 2(1 + c)/(B + 1))."""
    x = draws[~np.isnan(draws)]
    c = int((x <= 1).sum() if side == "above" else (x >= 1).sum())
    return float(min(1.0, 2 * (1 + c) / (len(x) + 1)))


def holm(p: np.ndarray) -> np.ndarray:
    """Holm step-down adjusted p-values."""
    p = np.asarray(p, float)
    m = len(p)
    order = np.argsort(p, kind="stable")
    adj = np.minimum(1.0, (m - np.arange(m)) * p[order])
    adj = np.maximum.accumulate(adj)
    out = np.empty(m)
    out[order] = adj
    return out


def mde(lo: float, hi: float, log: bool = False) -> tuple[float, float]:
    """SE from a bootstrap interval (width / 3.92) and 2.8 SE; on the log scale for ratios."""
    if not (np.isfinite(lo) and np.isfinite(hi)) or (log and lo <= 0):
        return float("nan"), float("nan")
    w = np.log(hi) - np.log(lo) if log else hi - lo
    se = w / prereg.CI_TO_SE
    return float(se), float(prereg.MDE_MULT * se)


def _check(name: str, got: float, want: float) -> None:
    if not np.isclose(got, want, rtol=1e-9):
        raise ValueError(f"{name}: rebuilt {got} differs from the saved {want}")


def loan_ratio_tests() -> list[dict]:
    d, _ = ph3.build()
    t, dr = calibration.table(d, [], "lq_base", prereg.HORIZONS_Q, prereg.BOOT_REPS,
                              prereg.SEED_BOOT, return_draws=True)
    r4 = t[t["k"] == 4].iloc[0]
    s3 = json.loads((SC / "phase3" / "summary.json").read_text())["h2_pooled_base"]["4"]
    for c in ("ratio", "ratio_lo95", "ratio_hi95"):
        _check(f"loan pooled {c}", float(r4[c]), s3[c])
    pooled = {"test": "pooled loan ratio above 1 (four filings)", "phase": "3",
              "estimate": float(r4["ratio"]), "lo95": float(r4["ratio_lo95"]),
              "hi95": float(r4["ratio_hi95"]), "p": boot_p(dr[4][:, 0], "above"),
              "p_source": "borrower bootstrap draws (seed 20261124)", "supported": True,
              "scale": "ratio"}
    edges = [*prereg.LQ_BUCKETS, np.inf]
    d["bucket_lo"] = pd.cut(d["lq_base"], edges, right=False).map(lambda b: b.left).astype(float)
    bt, bd = calibration.table(d, ["bucket_lo"], "lq_base", prereg.HORIZONS_Q, prereg.BOOT_REPS,
                               prereg.SEED_BOOT, return_draws=True)
    bt["bucket_lo"] = bt["bucket_lo"].astype(float)
    late = pd.read_csv(SC / "phase3" / "h2_late_test.csv")
    cells = []
    for k in prereg.HORIZONS_Q:
        tk = bt[bt["k"] == k].reset_index(drop=True)
        for b in LATE_BUCKETS:
            i = int(tk.index[np.isclose(tk["bucket_lo"], b)][0])
            saved = late[np.isclose(late["bucket_lo"], b) & (late["k"] == k)].iloc[0]
            _check(f"late cell {b} k{k}", float(tk.at[i, "ratio"]), float(saved["ratio"]))
            cells.append({"bucket_lo": b, "k": k, "ratio": float(tk.at[i, "ratio"]),
                          "lo95": float(tk.at[i, "ratio_lo95"]),
                          "hi95": float(tk.at[i, "ratio_hi95"]),
                          "p": boot_p(bd[k][:, i], "below"),
                          "share_draws_below_1": float((bd[k][:, i] < 1).mean())})
    low = min(cells, key=lambda c: c["ratio"])            # the cell closest to the hypothesis
    late_row = {"test": "marks move late: every cell at or above 16% a year below 1",
                "phase": "3", "estimate": low["ratio"], "lo95": low["lo95"], "hi95": low["hi95"],
                "p": max(c["p"] for c in cells), "p_source": "largest of 8 cell bootstrap "
                "p-values (intersection-union); estimate and interval are the lowest cell's",
                "supported": False, "scale": "ratio"}
    return [pooled, late_row], cells


def bond_ratio_tests() -> list[dict]:
    p = pd.read_csv(ph4.DERIVED)
    p["month"] = pd.to_datetime(p["month"]).astype("datetime64[ns]")
    base = p[p["recovery"] == prereg.BOND_RECOVERY_BASE].reset_index(drop=True)
    m = pd.read_parquet(PANELS / "issuer_month.parquet")
    m["month_end"] = pd.to_datetime(m["month_end"]).astype("datetime64[ns]")
    _, _, model = ph4.lambda_p(m, prereg.LP_EVENT)
    tab, dr = ph4.ratios(base, [], model)
    s4 = json.loads((SC / "phase4" / "summary.json").read_text())["h3_pooled_base"]
    rows = []
    for h in ("3y", "5y"):
        r = tab[tab["horizon"] == h].iloc[0]
        _check(f"bond pooled {h}", float(r["ratio"]), s4[h]["ratio"])
        _check(f"bond pooled {h} lo", float(r["ratio_lo95"]), s4[h]["ratio_lo95"])
        rows.append({"test": f"bond ratio above 1 ({h[0]} years)", "phase": "4",
                     "estimate": float(r["ratio"]), "lo95": float(r["ratio_lo95"]),
                     "hi95": float(r["ratio_hi95"]), "p": boot_p(dr[h][:, 0], "above"),
                     "p_source": "issuer bootstrap draws, model refitted (seed 20261125)",
                     "supported": True, "scale": "ratio"})
    return rows


def saved_tests() -> list[dict]:
    rows = []
    s3 = json.loads((SC / "phase3" / "summary.json").read_text())["h1_base"]["1"]
    rows.append({"test": "marks predict non-accrual (one filing)", "phase": "3",
                 "estimate": s3["beta"], "lo95": s3["beta"] - 1.96 * s3["se"],
                 "hi95": s3["beta"] + 1.96 * s3["se"], "p": s3["p"],
                 "p_source": "Wald, borrower clusters", "supported": True, "scale": "slope",
                 "se_saved": s3["se"]})
    h4 = pd.read_csv(SC / "phase5" / "h4.csv")
    for out, label in (("writedown_pts", "write-down"), ("new_na_rate", "new non-accrual rate")):
        r = h4[(h4["outcome"] == out) & (h4["spec"] == "base")].iloc[0]
        rows.append({"test": f"breach probability predicts the {label}", "phase": "5",
                     "estimate": r["coef"], "lo95": r["lo95"], "hi95": r["hi95"],
                     "p": r["p_boot"], "p_source": "wild cluster bootstrap-t by fund",
                     "supported": bool(r["supported"]), "scale": "coefficient",
                     "se_saved": r["se"], "mde_saved": r["mde_80"]})
    rk = pd.read_csv(SC / "phase6" / "h5_rank.csv")
    rk = rk[rk["spec"] == "base"]
    for _, r in rk.iterrows():
        primary = r["a"] == "note_lq_5y" and r["b"] == "breach_1y"
        rows.append({"test": f"funds rank alike: {r['a']} vs {r['b']} ({r['sample']})",
                     "phase": "6", "estimate": r["mean_rho"], "lo95": r["lo95"],
                     "hi95": r["hi95"], "p": r["p_perm"], "p_source": "permutation (9,999)",
                     "supported": bool(r["supported"]), "scale": "mean Spearman",
                     "primary": primary})
    ld = pd.read_csv(SC / "phase6" / "h5_lead.csv")
    ld = ld[(ld["spec"] == "base") & ld["quarter_effects"].astype(bool)
            & (ld["direction"] == "market leads")]
    for _, r in ld.iterrows():
        rows.append({"test": f"{r['x']} leads marks (h = {int(r['h'])})", "phase": "6",
                     "estimate": r["coef"], "lo95": r["lo95"], "hi95": r["hi95"],
                     "p": r["p_boot"], "p_source": "wild cluster bootstrap-t by fund",
                     "supported": bool(r["supported"]), "scale": "coefficient",
                     "se_saved": r["se"], "primary": int(r["h"]) == 1})
    bk = json.loads((SC / "phase7" / "banks_summary.json").read_text())
    for key, label in (("returns_base", "bank returns"), ("cds_base", "bank CDS")):
        r = bk[key]
        rows.append({"test": f"{label} move with fund shocks, by exposure", "phase": "7",
                     "estimate": r["coef"], "lo95": r["lo"], "hi95": r["hi"], "p": r["p"],
                     "p_source": "wild cluster bootstrap-t by week", "supported": r["supported"],
                     "scale": "coefficient", "se_saved": r["se"]})
    ds = json.loads((OUT / "disagree_summary.json").read_text())
    rows.append({"test": "disagreement predicts non-accrual (one quarter)", "phase": "8",
                 "estimate": ds["beta"], "lo95": ds["ci_lo"], "hi95": ds["ci_hi"],
                 "p": ds["p"], "p_source": "borrower resample (Firth)",
                 "supported": ds["supported"], "scale": "slope per point of D"})
    return rows


def comparison_rows() -> list[dict]:
    """Loans against bonds: descriptions that get a minimum detectable effect too."""
    rows = []
    vb = pd.read_csv(SC / "phase4" / "h2_vs_bonds.csv")
    r = vb[vb["comparison"] == "pooled"].iloc[0]
    rows.append({"test": "loan ratio above the bond ratio (pooled)", "phase": "4",
                 "estimate": r["log_diff"], "lo95": r["log_diff_lo95"],
                 "hi95": r["log_diff_hi95"], "supported": bool(r["loan_above_bond"]),
                 "scale": "log ratio difference", "primary": False})
    rm = pd.read_csv(OUT / "riskmatch.csv")
    for _, r in rm[rm["bucket_in"]].iterrows():
        rows.append({"test": f"loans minus bonds, bucket {r['bucket_lo']:g} ({r['scoring']})",
                     "phase": "8", "estimate": r["log_diff"], "lo95": r["log_diff_lo95"],
                     "hi95": r["log_diff_hi95"], "supported": bool(r["loan_below_bond"]),
                     "scale": "log ratio difference", "primary": False})
    return rows


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    loan_rows, cells = loan_ratio_tests()
    allrows = saved_tests() + loan_rows + bond_ratio_tests()
    for r in allrows:
        r.setdefault("primary", True)
    fam = pd.DataFrame([r for r in allrows if r["primary"]])
    order = ["marks predict", "pooled loan ratio", "marks move late", "bond ratio above 1 (3",
             "bond ratio above 1 (5", "breach probability predicts the write", "breach "
             "probability predicts the new", "funds rank alike", "note_lq_5y leads",
             "breach_1y leads", "bank returns", "bank CDS", "disagreement"]
    fam["_o"] = [next(i for i, s in enumerate(order) if t.startswith(s)) for t in fam["test"]]
    fam = fam.sort_values("_o").drop(columns="_o").reset_index(drop=True)
    if len(fam) != 13:
        raise ValueError(f"the Holm family should have 13 tests, has {len(fam)}")
    fam["p_holm"] = holm(fam["p"].to_numpy())
    fam["family_size"] = len(fam)
    cols = ["test", "phase", "scale", "estimate", "lo95", "hi95", "p", "p_holm", "supported",
            "p_source", "family_size"]
    fam[cols].to_csv(OUT / "tests_holm.csv", **ph3.FMT)
    pw = []
    for r in [*allrows, *comparison_rows()]:
        if r["supported"]:
            continue
        log = r["scale"] == "ratio"
        se, m80 = mde(r["lo95"], r["hi95"], log)
        est = float(np.log(r["estimate"])) if log else float(r["estimate"])
        pw.append({"test": r["test"], "phase": r["phase"], "primary": r["primary"],
                   "scale": "log ratio" if log else r["scale"], "estimate": est,
                   "lo95": r["lo95"], "hi95": r["hi95"], "se_from_interval": se, "mde_80": m80,
                   "estimate_over_mde": est / m80 if np.isfinite(m80) else float("nan"),
                   "se_saved": r.get("se_saved", float("nan")),
                   "mde_saved": r.get("mde_saved", float("nan")),
                   "note": "" if np.isfinite(m80) else "interval has an unbounded end"})
    pw = pd.DataFrame(pw)
    pw.to_csv(OUT / "power_mde.csv", **ph3.FMT)
    pd.DataFrame(cells).to_csv(OUT / "power_late_cells.csv", **ph3.FMT)
    prim = pw[pw["primary"]]
    summary = {"family_size": len(fam),
               "raw_below_05": int((fam["p"] < 0.05).sum()),
               "holm_below_05": int((fam["p_holm"] < 0.05).sum()),
               "verdicts_supported": int(fam["supported"].sum()),
               "tests": {t: {"p": float(p), "p_holm": float(h)}
                         for t, p, h in zip(fam["test"], fam["p"], fam["p_holm"], strict=True)},
               "mde_primary": dict(zip(prim["test"], prim["mde_80"].astype(float), strict=True))}
    (OUT / "power_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(fam[["test", "estimate", "p", "p_holm", "supported"]].to_string())
    print(pw[["test", "estimate", "se_from_interval", "mde_80", "se_saved", "mde_saved"]]
          .to_string())


if __name__ == "__main__":
    main()
