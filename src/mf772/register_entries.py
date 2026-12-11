"""The entries of the MF772 results register, grouped by phase. Paths are relative to
outputs/survival-corps/. A macro ending in Lo or Hi is the 95% interval of the one before.
"""
from __future__ import annotations

from src.mf772.register import Entry, ci

K = {1: "One", 2: "Two", 3: "Three", 4: "Four"}
BUCKETS = {0.04: "FourEight", 0.08: "EightSixteen", 0.16: "SixteenThirtyTwo", 0.32: "ThirtyTwoUp"}


def jci(name: str, file: str, path: tuple, est: str, lo: str, hi: str,
        fmt: str = "d2") -> list[Entry]:
    return ci(name, file, {}, (*path, est), (*path, lo), (*path, hi), fmt)


def _ratio(name: str, file: str, where: dict, fmt: str = "d1") -> list[Entry]:
    return ci(name, file, where, "ratio", "ratio_lo95", "ratio_hi95", fmt)


def _slope(name: str, file: str, where: dict, fmt: str = "d2") -> list[Entry]:
    return ci(name, file, where, "beta", "ci_lo", "ci_hi", fmt)


def phase3() -> list[Entry]:
    s, h1, bk = "phase3/sample.csv", "phase3/h1_logit.csv", "phase3/h2_by_bucket.csv"
    base1 = {"spec": "base", "k": 1}
    e = [Entry("LoanRowsDerived", s, "rows", {"step": "derived lambda-Q rows"}, "int"),
         Entry("LoanRows", s, "rows", {"step": "observed at least one step"}, "int"),
         Entry("LoanRowsFour", s, "rows", {"step": "horizon 4: observed at step 4"}, "int"),
         Entry("LoanRowsOne", h1, "rows", base1, "int"),
         Entry("LoanEventsOne", h1, "events", base1, "int"),
         Entry("LoanBorrowers", h1, "clusters", base1, "int"),
         Entry("LoanOddsSdOne", h1, "odds_ratio_per_sd", base1),
         Entry("LoanAucOne", h1, "auc_x_alone", base1)]
    for k, w in K.items():
        e += _slope(f"LoanSlope{w}", h1, {"spec": "base", "k": k})
        e += jci(f"LoanRatio{w}", "phase3/summary.json", ("h2_pooled_base", str(k)), "ratio",
                 "ratio_lo95", "ratio_hi95", "d1")
    for lo, w in BUCKETS.items():
        e += _ratio(f"LoanRatioBkt{w}", bk, {"bucket_lo": lo, "k": 4})
        e.append(Entry(f"LoanEventsBkt{w}", bk, "events_through_k", {"bucket_lo": lo, "k": 4},
                       "int"))
    e += [Entry("LateCellsBelowOne", "phase3/summary.json", "late_test_cells_below_1", fmt="int"),
          Entry("LateCells", "phase3/summary.json", "late_test_cells", fmt="int")]
    e += _ratio("LateLowest", "phase3/h2_late_test.csv", {"bucket_lo": 0.32, "k": 1}, "d2")
    cp = {"variant": "base (Phase 3)", "k": 4}
    e += [Entry("LoanMeanImplied", "phase8/components_ratio_pooled.csv", "mean_lq", cp, "pct1"),
          Entry("LoanRealizedFour", "phase8/components_ratio_pooled.csv", "realized_pd", cp,
                "pct1"),
          Entry("LoanMeanMark", "phase8/components_ratio_pooled.csv", "mean_mark", cp, "d3")]
    return e


def phase4() -> list[Entry]:
    s, vb = "phase4/summary.json", "phase4/h2_vs_bonds.csv"
    e = [Entry("BondIssuerMonths", s, "issuer_months", fmt="int"),
         Entry("BondIssuers", s, "issuers", fmt="int"),
         Entry("BondDefaultsSeen", s, ("benchmark_sanity", "benchmark_defaults_broad_2014_2025"),
               fmt="int"),
         Entry("BondDefaultsModel", s, ("benchmark_sanity", "expected_defaults_from_model"))]
    for y, w in (("1y", "One"), ("3y", "Three"), ("5y", "Five")):
        e += jci(f"BondRatio{w}", s, ("h3_pooled_base", y), "ratio", "ratio_lo95", "ratio_hi95",
                 "d1")
        e += _ratio(f"BondRatioNoBound{w}", "phase8/curveid_bond_ratio.csv",
                    {"horizon": y, "rule": "Phase 4 rule", "sample": "fits at a bound out",
                     "rating_group": None})
    e += [Entry("BondNoBoundMonths", "phase8/curveid_bond_ratio.csv", "issuer_months",
                {"horizon": "1y", "rule": "Phase 4 rule", "sample": "fits at a bound out",
                 "rating_group": None}, "int"),
          Entry("LoanVsBondLoan", vb, "loan_ratio_1y", {"comparison": "pooled"}, "d1"),
          Entry("LoanVsBondBond", vb, "bond_ratio_1y", {"comparison": "pooled"}, "d1")]
    e += ci("LoanVsBondLogGap", vb, {"comparison": "pooled"}, "log_diff", "log_diff_lo95",
            "log_diff_hi95")
    return e


def phase5() -> list[Entry]:
    s = "phase5/summary.json"
    e = [Entry("BreachRows", s, "rows", fmt="int"), Entry("BreachFunds", s, "funds", fmt="int")]
    for y, w, f in (("writedown_pts", "Writedown", "d2"), ("new_na_rate", "NewNa", "d4")):
        e += jci(f"Breach{w}", s, ("base", y), "coef", "lo95", "hi95", f)
        e.append(Entry(f"Breach{w}P", s, ("base", y, "p_boot"), fmt="p"))
    return e


def phase6() -> list[Entry]:
    r, ld = "phase6/h5_rank.csv", "phase6/h5_lead.csv"
    e = []
    for name, a, b, smp, spec in (("RankNotesBreach", "note_lq_5y", "breach_1y", "listed", "base"),
                                  ("RankNotesMarks", "note_lq_5y", "mark_lq", "listed", "base"),
                                  ("RankBreachMarks", "breach_1y", "mark_lq", "listed", "base"),
                                  ("RankNotesBreachLate", "note_lq_5y", "breach_1y", "listed",
                                   "from 2023Q4")):
        w = {"spec": spec, "a": a, "b": b, "sample": smp}
        e += ci(name, r, w, "mean_rho", "lo95", "hi95")
        e.append(Entry(name + "P", r, "p_perm", w, "p"))
    for name, x, y in (("LeadNotes", "note_lq_5y", "mark_lq"), ("LeadBreach", "breach_1y",
                                                                 "mark_lq"),
                       ("LeadMarksNotes", "mark_lq", "note_lq_5y")):
        w = {"spec": "base", "x": x, "y": y, "h": 1, "quarter_effects": True}
        e += ci(name, ld, w, "coef", "lo95", "hi95", "d3")
        e.append(Entry(name + "P", ld, "p_boot", w, "p"))
    return e


def phase7() -> list[Entry]:
    b, m = "phase7/banks_summary.json", "phase7/h7_marks.csv"
    e = jci("BankRet", b, ("returns_base",), "coef", "lo", "hi", "d5")
    e += [Entry("BankRetP", b, ("returns_base", "p"), fmt="p"),
          Entry("BankRetRows", b, ("returns_base", "n"), fmt="int"),
          Entry("BankCount", b, ("returns_base", "banks"), fmt="int"),
          Entry("BankWeeks", b, ("returns_base", "weeks"), fmt="int")]
    e += jci("BankCds", b, ("cds_base",), "coef", "lo", "hi", "d3")
    e += [Entry("BankCdsP", b, ("cds_base", "p"), fmt="p"),
          Entry("BankCdsCount", b, ("cds_base", "banks"), fmt="int")]
    for name, smp in (("MarksWithin", "within"), ("MarksAcross", "across")):
        w = {"spec": "base", "sample": smp}
        e += ci(name, m, w, "coef", "lo", "hi")
        e += [Entry(name + "P", m, "p", w, "p"), Entry(name + "Rows", m, "n", w, "int"),
              Entry(name + "Managers", m, "managers", w, "int"),
              Entry(name + "Funds", m, "funds", w, "int"),
              Entry(name + "RawGap", m, "raw_gap", w)]
    return e
