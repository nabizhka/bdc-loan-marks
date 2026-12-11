"""Phase 8 entries of the MF772 results register (robustness and description)."""
from __future__ import annotations

from src.mf772.register import Entry, ci
from src.mf772.register_entries import BUCKETS, _ratio, _slope

P = "phase8/"


def disagree() -> list[Entry]:
    d, g, w = P + "disagree.csv", P + "disagree_sim_checks.csv", {"spec": "base", "k": 1}
    gm = "firth, warp-speed borrower resample"
    e = _slope("DisSlope", d, w, "d3")
    e += [Entry("DisP", d, "p", w, "p"), Entry("DisOddsSd", d, "odds_ratio_per_sd", w),
          Entry("DisRows", d, "rows", w, "int"), Entry("DisEvents", d, "events", w, "int"),
          Entry("DisGateSize", g, "rate",
                {"method": gm, "check": "size (slope 0, borrower effect)"}, "pct1"),
          Entry("DisGateCover", g, "rate", {"method": gm, "check": "coverage (planted slope)"},
                "pct1"),
          Entry("DisGateMdeOdds", g, "rate",
                {"method": gm, "check": "smallest detectable odds ratio per SD of D"})]
    return e


def broad() -> list[Entry]:
    r, lg, c = P + "broad_ratio_pooled.csv", P + "broad_logit.csv", P + "broad_cif.csv"
    sets = (("BroadNa", "non-accrual (Phase 3)", 0.9, "any"),
            ("BroadPik", "non-accrual + PIK switch", 0.9, "any"),
            ("Broad", "broad", 0.9, "any"), ("BroadEighty", "broad", 0.8, "any"),
            ("BroadFinal", "broad", 0.9, "final"))
    e = []
    for name, s, m, x in sets:
        w = {"event_set": s, "mark_below": m, "exits": x, "k": 4}
        e += _ratio(name + "Ratio", r, w)
        e.append(Entry(name + "Events", r, "events_through_k", w, "int"))
    w4 = {"event_set": "broad", "mark_below": 0.9, "exits": "any", "k": 4}
    e.append(Entry("BroadRealized", r, "realized_pd", w4, "pct1"))
    e += _slope("BroadPikSlopeOne", lg, {"event_set": "non-accrual + PIK switch",
                                         "mark_below": 0.9, "exits": "any", "k": 1})
    e += _slope("BroadSlopeFour", lg, {**w4})
    for lo, nm in BUCKETS.items():
        e += _ratio(f"BroadBkt{nm}", P + "broad_ratio_bucket.csv", {**w4, "bucket_lo": lo})
    e += _ratio("BroadEightyBktThirtyTwoUp", P + "broad_ratio_bucket.csv",
                {**w4, "mark_below": 0.8, "bucket_lo": 0.32})
    wc = {"k": 4, "competing": "exits with last mark at or above 0.90"}
    e += ci("CifKm", c, wc, "km", "km_lo95", "km_hi95", "pct2")
    e += ci("CifAj", c, wc, "aj", "aj_lo95", "aj_hi95", "pct2")
    e += [Entry("CifCompeting", c, "aj_competing", wc, "pct1"),
          Entry("CifAjEveryExit", c, "aj", {"k": 4, "competing": "every exit"}, "pct2")]
    return e


def maturity_inference() -> list[Entry]:
    r, lg = P + "maturity_ratio_pooled.csv", P + "maturity_logit.csv"
    e = []
    for name, sh in (("MatShorter", -1), ("MatLonger", 1)):
        e += _ratio(name + "Ratio", r, {"maturities": "all", "shift_years": sh, "k": 4})
        e.append(Entry(name + "Implied", r, "mean_lq",
                       {"maturities": "all", "shift_years": sh, "k": 4}, "pct1"))
        w = {"maturities": "all", "shift_years": sh, "k": 1}
        e += _slope(name + "Slope", lg, w)
        e.append(Entry(name + "OddsSd", lg, "odds_ratio_per_sd", w))
    t, q = P + "inference_two_way.csv", P + "inference_drop_quarter.csv"
    e += [Entry("TwoWaySeBorrower", t, "se_borrower", {"spec": "base", "k": 1}, "d4"),
          Entry("TwoWaySe", t, "se_two_way", {"spec": "base", "k": 1}, "d4"),
          Entry("TwoWaySeRatioMin", t, "se_ratio", agg="min"),
          Entry("TwoWaySeRatioMax", t, "se_ratio", agg="max")]
    b = {"left_out": "2024-03-31 (batch)"}
    e += [Entry("BatchEvents", q, "events_k1", b, "int"),
          Entry("BatchSlope", q, "beta_k1", b),
          Entry("BatchRatio", q, "ratio_k4", b, "d2"),
          Entry("BatchAds", P + "inference_batch_funds.csv", "events", {"ticker": "ADS"}, "int"),
          Entry("BatchAdsShare", P + "inference_batch_funds.csv", "share", {"ticker": "ADS"},
                "pct0")]
    each = {"!left_out": ["none", "2024-03-31 (batch)"]}
    for name, col in (("DropSlope", "beta_k1"), ("DropRatio", "ratio_k4")):
        e += [Entry(name + "Min", q, col, each, "d2", agg="min"),
              Entry(name + "Max", q, col, each, "d2", agg="max")]
    return e


def riskmatch_power() -> list[Entry]:
    s, r, el = P + "riskmatch_summary.json", P + "riskmatch.csv", P + "riskmatch_spread_el.csv"
    e = [Entry("RmBelowStock", s, ("rule_by_scoring", "stock-market model", "below_0"), fmt="int"),
         Entry("RmBelowSp", s, ("rule_by_scoring", "S&P rates by rating", "below_0"), fmt="int")]
    for sc, sn in (("stock-market model", "Stock"), ("S&P rates by rating", "Sp")):
        for lo, bn in ((0.0, "Zero"), (0.02, "TwoFour"), (0.04, "FourEight")):
            w = {"scoring": sc, "bucket_lo": lo}
            e += ci(f"Rm{sn}{bn}", r, w, "log_diff", "log_diff_lo95", "log_diff_hi95")
            e.append(Entry(f"Rm{sn}{bn}Bond", r, "bond_ratio_1y", w, "s3"))
    e += ci("SpreadEl", el, {"bucket_lo": None}, "spread_over_el", "spread_over_el_lo95",
            "spread_over_el_hi95", "d1")
    e += ci("SpreadElTop", el, {"bucket_lo": 0.32}, "spread_over_el", "spread_over_el_lo95",
            "spread_over_el_hi95")
    ps, m = P + "power_summary.json", P + "power_mde.csv"
    e += [Entry("HolmFamily", ps, "family_size", fmt="int"),
          Entry("HolmSupported", ps, "holm_below_05", fmt="int")]
    for name, test, f in (
            ("MdeWritedown", "breach probability predicts the write-down", "d2"),
            ("MdeNewNa", "breach probability predicts the new non-accrual rate", "d3"),
            ("MdeRank", "funds rank alike: note_lq_5y vs breach_1y (listed)", "d2"),
            ("MdeLeadBreach", "breach_1y leads marks (h = 1)", "d3"),
            ("MdeLeadNotes", "note_lq_5y leads marks (h = 1)", "d3"),
            ("MdeBankRet", "bank returns move with fund shocks, by exposure", "d5"),
            ("MdeBankCds", "bank CDS move with fund shocks, by exposure", "d2"),
            ("MdeDis", "disagreement predicts non-accrual (one quarter)", "d3"),
            ("MdeLoanBond", "loan ratio above the bond ratio (pooled)", "d2")):
        e.append(Entry(name, m, "mde_80", {"test": test}, f))
    return e


def components() -> list[Entry]:
    r, lg = P + "components_ratio_pooled.csv", P + "components_logit.csv"
    e = []
    for name, v in (("CompRepay", "repayment 0.259 a year in the solve"),
                    ("CompCost", "fair value over cost"),
                    ("CompFirstTwo", "first two quarters out"),
                    ("CompCapped", "capped rows out")):
        e += _ratio(name + "Ratio", r, {"variant": v, "k": 4}, "d2")
        e.append(Entry(name + "Implied", r, "mean_lq", {"variant": v, "k": 4}, "pct1"))
    e.append(Entry("CompCostMark", r, "mean_mark", {"variant": "fair value over cost", "k": 4},
                   "d3"))
    pm = P + "components_prob_median.csv"
    e += ci("CompProb", pm, {"k": 4}, "pd_ratio", "pd_ratio_lo95", "pd_ratio_hi95")
    e += ci("CompMedian", pm, {"k": 4}, "median_ratio", "median_ratio_lo95", "median_ratio_hi95")
    for name, term in (("CompSpreadPart", "x_spread"), ("CompMarkPart", "x_mark")):
        e += _slope(name, lg, {"variant": "spread and mark parts", "term": term, "k": 1})
    return e


def curveid_deeper() -> list[Entry]:
    nr, nl = P + "curveid_notes_rank.csv", P + "curveid_notes_lead.csv"
    w = {"a": "note_lq_5y", "b": "breach_1y", "sample": "listed"}
    e = ci("ReachRank", nr, w, "mean_rho", "lo95", "hi95")
    e.append(Entry("ReachRankP", nr, "p_perm", w, "p"))
    lw = {"x": "note_lq_5y", "y": "mark_lq", "h": 1, "quarter_effects": True}
    e += ci("ReachLeadNotes", nl, lw, "coef", "lo95", "hi95")
    e += ci("ReachMarksLeadNotes", nl, {"x": "mark_lq", "y": "note_lq_5y", "h": 1,
                                        "quarter_effects": True}, "coef", "lo95", "hi95", "d3")
    a = P + "deeper_smooth_ac.csv"
    e += ci("SmoothAc", a, {}, "slope", "lo95", "hi95")
    e += [Entry("SmoothPairs", a, "rows", fmt="int"), Entry("SmoothLoans", a, "loans", fmt="int"),
          Entry("SmoothZero", a, "share_zero_change", fmt="pct0")]
    om = P + "deeper_other_mark.csv"
    for name, ev, k in (("OtherOwnOne", "this fund's first flag", 1),
                        ("OtherOwnFour", "this fund's first flag", 4),
                        ("OtherAnyOne", "first flag by any holder", 1)):
        e += _slope(name + "Own", om, {"event": ev, "k": k, "term": "x_base"})
        e += _slope(name + "Other", om, {"event": ev, "k": k, "term": "x_other"})
    br = P + "deeper_breach.csv"
    for y, yn, f in (("writedown_pts", "Writedown", "d2"), ("new_na_rate", "NewNa", "d4")):
        e += ci(f"Naive{yn}", br, {"outcome": y, "spec": "naive breach probability"}, "coef",
                "lo95", "hi95", f)
        bs = {"outcome": y, "planted": 0.0}
        e.append(Entry(f"BlockSize{yn}", P + "deeper_breach_sim.csv", "miss_rate", bs, "pct1"))
    by = P + "deeper_by_year.csv"
    for yr in ("2022", "2023", "2024", "2025"):
        nm = {"2022": "TwentyTwo", "2023": "TwentyThree", "2024": "TwentyFour",
              "2025": "TwentyFive"}[yr]
        e += _ratio(f"Year{nm}", by, {"weighting": "each row once", "year": yr, "k": 4})
    e += _ratio("BorrowerOnce", by, {"weighting": "each borrower once", "year": "pooled", "k": 4})
    return e


def rest() -> list[Entry]:
    r, lg = P + "rest_curves_ratio.csv", P + "rest_curves_logit.csv"
    s = P + "rest_curves_summary.json"  # its "fit" list: 0 annuity at zero, 1 as written
    z, aw = "pooled curve, annuity at zero intensity", "pooled curve, as written"
    e = []
    for name, i in (("PoolZero", z), ("PoolWritten", aw)):
        for k, w in ((1, "One"), (4, "Four")):
            e += _ratio(f"{name}Ratio{w}", r, {"intensity": i, "k": k})
        e += _slope(name + "Slope", lg, {"intensity": i, "k": 1})
        e.append(Entry(name + "Auc", lg, "auc_x_alone", {"intensity": i, "k": 1}))
    for idx, name in ((0, "PoolZero"), (1, "PoolWritten")):
        e += [Entry(name + "MeanErr", s, ("fit", idx, "median_mean_err_pts")),
              Entry(name + "AtBound", s, ("fit", idx, "at_bound"), fmt="int")]
    e.append(Entry("PoolCells", s, ("fit", 0, "cells"), fmt="int"))
    li = P + "rest_listing.csv"
    for name, sp in (("ListBefore", "mean gap before"), ("ListAfter", "mean gap after"),
                     ("ListChange", "after minus before"),
                     ("ListChangeFe", "after minus before, borrower effects")):
        e += ci(name, li, {"spec": sp}, "coef", "lo95", "hi95")
        e.append(Entry(name + "Rows", li, "rows", {"spec": sp}, "int"))
    f = P + "rest_funds_summary.json"
    e += [Entry("RiObserved", f, ("ri", "observed")),
          Entry("RiPOne", f, ("ri", "p_one_sided"), fmt="p"),
          Entry("RiPTwo", f, ("ri", "p_two_sided"), fmt="p"),
          Entry("RiDrawLo", f, ("ri", "draw_q025")), Entry("RiDrawHi", f, ("ri", "draw_q975")),
          Entry("RiUnits", f, ("ri", "units"), fmt="int"),
          Entry("RiUnitsNt", f, ("ri", "non_traded_units"), fmt="int"),
          Entry("TimingPlain", f, "timing_plain_matches", fmt="int"),
          Entry("TimingUsable", f, "timing_usable_borrowers", fmt="int")]
    return e


def all8() -> list[Entry]:
    return [*disagree(), *broad(), *maturity_inference(), *riskmatch_power(), *components(),
            *curveid_deeper(), *rest()]

