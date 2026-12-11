"""Register entries for the full working paper's tables (added 2026-11-28).

Every value is read from a saved output already produced by Phases 2 to 8; nothing here is a new
estimate. Macro names start with Wp so they never collide with the report's.
"""
from __future__ import annotations

from src.mf772.register import Entry, ci
from src.mf772.register_entries import _ratio

K = {1: "One", 2: "Two", 3: "Three", 4: "Four"}
BKT = {0.04: "FourEight", 0.08: "EightSixteen", 0.16: "SixteenThirtyTwo", 0.32: "ThirtyTwoUp"}


def loans() -> list[Entry]:
    h1, bk, li = "phase3/h1_logit.csv", "phase3/h2_by_bucket.csv", "phase3/h2_by_lien.csv"
    e: list[Entry] = []
    for k, w in K.items():
        where = {"spec": "base", "k": k}
        e += [Entry(f"WpRows{w}", h1, "rows", where, "int"),
              Entry(f"WpEvents{w}", h1, "events", where, "int"),
              Entry(f"WpSe{w}", h1, "se", where, "d3"),
              Entry(f"WpOdds{w}", h1, "odds_ratio_per_sd", where, "d2"),
              Entry(f"WpAucModel{w}", h1, "auc_model", where, "d2"),
              Entry(f"WpAucX{w}", h1, "auc_x_alone", where, "d2"),
              Entry(f"WpClusters{w}", h1, "clusters", where, "int")]
    for lo, name in BKT.items():
        e += _ratio(f"WpBkt{name}One", bk, {"bucket_lo": lo, "k": 1})
        e.append(Entry(f"WpBktRows{name}", bk, "rows_t", {"bucket_lo": lo, "k": 1}, "int"))
        e.append(Entry(f"WpBktLq{name}", bk, "mean_lq", {"bucket_lo": lo, "k": 1}, "pct1"))
    for lien, name in (("first lien", "First"), ("second lien", "Second"),
                       ("unitranche", "Uni")):
        e += _ratio(f"WpLien{name}", li, {"lien_main": lien, "k": 4})
        e.append(Entry(f"WpLienRows{name}", li, "rows_t", {"lien_main": lien, "k": 4}, "int"))
    return e


def breach() -> list[Entry]:
    f = "phase5/h4.csv"
    e: list[Entry] = []
    for out, o in (("writedown_pts", "Wd"), ("new_na_rate", "Na")):
        fmt = "d2" if o == "Wd" else "d4"
        for spec, s in (("rank", "Rank"), ("fund effects", "Fe"), ("put skew", "Skew"),
                        ("drop at barrier", "Drop"), ("raw outcome", "Raw")):
            e += ci(f"WpBr{o}{s}", f, {"outcome": out, "spec": spec}, "coef", "lo95", "hi95",
                    fmt)
        base = {"outcome": out, "spec": "base"}
        e += [Entry(f"WpBr{o}Iqr", f, "effect_p25_p75", base, "s2"),
              Entry(f"WpBr{o}Mean", f, "outcome_mean", base, "s2"),
              Entry(f"WpBr{o}Rtwo", f, "r2_gain", base, "s2")]
    return e


def prices() -> list[Entry]:
    r, ld = "phase6/h5_rank.csv", "phase6/h5_lead.csv"
    e = ci("WpRankNotesMarksAll", r, {"spec": "base", "a": "note_lq_5y", "b": "mark_lq",
                                       "sample": "all"}, "mean_rho", "lo95", "hi95")
    base = {"spec": "base", "a": "note_lq_5y", "b": "breach_1y", "sample": "listed"}
    e += [Entry("WpRankQuarters", r, "quarters", base, "int"),
          Entry("WpRankFunds", r, "funds", base, "int")]
    for x, n in (("note_lq_5y", "Notes"), ("breach_1y", "Breach")):
        e += ci(f"WpLead{n}Two", ld, {"spec": "base", "direction": "market leads", "x": x, "h": 2,
                                      "quarter_effects": True}, "coef", "lo95", "hi95", "d3")
    e += ci("WpLeadMarksBreach", ld, {"spec": "base", "direction": "marks lead", "x": "mark_lq",
                                      "y": "breach_1y", "h": 1, "quarter_effects": True},
            "coef", "lo95", "hi95", "d2")
    return e


def banks() -> list[Entry]:
    f, c = "phase7/h6_returns.csv", "phase7/h6_cds.csv"
    e = [Entry("WpBankSeTwoWay", f, "se_twoway", {"spec": "base"}, "s2"),
         Entry("WpBankSe", f, "se", {"spec": "base"}, "s2"),
         Entry("WpBankCdsSeTwoWay", c, "se_twoway", {"spec": "base"}, "d3")]
    for spec, n in (("raw returns", "Raw"), ("two-week return", "TwoWeek"),
                    ("BIZD shock", "Bizd"), ("market-only orthogonal", "Mkt"),
                    ("exposure rank", "Rank"), ("2023 bank failures out", "NoFail"),
                    ("from 2024-06", "Late"), ("placebo: next week's shock", "Placebo")):
        e += ci(f"WpBank{n}", f, {"spec": spec}, "coef", "lo", "hi", "s2")
    e += ci("WpCdsBizd", c, {"spec": "BIZD shock"}, "coef", "lo", "hi", "d3")
    m = "phase7/h7_marks.csv"
    for spec, n in (("stressed loans", "Stress"), ("2026 redemption wave", "Wave")):
        e += ci(f"WpAcross{n}", m, {"spec": spec, "sample": "across"}, "coef", "lo", "hi", "d2")
    return e


def simulation() -> list[Entry]:
    p2, p5, p6 = "phase2/summary.json", "phase5/sim_checks.csv", "phase6/sim_checks.csv"
    b7, m7 = "phase7/banks_sim_checks.csv", "phase7/marks_sim_checks.csv"
    d8 = "phase8/disagree_sim_checks_borrower_effect.csv"
    fw = "firth, warp-speed borrower resample"
    e = [Entry("WpSimRoundTrip", p2, ("lq_roundtrip", "max_abs_error"), fmt="s1"),
         Entry("WpSimMerton", p2, ("merton_check", "max_rel_error"), fmt="s1"),
         Entry("WpSimBcCases", p2, ("breach_check", "cases"), fmt="int"),
         Entry("WpSimBcZ", p2, ("breach_check", "max_abs_z_formula"), fmt="d2"),
         Entry("WpSimHazSize", p2, ("hazard_power", "size_at_beta0"), fmt="pct1"),
         Entry("WpSimHazPowOne", p2, ("hazard_power", "power", "0.1"), fmt="pct1"),
         Entry("WpSimHazPowTwo", p2, ("hazard_power", "power", "0.2"), fmt="pct1"),
         Entry("WpSimBreachSize", p5, "miss_rate", {"planted": 0}, "pct1"),
         Entry("WpSimBreachMiss", p5, "miss_rate", {"planted": 1}, "pct1")]
    for chk, n in (("rank test size", "RankSize"), ("rank test power", "RankPower"),
                   ("lead regression size", "LeadSize"),
                   ("lead regression coverage", "LeadCover")):
        e.append(Entry(f"WpSim{n}", p6, "rate", {"check": chk}, "pct1"))
    for chk, n in (("bank test size", "BankSize"), ("bank test coverage", "BankCover")):
        e.append(Entry(f"WpSim{n}", b7, "rate", {"check": chk}, "pct1"))
    for chk, n in (("across managers size", "AcrossSize"),
                   ("within managers size", "WithinSize"),
                   ("within managers coverage", "WithinCover")):
        e.append(Entry(f"WpSim{n}", m7, "rate", {"check": chk}, "pct1"))
    e += [Entry("WpSimDisSize", d8, "rate",
                {"method": fw, "check": "size (slope 0, borrower effect)"}, "pct1"),
          Entry("WpSimDisCover", d8, "rate", {"method": fw, "check": "coverage (planted slope)"},
                "pct1")]
    cb = "phase4/sim_curve_bias.csv"
    for shape, s in (("flat 1%", "Flat"), ("rising", "Rise"), ("falling (distress)", "Fall")):
        for h, hn in ((1, "One"), (5, "Five")):
            e.append(Entry(f"WpCurveBias{s}{hn}", cb, "mean_bias_rel",
                           {"noise_pts": 0.1, "shape": shape, "horizon_y": h}, "pct1"))
    return e


HOLM = (("marks predict non-accrual (one filing)", "Marks"),
        ("pooled loan ratio above 1 (four filings)", "LoanRatio"),
        ("marks move late: every cell at or above 16% a year below 1", "Late"),
        ("bond ratio above 1 (3 years)", "BondThree"), ("bond ratio above 1 (5 years)", "BondFive"))


def holm() -> list[Entry]:
    f, s = "phase8/tests_holm.csv", "phase3/sample.csv"
    e: list[Entry] = []
    for test, n in HOLM:
        e += [Entry(f"WpHolmP{n}", f, "p", {"test": test}, "p"),
              Entry(f"WpHolmAdj{n}", f, "p_holm", {"test": test}, "p")]
    e.append(Entry("WpMdeLate", "phase8/power_mde.csv", "mde_80",
                   {"test": "marks move late: every cell at or above 16% a year below 1"}, "d2"))
    for step, n in (("never on non-accrual before", "Never"),
                    ("horizon 2: observed at step 2", "HTwo"),
                    ("horizon 3: observed at step 3", "HThree")):
        e.append(Entry(f"WpFunnel{n}", s, "rows", {"step": step}, "int"))
    return e


def all_wp() -> list[Entry]:
    return [*loans(), *breach(), *prices(), *banks(), *simulation(), *holm()]
