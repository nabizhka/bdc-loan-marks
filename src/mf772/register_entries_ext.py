"""Register entries for the Phase 8 section 12 extensions (exploratory, 2026-11-26)."""
from __future__ import annotations

from src.mf772.register import Entry, ci
from src.mf772.register_entries import _ratio

P = "phase8/"
ONE = "all liabilities as one tranche"
MARKS = "mark-implied intensity"


def recovery() -> list[Entry]:
    f, r = P + "recovery_at_flag.csv", P + "recovery_ratio_pooled.csv"
    e = []
    for name, lien in (("RecovFirst", "first lien"), ("RecovSecond", "second lien"),
                       ("RecovUni", "unitranche"), ("RecovAll", "all liens")):
        w = {"lien": lien, "measure": "rec_par"}
        e += ci(name, f, w, "mean", "mean_lo95", "mean_hi95", "d2")
        e += [Entry(name + "Flags", f, "flags", w, "int"),
              Entry(name + "Median", f, "median", w, "d2")]
    e.append(Entry("RecovCostFirst", f, "mean", {"lien": "first lien", "measure": "rec_cost"},
                   "d2"))
    for name, v in (("RecovRatio", "mark at the flag"),
                    ("RecovRatioLow", "mark at the flag, lower bound"),
                    ("RecovRatioHigh", "mark at the flag, upper bound"),
                    ("RecovCostRatio", "fair value over cost at the flag")):
        e += _ratio(name, r, {"version": v, "k": 4})
    e.append(Entry("RecovImplied", r, "mean_lq", {"version": "mark at the flag", "k": 4},
                   "pct1"))
    g = "phase3/h2_pooled_by_recovery.csv"
    for name, tag in (("GridThirty", "r30"), ("GridForty", "r40"), ("GridFifty", "r50"),
                      ("GridSixty", "r60"), ("GridSeventy", "r70")):
        e += _ratio(name, g, {"recovery": tag, "k": 4})
    return e


def cdo() -> list[Entry]:
    s, i, lg = P + "cdo_summary.json", P + "cdo_inputs.csv", P + "cdo_implied_lgd.csv"
    e = [Entry("CdoFundQuarters", s, "fund_quarters", fmt="int"),
         Entry("CdoFunds", s, "funds", fmt="int"),
         Entry("CdoLgdBelowAttach", s, "share_assumed_lgd_below_attach", fmt="pct0")]
    for name, col, fmt in (("CdoAttach", "attach", "d2"), ("CdoLgd", "lgd", "d2"),
                           ("CdoMarkRec", "mark_rec", "d2"), ("CdoNoteRate", "target", "pct1"),
                           ("CdoPoolIntensity", "mark_lq", "pct1")):
        w = {"input": col, "funds": "all"}
        e += [Entry(name, i, "median", w, fmt), Entry(name + "Lo", i, "q25", w, fmt),
              Entry(name + "Hi", i, "q75", w, fmt)]
    for name, rho in (("Zero", 0.0), ("Ten", 0.1), ("Twenty", 0.2), ("Fifty", 0.5)):
        w = {"intensity": MARKS, "structure": ONE, "rho": rho}
        e += [Entry(f"CdoNeedRec{name}", lg, "recovery_median", w, "pct0"),
              Entry(f"CdoNeedNone{name}", lg, "share_none", w, "pct0")]
    return e


def scope() -> list[Entry]:
    """How many funds the loan schedules cover (database build 2026-11-25b)."""
    c = "db/coverage_2026-11-25b.csv"
    return [Entry("LoanFunds", c, "entities", {"panel": "loan_position", "column": "fair_value"},
                  "int")]


def rating() -> list[Entry]:
    """Descriptive cut of the Phase 4 bond ratio by rating group, five-year horizon, for the
    investment-grade line (BBB against BB) where fallen angels cross. Not a test."""
    h, sp = "phase4/h3_by_rating.csv", "phase4/lambda_p_vs_sp.csv"
    e = []
    for tag, grp in (("Aaa", "AAA to AA"), ("A", "A"), ("Bbb", "BBB"), ("Bb", "BB"),
                     ("B", "B and below")):
        w = {"rating_group": grp, "horizon": "5y"}
        e += _ratio(f"Rate{tag}Ratio", h, w)
        e += [Entry(f"Rate{tag}Lq", sp, "mean_lq", w, "pct1"),
              Entry(f"Rate{tag}Lp", sp, "mean_lp", w, "pct2"),
              Entry(f"Rate{tag}Sp", sp, "sp_lp", w, "pct2"),
              Entry(f"Rate{tag}OverSp", sp, "lq_over_sp_lp", w, "d1"),
              Entry(f"Rate{tag}Months", h, "rows", w, "int")]
    return e


def all_ext() -> list[Entry]:
    return [*recovery(), *cdo(), *rating(), *scope()]
