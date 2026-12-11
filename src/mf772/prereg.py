"""Pre-registered settings for the MF772 analysis, fixed 2026-11-21 before any estimate.

The plain-language version is docs/preregistration.md. Code reads these
values so it cannot drift from the document. Change them only with a dated note in both places.
"""
from __future__ import annotations

FIXED_ON = "2026-11-21"

# H1/H2 unit: loan_quarter rows, accruing at t.
LIENS_IN = ("first lien", "unitranche", "second lien", "subordinated", "unsecured")
LIENS_OUT = ("structured", "equity", "other")
SPREAD_MIN, SPREAD_MAX = 0.005, 0.20     # fraction; outside is a unit slip or not a floater
TTM_MIN = 0.25                           # years; under one quarter the solve is degenerate
HORIZONS_Q = (1, 2, 3, 4)                # quarters ahead for the first non-accrual
STRESS_MARK = 0.90                       # a loan is stressed when mark < 0.90

# Lambda-Q buckets, annual intensity (fraction). Last bucket is open-ended.
LQ_BUCKETS = (0.0, 0.005, 0.01, 0.02, 0.04, 0.08, 0.16, 0.32)

# Recovery of face at default. Grid for every result; base case by lien.
# Base values are an ASSUMPTION, needs verification against a cited recovery study.
RECOVERY_GRID = (0.30, 0.40, 0.50, 0.60, 0.70)
RECOVERY_BASE = {"first lien": 0.60, "unitranche": 0.60, "second lien": 0.40,
                 "subordinated": 0.30, "unsecured": 0.30}

# Loan cash flows: quarterly coupons, monthly default grid, flat h searched on [0, H_MAX].
COUPONS_PER_YEAR = 4
DEFAULT_GRID_PER_YEAR = 12
H_MAX = 5.0
BISECTION_STEPS = 60

# H4 breach probability.
BREACH_T = 1.0                            # years
COVERAGE_LIMIT = 1.5                      # 1940 Act asset-coverage floor
SIGMA_E_ORDER = ("iv3m_100", "iv3m_100_model", "rv3m")   # first present wins, all percent
MERTON_T = 1.0                            # years, maturity of the debt in the Merton solve
# Payout rate on ASSETS = trailing 12-month dividend yield on equity x E / A (corrected
# 2026-11-21; the first version used the equity yield itself, a unit error).

# Phase 3 (H1, H2), fixed 2026-11-21 before the first fit.
# Step k = the fund's k-th next filing. y_k = 1 if the loan's first non-accrual is exactly at
# step k, after k-1 accruing steps (the proposal's NA_{i,t+k}). A row is at risk only if the
# loan has never been on non-accrual in that fund. A row leaves the horizon-k sample if the event
# came earlier, or the loan drops off the schedule (or the fund stops filing) before step k.
# Cumulative realized default over k steps = 1 - product of step survivals (Kaplan-Meier).
LQ_FLOOR = 0.001            # log(max(lambda-Q, floor)); censored and capped rows get a dummy
CLUSTER = "borrower_key"    # standard errors clustered by borrower (shared across funds)
H1_CONTROLS = ("lien_main", "sector", "pik", "log_principal", "vintage")
H1_BASE_LIEN = "first lien"
# Levels of a fixed effect (fund, quarter) or a category with zero events at a horizon (or, as
# added before the first full run, only events) carry no information on beta and make the logit
# diverge, so their rows leave that horizon's fit.
LOAN_INDEX = "bbg_lsta_ll_index"   # level; its quarter return replaces quarter effects
SEED_BOOT = 20261124        # borrower-cluster bootstrap for the H2 ratios
BOOT_REPS = 1000
LATE_BUCKET_MIN = 0.16      # H2 "marks move late": ratio in buckets at or above 16% is below 1

# Monte Carlo seeds (PCG64), kept so every simulation reruns exactly.
SEED_LQ = 20261121
SEED_BREACH = 20261122
SEED_POWER = 20261123

# Phase 4 (H3 bond benchmark), fixed 2026-11-24 before the first fit on real bonds.
BOND_SAMPLE = "benchmark"                # TRACE 2014-2025; 2026 Bloomberg rows out (CRSP ends 2025)
BOND_START, BOND_END = "2014-01-01", "2025-12-31"
BOND_TTM = (0.5, 30.0)                   # years left
BOND_PRICE = (20.0, 150.0)               # clean, percent of face
BOND_SPREAD_BP = (-100.0, 3000.0)        # screening spread; outside = unit slip
BOND_COUPONS_PER_YEAR = 2                # cpn_freq == 2 only (defaulter sample: missing = 2)
BOND_RECOVERY_BASE = 0.40                # senior unsecured; Moody's 5y avg $40.6 (Jan 2026 report)
BOND_KNOTS = (1.0, 3.0)                  # piecewise-constant h on [0,1), [1,3), [3, inf)
BOND_HORIZONS_Y = (1, 3, 5)              # lambda-Q(T) = (1/T) int_0^T h
# One curve per issuer-month, on the issuer's last TRACE week in the month, bonds priced that
# week. Dirty = clean + accrued on the half-year grid run back from maturity. Weighted least
# squares on price, weight 1/A^2, A = risky annuity at h0 = max(spread, 0)/(1 - R). A piece no
# bond reaches is tied to the one before; free pieces <= number of bonds.
RATING_GROUPS = {"AAA to AA": (1, 4), "A": (5, 7), "BBB": (8, 10), "BB": (11, 13),
                 "B and below": (14, 22)}          # S&P notch numbers, issuer rating
# Realized intensity: logit of the delisting event at month t+j given listed through t+j-1,
# covariates at t, all CRSP common shares (SPAC names and young delistings out).
LP_EVENT = "default_broad"               # bankruptcy + distressed delisting; narrow = robustness
LP_COVARIATES = ("ret_12m", "vol_12m", "log_rel_size", "log_price_cap")   # price capped at $15
LP_PRICE_CAP = 15.0
LP_WINSOR = (0.01, 0.99)
LP_LAGS = (1, 6, 12, 24, 36, 48, 60)     # months; logit-linear interpolation between them
LP_TRAIN_END = "2019-12-31"              # out-of-sample check: fit to here, score 2020-2025
SEED_BOND_BOOT = 20261125                # issuer-cluster bootstrap for the bond ratios
HAZBOOT_CHECK_REPS = 20                  # full refits checked against the one-step draws
SEED_BOND_SIM = 20261126                 # Phase 4 simulation checks

# H4: does the breach probability predict next-filing losses? Fixed 2026-11-24, before any
# outcome was joined to the breach panel.
H4_MIN_LOANS = 20                        # matched loans per fund-filing
H4_WINSOR = (0.01, 0.99)                 # outcomes, base case
H4_CONTROLS = ("p_nav", "leverage", "div_coverage")
H4_SKEW = ("iv3m_90", "iv3m_100")        # put skew = first minus second, robustness
H4_BOOT_REPS = 9999                      # wild cluster bootstrap-t, Rademacher by fund
SEED_H4 = 20261127                       # bootstrap and its simulation check
H4_SIM_REPS = 1000
H4_SIM_SIZE = (0.025, 0.08)              # acceptable rejection rate under a planted zero
H4_SIM_COVER = 0.90                      # planted effect inside the 95% interval this often

# H5: do the fund's own prices agree, and do they move first? Fixed 2026-11-25, before any note
# intensity was computed or joined to marks or breach probabilities.
H5_NOTE_WINDOW_WEEKS = 4                 # last priced week in the 4 weeks before the filing
H5_NOTE_RECOVERY = BOND_RECOVERY_BASE    # senior unsecured; coupons assumed semiannual
H5_NOTE_HORIZON = 5                      # lambda-Q_note(5y) primary; 1y is robustness
H5_MIN_LOANS = H4_MIN_LOANS              # accruing loans behind a mark-implied intensity
H5_MIN_FUNDS = 8                         # funds with both measures for a quarter to count
H5_PERM_REPS = 9999                      # fund-label permutation, fixed across quarters
H5_BOOT_REPS = 2000                      # fund-cluster bootstrap for the mean-rho interval
H5_LEAD_BOOT_REPS = 9999                 # wild cluster bootstrap-t for the lead regressions
H5_LEADS = (1, 2)                        # quarters ahead; 1 is the test
H5_WIDE_FROM = "2023-12-31"              # robustness: quarters with the wider note coverage
SEED_H5 = 20261128                       # permutation, bootstraps and the simulation gate
H5_SIM_REPS = 1000
H5_SIM_AR = 0.9                          # persistence of the simulated fund components
H5_SIM_RHO = 0.5                         # planted rank correlation for the power line
# Added 2026-11-25 after the first run (change log): unit and print screens on fund notes.
H5_PAR_QUOTED_MIN = 40.0                 # a note's median price below this is not per 100
H5_TRACE_YIELD_GAP = 5.0                 # points; TRACE price vs its own yield

# H6: do banks move with the funds, by exposure? Fixed 2026-11-25, before any bank outcome was
# put next to a fund shock.
H6_ORTHO = ("bbg_spx_tr_pct", "bbg_bkx_tr_pct", "bbg_krx_tr_pct")  # daily % total returns
H6_ORTHO_ALT = ("bbg_spx_tr_pct",)       # robustness: market only
H6_ALT_INDEX = "bbg_bizd_tr_pct"         # robustness: BIZD in place of our fund index
H6_WINSOR = (0.01, 0.99)                 # exposure and returns, pooled
H6_MIN_DAYS = 3                          # trading days in the bank-week
H6_CRISIS = ("2023-03-01", "2023-05-31") # robustness: regional bank failures out
H6_LATE_FROM = "2024-06-01"              # robustness: when exposures rise
H6_BOOT_REPS = 9999                      # wild cluster bootstrap-t by week
SEED_H6 = 20261129
H6_SIM_REPS = 1000
H6_SIM_BOOT = 999
H6_SIM_AR = 0.3                          # weekly AR(1) in simulated bank noise

# H7: do non-traded funds mark the same loan higher? Fixed 2026-11-25, before any comparison.
H7_STRESS = 90.0                         # leave-own-out mean mark of other holders, points
H7_WAVE_FROM = "2026-03-31"              # CRS Insight IN12674: restrictions in early 2026
H7_EQUIV = 0.5                           # points of face, within-manager equivalence bound
H7_WINSOR = (0.01, 0.99)                 # robustness
H7_BOOT_REPS = 9999                      # wild cluster bootstrap-t by manager
SEED_H7 = 20261130
H7_SIM_REPS = 1000
H7_SIM_BOOT = 999

# Phase 8, fixed 2026-11-25 before any of it ran (preregistration.md, "Phase 8" sections).
# H8: does disagreement among managers predict default? Unit: borrower x quarter-end held by
# >= 2 managers; each manager's mark is the principal-weighted mean over its own funds.
H8_MIN_MANAGERS = 2
H8_HORIZONS_Q = HORIZONS_Q               # quarter-ends ahead; k = 1 is the test
H8_HIGH_MARK = 0.90                      # robustness: every holder's mark at or above this
SEED_H8 = 20261201                       # simulation gate (size, cover, MDE)
H8_SIM_REPS = 1000
H8_SIM_SIZE = H4_SIM_SIZE
H8_SIM_COVER = H4_SIM_COVER
# Changed 2026-11-26 before any outcome (change log): Firth slope, borrower-resample interval.
H8_INFERENCE = "firth logit, percentile interval over borrower resamples"
H8_BOOT_REPS = 999
H8_BOOT_CHECK = (100, 199)               # datasets x resamples, full-bootstrap cross-check
SEED_H8_BOOT = 20261205

# Broader default events (loans). Distressed = last mark below the threshold.
ALT_DISTRESS_MARK = STRESS_MARK          # 0.90 base
ALT_DISTRESS_MARK_ALT = 0.80             # sensitivity
ALT_K1_EVENTS = ("non_accrual", "pik_switch")   # k = 1 leaves out exits (mechanical with mark)
# Applied 2026-11-26 before any broad event was built (change log).
ALT_EXIT_RULES = ("any", "final")       # any absence (as written) / only exits that never return
SEED_ALT_AJ = 20261206                  # borrower bootstrap for the competing-risk curve
ALT_AJ_REPS = 1000

# Maturity sensitivity: filled maturities moved by these many years, lambda-Q re-solved.
MAT_SHIFT_Y = (-1.0, 1.0)
MAT_SHIFT_WHICH = ("filled", "all")      # as written / added 2026-11-26 (change log)

# Loan inference: two-way clusters, and the 2024Q1 batch.
TWO_WAY = ("borrower_key", "fund_quarter")
BATCH_QUARTER = "2024-03-31"

# What the loan ratio is made of.
PREPAY_MARK_MIN = 0.95                   # loans whose exits count as repayments for the rate
RATIO_DROP_FIRST_Q = 2                   # a loan's first two quarters out (OID, fees)

# Risk-matched loans against bonds (one year: loans k = 4, bonds 1y).
RISK_MATCH_MIN_ROWS = 500                # per market in a lambda-Q bucket
RISK_MATCH_HORIZON = 4                   # quarters for loans; 1 year for bonds

# Curve identification: a piece is free only if some bond reaches this far past its start.
CURVE_ID_REACH_Y = 1.0
SEED_CURVE_SIM = 20261202                # bond simulation redrawn from real bond structures
CURVE_SIM_REPS = 200                     # issuer-months drawn per rating group

# Power: minimum detectable effect at 80% power, 5% two-sided.
MDE_MULT = 2.8                           # 1.96 + 0.84
CI_TO_SE = 3.92                          # interval width / this = SE for bootstrap intervals

# Tier 2.
SMOOTH_LAGS = 2                          # MA terms in the fund mark-return model
SEED_BLOCK_SIM = 20261203                # breach simulation with fund-block residuals
NAIVE_DD_VOL_WEIGHTS = (0.05, 0.25)      # Bharath-Shumway: debt vol = 0.05 + 0.25 equity vol
ELECTION_CHECK_AC = 2.0                  # a fund never below this may not have elected 150%

# Tier 3.
SEED_RI = 20261204                       # randomization inference over managers (fund type)
RI_REPS = 9999
LISTING_MIN_FUNDS = 3                    # fewer listings: description only
TIMING_MIN_BORROWERS = 30                # name matches to bond issuers needed for the timing test

# Section 12, extensions (2026-11-26, exploratory; change-log entries written first).
RECOVERY_MIN_FLAGS = 30                  # a lien with fewer flags keeps its assumed recovery
LHP_HORIZON_Y = 5                        # years; matches H5_NOTE_HORIZON
LHP_CORR_GRID = (0.0, 0.05, 0.10, 0.15, 0.20, 0.30, 0.50)   # assumed, not measured
LHP_SECURED_SHARE = 0.25                 # sensitivity: share of debt ranking ahead of the notes
SEED_LHP = 20261207                      # finite-pool check of the large-pool formulas
LHP_SIM_NAMES = 2000
LHP_SIM_REPS = 20000
