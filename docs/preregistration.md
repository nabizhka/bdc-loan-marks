# MF772 pre-registration (fixed 2026-11-21)

We fixed these choices before running any model on real data. The code reads the same values from
`src/mf772/prereg.py`. If one changes, it changes in both places with a dated note
below, and the report says so.

## Which loans count (mark-implied intensity and its test against non-accrual)

- The unit is one fund's position in one borrower in one quarter (`loan_quarter`, funded
  tranches summed).
- A row enters only if the loan is still accruing that quarter.
- Liens kept: first lien, unitranche, second lien, subordinated, unsecured. CLO tranches,
  equity and "other" are left out. They aren't loans with a contract spread.
- The spread must lie between 0.5% and 20% a year. Above 20% it's almost always a unit slip:
  258 rows sit above 30%, against 262 above 20%. Rows with no spread are mostly fixed-rate
  subordinated and unsecured notes. They're out of the base case.
- At least one quarter left to maturity. Maturities that were filled from the fund's typical
  term stay in the base case. The sensitivity run drops them.
- Marks above 1.0 stay in. A loan worth at least its default-free value (1 plus spread times
  the risky annuity at zero intensity) gets intensity 0, flagged as censored, not dropped. A mark
  at or below the recovery rate gets the upper bound of 5 a year, flagged too.

## The event and the horizons

- Default means the first quarter a fund flags the loan as non-accrual (`first_na`).
- Horizons are 1, 2, 3 and 4 quarters ahead. Anything longer is exploratory.
- A loan that leaves the fund's schedule is censored at its last quarter. Exits at a loss are a
  robustness outcome, not the main event.
- A loan is "stressed" when its mark is below 0.90.

## Buckets for comparing implied and realized default

Annual intensity edges: 0, 0.5%, 1%, 2%, 4%, 8%, 16%, 32% and above. They're fixed now so the
comparison can't be tuned after seeing it.

## Recovery

Every result is shown on a grid of 30, 40, 50, 60 and 70% of face. The base case is 60% for first
lien and unitranche, 40% for second lien and 30% for subordinated and unsecured.
Sources for the base values (added 2026-11-24, values unchanged):
- First lien, 60%. Moody's puts the US first-lien loan recovery at $60.3 per $100 on a five-year
  average, measured on trading prices around default (source:
  raw/quant/survival-corp/default-report-default-trends-global-january-13feb2026-pbc-1472681.pdf,
  Exhibit 42). Chernenko, Ialenti and Scharfstein assume the same 60% for middle-market loans,
  citing the first-lien average (source: raw/quant/survival-corp/ssrn-5097437.pdf, Table 3).
- Subordinated and unsecured, 30%. Moody's ultimate recoveries average 38% for senior unsecured
  bonds and about 27 to 29% for subordinated ones (source:
  raw/quant/survival-corp/2006600000428092.pdf, Exhibit 4).
- Second lien, 40%. Moody's measures second-lien bank loans recovering 50.4% issuer-weighted
  (49.8% value-weighted) on 1982 to 2008 averages, and 40.4% (36.6%) in 2008 alone, on prices
  30 days after default (source: raw/quant/survival-corp/default_and_recovery_rates_02_09.pdf,
  Exhibit 5, p. 7). So 40% is the 2008 stress-year figure, about 10 points below the long-run
  average, and the grid covers both. The same exhibit has senior secured loans at 69.9% and
  senior unsecured bonds at 36.4% over 1982 to 2008.

## Pricing a loan

- Discounting uses the Federal Reserve's zero-coupon Treasury curve (GSW) on the loan's quarter
  end.
- The reference-rate forwards come from the same curve, so the small gap between SOFR and
  Treasuries is ignored. We state that as a limit.
- Coupons are quarterly and defaults fall on a monthly grid.
- One flat intensity per loan-quarter is solved between 0 and 5 a year.

## Breach probability of the 150% asset-coverage limit

- Listed funds only, in quarters where the share price and debt are both reported.
- The horizon is one year.
- Equity value is quarter-end market cap. The Merton strike is total liabilities, with a one-year
  debt maturity.
- The barrier is 1.5 times debt plus non-debt liabilities.
- Equity volatility is the 3-month at-the-money implied vol. Where that's missing, the modeled
  implied vol is used, then realized vol. The source is kept on every row.
- The risk-free rate is the one-year GSW zero yield. The payout rate on assets is the
  trailing 12-month dividend yield on the shares times equity over assets (see the change log).
- If assets are already at or below the barrier when solved, the probability is 1 and the row is
  flagged.

## Does the breach probability predict losses? (fixed 2026-11-24, before any outcome was joined)

When we wrote this we had looked only at the breach probability itself (420 fund-quarters across 24
listed funds, 2022 Q1 to 2026 Q3) and at column names. No write-down or non-accrual had been
joined to it.

- **Unit.** A listed fund at filing t, using the breach probability above. Rows where the
  Merton solve failed, or where vol or payout is missing, are out. Rows already at or below the
  barrier stay in at probability 1, with a dummy.
- **Outcomes, at the fund's next filing t + 1, built from the loan schedules:**
  1. *Write-down*: minus the principal-weighted mean change in mark, in points of par, over loans
     accruing at t and still on the schedule at t + 1. The same loans are compared at both dates,
     so new loans bought at par can't hide a loss.
  2. *New non-accrual rate*: principal of loans whose first non-accrual comes at t + 1, over the
     principal of loans at risk at t that are still on the schedule at t + 1 (the Phase 3 step-1
     hazard, principal-weighted).
  - Same loan classes as Phase 3 (first lien to unsecured). A fund-filing needs at least 20
    matched loans. Both outcomes are winsorized at 1% and 99% in the base case and left raw as
    a robustness check.
- **Model.** OLS of each outcome on the breach probability at t, controlling for P/NAV, leverage
  (debt over total assets) and dividend coverage (NII per share over distributions per share,
  that quarter), with quarter effects.
- **Inference.** There are only 24 funds, so standard errors are clustered by fund, and the
  interval comes from a wild cluster bootstrap-t (Rademacher weights by fund, 9,999 draws, seed
  20261127, symmetric interval from |t*|).
- **Test.** The breach probability predicts an outcome if the whole 95% interval of its
  coefficient is above 0. Each outcome is judged on its own, so the hypothesis can be supported
  for both, one or neither. Next to every estimate we report the effect of moving from the 25th
  to the 75th percentile of the breach probability, the gain in R² over the same model without
  it, and the minimum detectable effect at 80% power (2.8 standard errors).
- **Robustness, reported, not tests:**
  - the breach probability as a within-quarter rank;
  - fund effects added;
  - put skew (3-month 90% minus 100% moneyness implied vol) added, with its own coefficient read
    as the tail measure;
  - rows at the barrier dropped;
  - raw outcomes.
- **Simulation first.** On the real right-hand-side design, the bootstrap must reject a planted
  zero effect at between 2.5% and 8% over 1,000 synthetic outcomes with fund-correlated noise,
  and it must recover a planted effect inside its interval at least 90% of the time. Seed
  20261127. It runs before any real outcome is used.

## Do the fund's own prices agree, and do they move first? (fixed 2026-11-25, before any note intensity was computed)

When we wrote this we had looked at the note panel's coverage (314 notes across 33 funds, funds
per quarter) and its columns, and at the term data. No note curve had been fitted, and nothing
had been joined to the marks or the breach probabilities.

- **Three measures per fund and quarter end** (the dates in the fund-quarter panel, 2022 Q1 to
  2026 Q3):
  1. *Note-implied intensity.* The fund's own notes on its last week with note prices in the 4
     weeks before the filing for that quarter (until 2026-11-25b: the 4 weeks up to the quarter
     end; see the change log). Filters: coupon above 0, 0.5 to 30 years left, clean price 20
     to 150, screening spread −100 to 3,000bp. CUSIPs that resolve to another issuer are already
     out of the panel. The curve is the bond benchmark's: pieces on [0, 1), [1, 3) and 3 years
     on, the same weights, tie rule and bound flags, 40% recovery on the 30 to 70% grid. The
     data has no coupon frequency, so coupons are taken as semiannual (⚠ assumption). The
     5-year average is the measure, because the bond simulation found the 1-year piece biased up
     and the 5-year average within 1.3%. The 1-year average is a robustness check.
  2. *Mark-implied intensity.* The principal-weighted mean of the loans' mark-implied intensity
     (Phase 3 base recovery), over loans in the Phase 3 classes that are not on non-accrual that
     quarter. A fund-quarter needs at least 20 such loans.
  3. *Breach probability.* The one-year probability from the breach section, status solved or at
     the barrier. Listed funds only.
- **Test A, do they rank funds alike?** Each quarter, the Spearman correlation across funds for
  three pairs: notes against breach (the test of the claim), notes against marks, and breach
  against marks. A quarter counts if at least 8 funds have both measures. The statistic is the
  mean correlation over quarters. Its p-value comes from 9,999 permutations of fund labels on one
  of the two measures, each permutation applied to every quarter at once, so each fund's
  persistence survives the shuffle. Its 95% interval comes from 2,000 bootstrap draws of whole
  funds. Supported if the mean is above 0 with p below 0.05. Pairs with the breach probability
  use listed funds. Notes against marks is run on listed funds and again on all funds.
- **Test B, do the market measures move first?** For h = 1 and 2 quarters ahead:
  Δmark(t + h) = quarter effect + b·Δmarket(t) + c·Δmark(t) + error, where Δ is the one-quarter
  change, the mark measure is the mark-implied intensity, and the market measure is the
  note-implied intensity or the breach probability, one per regression. Quarter effects make
  this a test of which funds move first, not of common timing. Intervals come from the wild
  cluster bootstrap-t by fund (9,999 draws). "Market leads" is supported if b's whole 95%
  interval is above 0 at h = 1; h = 2 is reported. The reverse regression (the market measure's
  next change on this quarter's mark change and its own) is reported next to it. A version
  without quarter effects, averaged across funds, is description only.
- **Robustness, reported, not tests:** the 1-year note intensity; the loan-weighted mark itself
  in place of the mark-implied intensity; only notes on the Bloomberg term list (the
  institutional issues); PSEC dropped (its notes are mostly small retail-programme issues); and
  quarters from 2023 Q4 on, when note coverage widens from about 15 funds to 24 to 33.
- **CDS, a check, not a test.** For ARCC and OBDC, the only funds with traded CDS (34 weeks
  each), the weekly correlation between the 5-year CDS spread and the note-implied 5-year
  spread equivalent λQ(5y)·(1 − R), and the gap between their levels.
- **Simulation first.** On the real fund-by-quarter pattern of missing values, and with two
  independent measures that each have persistent fund components (AR(1) at 0.9) and common
  quarter shocks, the permutation test must reject at between 2.5% and 8% over 1,000 datasets.
  Its power at a planted correlation of 0.5 is reported. The lead regression on independent
  series with the same structure must reject at between 2.5% and 8%, and must cover a planted
  coefficient at least 90% of the time. Seed 20261128. It runs before any real test.

## Do banks move with private-credit funds, in proportion to their lending to non-banks? (fixed 2026-11-25, before any bank outcome was joined to a fund shock)

When we wrote this we had looked at the bank panel's coverage (171 banks, weeks from 2022-01-07 to
2026-11-20, CDS for 26 banks), the distribution of the exposure ratio by quarter, and the lowest
weekly returns (the 2023 bank failures). No bank return or CDS change had been put next to a fund
return.

- **The fund shock.** Each week, the return of the listed funds in the fund-week panel weighted
  by the previous week's market value. It is regressed over the whole sample on the weekly total
  returns of the S&P 500, the KBW Bank index and the KBW Regional Bank index (daily Bloomberg
  total returns compounded to weeks ending Friday). The residual, scaled to a standard deviation
  of 1, is the shock s(t): fund news that is not market or bank-sector news. Robustness: the
  BIZD exchange-traded fund in place of our index, and orthogonalizing on the S&P 500 alone.
- **Exposure.** Loans to non-depository financial institutions over tier 1 capital, from the
  bank's latest FR Y-9C report already public that week (the panel's public-from date). It is
  winsorized at the pooled 1st and 99th percentiles and divided by its pooled standard deviation,
  so a unit is one standard deviation of exposure. These loans include more than private-credit
  funds (finance companies, mortgage lenders, REITs). Berg and Lee (2026, OFR Brief 26-02) measure
  the private-credit part with confidential data; this is the public proxy. Robustness: the
  within-quarter percentile rank of the ratio, and these loans over total loans. Loans to
  business credit intermediaries over tier 1 exist only for 2026 Q1 and Q2 and are a
  cross-section description.
- **The test.** Bank weekly return = bank effect + week effect + γ·s(t)·e(i,t) + δ·e(i,t) +
  κ·s(t)·log market value(i, t−1) + error. Returns are winsorized at the pooled 1st and 99th
  percentiles; bank-weeks with fewer than 3 trading days are out. Supported if γ is above 0
  (banks with more exposure fall more in weeks when the funds fall) with its whole 95% interval
  above 0. The interval comes from the wild cluster bootstrap-t by week (9,999 draws, both sets
  of effects partialled out first and counted in the degrees of freedom). Two-way clustered
  standard errors by bank and week are reported next to it.
- **CDS.** The weekly change in the 5-year CDS spread, in basis points, on the same right-hand
  side, for the 26 banks with CDS. Supported if γ is below 0 with its whole interval below 0.
- **Robustness and a placebo, reported, not tests:** weeks from 2023-03-01 to 2023-05-31 left
  out (the regional bank failures); returns not winsorized; two-week returns (this week and the
  next) to allow a slower reaction; weeks from 2024-06 on, when exposures rise; s(t) times loans
  over assets added as a control. Placebo: next week's shock times exposure in place of this
  week's, which should be about 0. Weeks with the shock in its bottom decile alone are a
  description.
- **Simulation first.** On the real bank-by-week pattern, the real exposure and the real shock:
  returns built from bank effects, a common week shock, a size-tercile factor whose loadings rise
  with exposure, and bank noise that is AR(1), with γ = 0. The test must reject at between 2.5%
  and 8% over 1,000 datasets, and must cover a planted γ at least 90% of the time. Seed 20261129.
  It runs before any real test.

## Do non-traded funds mark the same loan higher? (fixed 2026-11-25, before any mark was compared across fund types)

When we wrote this we had counted the overlaps only: 34 funds under 24 managers, 9 of which run
both a listed and a non-traded fund, and 14,611 borrower-quarters held by both types.

- **Sample.** Loan-quarter rows in the Phase 3 classes, principal above 0, not on non-accrual.
  The mark is fair value over principal, in points of face (times 100).
- **Across managers.** Mark = borrower-by-quarter effect + β·non-traded + error, on
  borrower-quarters held by at least one non-traded fund and at least one listed fund of a
  different manager. Supported if β is above 0 with its whole 95% interval above 0.
- **Within managers.** The same model with manager-by-borrower-by-quarter effects, on the 9
  managers that run both types. The claim is that β is about 0: its 95% interval covers 0 and
  lies inside ±0.5 points of face. This is an equivalence statement, not a test of zero.
- **When the gap is larger.** Across managers, β is split by two interactions, one at a time:
  stressed (the mean mark of the other holders of that borrower-quarter, the fund itself left
  out, is below 90), and the 2026 redemption wave (quarters from 2026-03-31 on; the Congressional
  Research Service dates the redemption restrictions to early 2026, Insight IN12674). Each is
  supported if its interaction is above 0 with its whole interval above 0.
- **Inference.** Wild cluster bootstrap-t by manager, 9,999 draws, Rademacher weights across
  managers and Webb six-point weights within (9 clusters).
- **Robustness, reported, not tests:** borrower-quarters where every holder has one tranche and
  the same lien; the largest manager dropped; marks winsorized at the pooled 1st and 99th
  percentiles (the panel has marks from −585 to 150 points). The mean gap with no effects is
  reported next to the estimates.
- **Simulation first.** On the real holding structure, marks built from borrower-quarter effects,
  manager styles (a manager effect common to its funds) and noise, with no non-traded effect.
  The across test must reject at between 2.5% and 8%, and so must the within test with Webb
  weights at 9 clusters. Each must cover a planted β at least 90% of the time. If the within test
  fails, within is reported as a description only. Seed 20261130.

## The default model and the calibration (fixed 2026-11-21, before the first fit)

- **Steps.** One step is the fund's next filing. The event at horizon k is the loan's first
  non-accrual exactly k filings after t, as in the proposal's equation. So each horizon is a
  one-step hazard with the intensity measured k − 1 steps earlier.
- **Who is at risk.** Accruing at t, and never on non-accrual in that fund before. A loan that
  went on non-accrual and came back can't have a "first" one again, so its later rows are out.
- **Censoring.** A row leaves the horizon-k sample if the event came before step k, or if the
  loan drops off the schedule (or the fund stops filing) before step k. Dropping off includes
  repayment, which is why a "default within k quarters" count would be wrong: it keeps the
  loans that default and drops the ones that repay, so it overstates default at longer horizons.
- **The model.** A logit of the event on log implied intensity, with fund and quarter effects
  and controls for lien (first lien is the base), sector, PIK at t, log principal and vintage.
  Vintage is the year the loan first shows up in that fund's schedule; loans already on the
  book at the fund's first filing get their own level. Intensity is floored at 0.1% a year
  before the log, and rows flagged censored or capped get a dummy each.
- **Standard errors** are clustered by borrower, since the same company sits in several funds.
- **Empty cells.** A fund, quarter or category with no events at a horizon, or with an event on
  every row, can't inform the slope and makes the logit diverge. Its rows leave that horizon's
  fit, and the count is kept.
- **Robustness.** The loan-index total return over the quarter in place of quarter effects;
  dropping loans whose maturity was filled; each recovery on the grid.
- **Calibration.** For each intensity bucket at t: the step hazards for steps 1 to 4, cumulated
  into a survival S(k) by Kaplan–Meier (exits censored), the realized intensity
  λP = −(4/k)·ln S(k), the mean implied intensity of the bucket's rows at t, and their ratio. Intervals come from 1,000 bootstrap draws of whole borrowers (seed 20261124).
- **"Marks move late."** The proposal's check (implied intensity of loans that later default,
  one to four quarters before the flag) conditions on the default, so it falls below 1 almost by
  construction. It's reported as a description only. The test is ex ante: in the buckets at or
  above 16% a year, the ratio is below 1.

## The corporate-bond benchmark (fixed 2026-11-24, before the first fit on real bonds)

- **Which bonds.** The fixed-coupon senior unsecured benchmark bonds in TRACE, January 2014 to
  December 2025. The 2026 Bloomberg weeks are out because the stock data that gives the realized
  rate ends in 2025. Semiannual coupons only, 0.5 to 30 years left, clean price 20 to 150, and a
  screening spread between −100 and 3,000bp (outside that it's a unit slip). Callable bonds stay
  in; most investment-grade calls are make-whole. A sensitivity run keeps non-callable bonds only.
- **One curve per issuer-month.** It uses the issuer's last TRACE week in the month and the bonds
  priced that week, discounted on the Treasury zero curve of that date.
- **Pricing.** Dirty price is clean plus accrued interest, on the half-year coupon grid run back
  from maturity. The value is the bond version of the loan equation: coupons and principal
  weighted by survival, plus recovery of face on a monthly default grid. Recovery is 40% of face
  in the base case, on the same 30 to 70% grid. Moody's puts the US senior unsecured bond
  recovery at $40.6 per $100 on a five-year average (source: raw/quant/survival-corp/default-report-default-trends-global-january-13feb2026-pbc-1472681.pdf,
  Exhibit 42), and its ultimate-recovery study gives 38% (source:
  raw/quant/survival-corp/2006600000428092.pdf, Exhibit 4).
- **The curve.** Intensity is constant on [0, 1), [1, 3) and 3 years and beyond, each between 0
  and 5 a year. It is fitted by least squares on price, each bond weighted by one over its risky
  annuity squared, so errors count roughly in spread terms. A piece that no bond reaches is tied
  to the piece before it, and there are never more free pieces than bonds (one bond gives a flat
  curve). Fits that end on a bound are flagged. The implied intensity to horizon T is the average
  of the curve over [0, T], for T = 1, 3 and 5 years. Piecewise-constant intensity is the
  standard survival-curve scheme, linear in −ln Q(t) between knots (O'Kane 2008, section
  7.4.1), and the risky annuity is O'Kane's risky PV01 (equation 6.3) (source:
  raw/quant/survival-corp/Modelling Single-name and Multi-name Credit Derivatives (The Wiley
  Finance Series) (Dominic OKane) (z-library.sk, 1lib.sk, z-lib.sk).pdf).
- **Credit quality.** The issuer's S&P rating that month, grouped AAA to AA, A, BBB, BB, and B
  and below.
- **Realized intensity.** The benchmark issuers have about one default, so the realized rate
  comes from a model fitted on every listed U.S. common stock by month:
  - a logit of delisting for bankruptcy or distress at month t + j, given the firm is still listed
    at t + j − 1, on covariates at t: 12-month return, 12-month volatility, log size relative to
    the market, and log price capped at $15 (in the spirit of Campbell, Hilscher and Szilagyi
    2008, source: Campbell, Hilscher and Szilagyi (2008), Journal of Finance), winsorized at 1% and 99%;
  - one logit at each lag j = 1, 6, 12, 24, 36, 48 and 60 months, with the hazard interpolated
    linearly on the logit scale in between;
  - survival to T is the product of one minus the monthly hazards, and the realized intensity is
    −ln S(T)/T;
  - SPAC names and firms delisted within three years of listing are out, and other exits and the
    end of the data are censored;
  - bankruptcy alone is the robustness event.
- **Check on that model (reported, not a gate).** Fit through 2019, then score 2020 to 2025: the
  area under the ROC curve at 12 months, and predicted against realized defaults by decile.
- **Ratio.** The mean implied over the mean realized intensity in each cell (pooled, rating
  group, implied-intensity bucket on the loan edges using the 1-year implied intensity, year), at
  1, 3 and 5 years. Intervals come from 1,000 bootstrap draws of whole issuers (seed 20261125).
- **Bond test.** The pooled ratio is above 1, with the whole 95% interval above 1, at each
  horizon.
- **Loans against bonds.** The log of the loan ratio at four quarters minus the log of the bond
  ratio at one year, from the two independent bootstraps. The loan ratio is above the bond ratio
  if the 95% interval of that difference is above 0. The same difference within shared buckets
  is reported too, with the overlap stated.
- **Description only.** Bonds of firms that went bankrupt, 1 to 12 months before the default
  month, next to the loans' marks before the non-accrual flag. Their terms come from the TRACE
  master file, so seniority may be unknown and a missing coupon frequency is read as semiannual.

## Phase 8: disagreement, broader defaults and robustness (fixed 2026-11-25, before any of it ran)

When we wrote this, every earlier phase had run on build 2026-11-25b. For this section we had
looked only at which columns exist (`asset_coverage` in the fund-quarter panel; VIX and CDX HY in
the market panel). No disagreement measure, broader event, shifted maturity or risk-matched cell
had been computed. Settings are in `src/mf772/prereg.py` under "Phase 8". Every item below is
either a test, with its verdict rule, or a description. A robustness row never changes a verdict.
We chose to run all of it. The order is: first what decides the headline or was promised
(sections 1 to 9), then the deeper checks (10), then the rest (11).
Anything unfinished by then is listed as a limit in the report.

### 1. Does disagreement among managers predict default? (the test)

- **Unit.** A borrower at a quarter end held by at least 2 managers, in the Phase 3 loan
  classes with principal above 0. Each manager's mark is the principal-weighted mean over its
  own funds, so two funds of one manager count once.
- **At risk** while no holder has ever flagged the borrower as non-accrual, at this quarter end
  or before.
- **Disagreement D.** The standard deviation of the managers' marks, in points of face.
- **Event.** The first non-accrual flag by any fund holding the borrower, k quarter ends ahead,
  k = 1 to 4, after k − 1 quarter ends with no flag. A flag from a fund that only starts holding
  the borrower then still counts. The borrower leaves the horizon-k sample once no fund holds
  it, as in Phase 3.
- **Model.** The Phase 3 logit hazard (`hazard.fit`) with D, the mean of the holders' log
  mark-implied intensity, the number of managers, lien, sector and log principal of the largest
  holding, and quarter effects. Errors clustered by borrower. Holding the mean intensity makes
  this a test of disagreement beyond the average mark. Changed on 2026-11-26, before any
  outcome was joined (see the change log): the slope is now fitted by Firth's penalized logit
  and its interval comes from resampling whole borrowers.
- **Supported if** the slope on D at k = 1 has its whole 95% interval above 0. Horizons 2 to 4
  are reported.
- **Robustness:** the range (highest minus lowest mark) in place of D; an indicator for D above
  0; the largest manager left out; only borrower-quarters where every manager's mark is at
  least 0.90; two-way clusters (section 4). The share of rows with D = 0 is reported.
- **Simulation first** (seed 20261201, 1,000 datasets) on the real holding structure and
  controls. With a planted slope of 0 the test must reject between 2.5% and 8% of the time;
  with a planted slope its interval must cover it at least 90% of the time. The smallest slope
  detectable at 80% power is reported.

### 2. Broader default events

Non-accrual is the fund's own decision, and loans also fail by being sold or restructured at a
loss. Three more events, each for a loan in a fund:
- **Distressed exit:** the loan is gone from the fund's next filing while the fund still files,
  and its last mark was below 0.90. It is dated at the first filing it is missing from.
- **Distressed switch to payment in kind:** the first quarter the loan pays in kind, with a mark
  below 0.90 that quarter.
- **Broad default:** whichever of non-accrual and the two events above comes first.

Uses:
- **Do marks predict default?** Rerun with the broad event at k = 2 to 4. At k = 1 a distressed
  exit is defined by the very mark that is the regressor, which is mechanical, so k = 1 uses
  non-accrual and the payment-in-kind switch only. Description, next to the Phase 3 test.
- **Is implied default the right size?** The pooled and bucket ratios with the broad event at
  every horizon. We expect realized default to rise and the ratio to fall; both directions are
  reported.
- **Threshold:** 0.80 in place of 0.90.
- **Repayment as a competing risk.** The cumulative incidence of non-accrual (Aalen-Johansen),
  with exits that are not distressed as the competing event, next to the Kaplan-Meier figure
  that treats them as censored. Description.

### 3. Maturity sensitivity

Filled maturities are moved 1 year shorter and 1 year longer and the mark-implied intensity is
solved again. The k = 1 slope and the pooled ratio are reported for each.

### 4. Loan inference

- **Two-way clusters**, by borrower and by fund-quarter, for the Phase 3 slopes and the
  disagreement slope. Description next to the borrower-clustered base.
- **The 2024 Q1 batch.** The number of its first non-accruals that share a fund; the k = 1 slope
  and pooled ratio without that quarter; and the range of both when each quarter is left out in
  turn.

### 5. What the loan ratio is made of

The mark-implied intensity is mostly spread over one minus recovery, so it also holds
prepayment, fees and discounts, and the effect of averaging a convex function. Each variant
below is a description next to the base ratio:
- **Prepayment in the solve.** A constant repayment rate is added to the pricing. It is the
  annualized rate at which accruing loans marked at 0.95 or above leave the schedule, over the
  whole sample. That uses exits of healthy loans, not the default outcome.
- **Fair value over cost** in place of fair value over principal, which takes out the original
  issue discount and fees.
- **A loan's first two quarters left out.**
- **Default probabilities instead of intensities:** implied against realized cumulative
  probability, and the median ratio.
- **Capped rows left out.**
- **Spread part and mark part.** In the Phase 3 logit, the log intensity is split into
  log(spread / (1 − R)) and the rest. Both enter; both slopes are reported.

### 6. Loans against bonds at the same risk (decides how the headline is worded)

The Phase 4 comparison set loans against all bonds. Here they are compared at one year (loans
k = 4, bonds 1 year), within implied-intensity buckets where both markets have at least 500
rows. Bonds are scored two ways: the stock-market default model and S&P's average default rates
by rating (as in the rating check). For loans, the contractual spread over expected loss,
spread / (λP (1 − R)), is shown too.

**The rule for the headline, written now.** The report says "loans are priced closer to their
realized default than bonds" only if the loan-minus-bond log ratio has its whole 95% interval
below 0 in a majority of the overlapping buckets, under both bond scorings. Otherwise it says
the gap can't be told apart from zero once risk is matched.

### 7. Identifying the last piece of a curve

The re-dated ranking test found two fund-quarters whose longest note ended barely past 3 years,
so the curve's last piece was hardly pinned down. Rule, for bonds and for fund notes alike: a
piece is free only if at least one bond reaches at least 1 year past the piece's start;
otherwise it takes the value of the piece before. The bond ratios and the fund-note rank and
lead tests are rerun under this rule as robustness rows; the base results stay the base. The
bond simulation is redrawn from the real issuer-month structures (maturities and coupons,
seed 20261202) and its bias at 1, 3 and 5 years is reported, along with the ratios without fits
that sit at a bound.

### 8. Power behind every null

For every test that isn't supported, the smallest effect detectable with 80% power at the 5%
level: 2.8 times the standard error. Where the interval comes from a bootstrap, the standard
error is the interval width divided by 3.92.

### 9. Many tests at once

A Holm adjustment over the primary tests: marks predicting non-accrual at k = 1; the ratio above
1 and the pre-default ratio; the bond ratio at 3 and 5 years; the breach probability on both
outcomes; the ranking and lead tests; bank returns and bank CDS; and disagreement. The
within-manager fund-type result is an equivalence statement and stays out. Adjusted p-values
sit next to the raw ones. No verdict changes.

### 10. Deeper checks

- **Smoothed marks.** The first-order autocorrelation of quarterly mark changes, pooled over
  loans, and a two-lag moving-average model of each fund's mark-implied return (the
  Getmansky, Lo and Makarov approach; the paper is not in raw/ yet, so it isn't cited). If the
  autocorrelation is above 0 at 95%, the lead regressions are rerun on unsmoothed marks
  (r* = (r − ρ r₋₁) / (1 − ρ)) as a robustness row.
- **Another fund's mark.** For borrowers held by two or more managers: does the other managers'
  mean mark predict this fund's first flag, with this fund's own mark held? And the earliest
  flag across holders as the event.
- **The breach probability's barrier.** The reported asset coverage minus 1.5, which uses fair
  values as the legal test does, in place of the breach probability; a naive distance to default
  (debt vol 0.05 + 0.25 times equity vol); rows whose implied vol is modeled left out; and funds
  whose reported coverage never falls below 2.0 flagged, as a check that the 150% limit applies.
- **Bank shock.** The raw fund-index return with exposure times each index as controls, and the
  orthogonalization fitted on an expanding window, so no week uses later data.
- **Breach-test simulation** with residuals resampled in blocks by fund (seed 20261203).
- **By year:** the loan ratio next to the year's average CDX high-yield spread and VIX, and the
  ratio with each borrower weighted once. Description.

### 11. The rest

- **Pooled loan curves.** In each lien and quarter, one intensity curve on the bond pieces,
  fitted across the loans by weighted least squares on the mark, with the tie and
  identification rules above. The k = 1 slope and the pooled ratio on it are reported.
- **Funds that listed during the sample.** For funds whose listed flag changes, the gap
  between their mark and other managers' marks on the same borrower-quarter, before and after
  listing. Fewer than 3 such funds makes it a description. Randomization inference for the
  across-manager fund-type gap: the non-traded label permuted across managers 9,999 times
  (seed 20261204).
- **The "late marks" claim** is renamed "implied default below realized in the riskiest
  buckets", which is what it tests. A timing test runs only if at least 30 borrowers match a
  bond issuer by name: does the bond's spread change lead the mark change, in the section 1 lead
  form? Below 30, the report states it as a limit.

### 12. Extensions (added 2026-11-26, both exploratory)

- **Recovery the marks imply.** For each loan's first non-accrual (the event the loan ratio
  counts: first flag in a fund, with at least one earlier quarter there, in the Phase 3
  sample's liens), the recovery is the fund's mark in the flagged quarter, fair value over
  principal, with fair value over cost beside it. It is summarised by lien (count, mean,
  median, interquartile range, and a 95% interval from the Phase 3 borrower bootstrap, 1,000
  draws, seed 20261124). The Phase 3 rows are solved again with each lien's measured mean
  recovery in place of the assumed one, and again at each lien's lower and upper bound, and the
  pooled and by-lien ratios are rebuilt with the same bootstrap as Phase 3. Realized default
  does not change. A lien with fewer than 30 flags keeps its assumed recovery, and the table
  says so. A mark in the flagged quarter is a fair value, not a final recovery: if marks are
  slow it is an upper bound. Moody's trading-price and ultimate recoveries are set beside it.
- **The fund as a two-tranche structure.** Each fund-quarter's balance sheet is read as a pool
  of loans with equity taking the first loss and all liabilities above it, so the debt
  attaches at net assets over total assets and detaches at 100%. Pool loss to five years
  follows the one-factor Gaussian copula in the large-pool limit (O'Kane 2008, chapter 16),
  with the pool's default probability 1 - exp(-5 lambda), lambda the fund's principal-weighted
  mark-implied intensity (the Phase 6 `mark_lq`), and loss given default from the assumed
  recoveries by lien, weighted the same way. A second version uses the pooled realized
  intensity at four filings. The debt tranche's expected loss becomes a loss rate per year,
  -ln(1 - expected tranche loss)/5, compared with the fund's own notes, their five-year
  intensity (Phase 6) times 1 - 0.40. Correlation is not measured; it runs on the grid 0, 0.05,
  0.10, 0.15, 0.20, 0.30 and 0.50, and the correlation that matches each fund-quarter's notes
  is solved where one exists. One sensitivity assumes a quarter of the debt is secured and
  ranks ahead of the notes. The large-pool formulas are checked first against a finite pool
  of 2,000 loans simulated with known default probability and correlation (seed 20261207).
  It is a calibration with an assumed input, not a test.

## Simulation seeds

Monte Carlo uses PCG64 with seeds 20261121 (intensity checks), 20261122 (breach checks) and
20261123 (power of the default model), 20261126 (bond curve and realized-hazard checks) and
20261127 (breach-test bootstrap and its simulation check) and 20261128 (the
agreement and lead tests, their bootstraps and their simulation check), 20261129 (the bank
test and its simulation check), 20261130 (the fund-type mark test and its simulation check),
20261201 (the disagreement test's simulation), 20261205 (the disagreement test's borrower
bootstrap), 20261206 (the competing-risk curve for the broader events), 20261202 (the bond simulation on real bond
structures), 20261203 (the breach simulation with fund blocks) 20261204 (randomization
inference over managers) and 20261207 (the large-pool check for the two-tranche reading).

## Change log

- **2026-11-21, payout rate.** The first version set the asset payout rate to the dividend
  yield on the shares. That's a unit error: dividends are about 12% of equity, but equity is
  only about 40% of assets, so the payout on assets is nearer 5%. With the error, the drift was
  about -8% a year, and 7 of 24 funds sat at a breach probability of 1 in at least one quarter.
  We caught it on the first real-data run by looking at the distribution of the breach
  probability alone. No outcome (write-downs, non-accruals) had been joined or looked at. The
  corrected rule is dividend yield times market equity over the solved Merton asset value.
- **2026-11-21, two Phase 3 rules, both before the full run.** (1) My first draft counted
  defaults "within k quarters" and dropped loans that left the schedule. We saw on the event
  counts alone, before any fit, that this keeps defaulters and drops repaid loans, so it
  overstates default at longer horizons. It became the step-k hazard above, which is also what
  the proposal's equation says. (2) The first full run stopped at the third horizon of one
  robustness spec: GSBD had a single row there and it was an event, so its fund effect ran to
  infinity. Levels with an event on every row now leave the fit, the same as levels with none.
  The base slopes for the first two horizons had printed before the stop, and they didn't
  change (1.844 and 1.625 before and after). The rule moved one event at horizon 3.
- **2026-11-24, bond benchmark: three notes, no rule changed.** (1) The simulation check, run
  before any real bond, first scored each issuer's curve one at a time. That failed for the
  1-year piece. The check now scores what the ratio uses, the mean across issuers, and passes at
  3 and 5 years (within 1.3%). At 1 year the mean comes out 20 to 54% too high for low-risk
  issuers at realistic price noise, so the 1-year bond ratio is read as an upper bound
  (`sim_summary.json`). (2) On a timing run over 2016 only, we added a spread-equivalent fit error
  (price error over risky annuity) to the report. It's a statistic, not a filter. (3) The first
  full run printed a pooled loan ratio of 25 in the loans-against-bonds table. That was our code
  asking the loan calibration for step 4 alone instead of cumulating steps 1 to 4. With the
  fix it's 7.1, the Phase 3 number. The bond numbers didn't change.
- **2026-11-24, sources for recovery, no rule changed.** The recovery base values (60, 40 and
  30% for loans; 40% for bonds) now cite Moody's and Chernenko, Ialenti and Scharfstein (see
  Recovery and the bond section). Second lien is still uncited. None of the values moved, so no
  result moves.
- **2026-11-25, second-lien recovery cited, no rule changed.** The 40% second-lien base now cites
  Moody's Corporate Default and Recovery Rates, 1920-2008 (Exhibit 5). Its long-run average is
  50.4%, so 40% is conservative. The value didn't move, so no result moves.
- **2026-11-24, breach test: one data rule, before any outcome was joined.** Building the
  right-hand side, we found that distributions per share are missing from the SEC data in 48 of
  420 fund-quarters, 37 of them for GSBD and PSEC (PSEC pays monthly). Where the SEC field is
  missing, dividend coverage now uses Bloomberg's regular plus special cash dividends with
  ex-date in the quarter. That takes the sample from 215 rows across 17 funds to 235 across 18.
  The same count check showed five funds (CGBD, GSBD, PFLT, SLRC, TRIN) with only 3 to 4 parsed
  loans per filing. The pre-registered 20-loan minimum drops them, and we left it as written.
- **2026-11-25, fund notes: one data rule, before any note curve was fitted.** Some notes have
  both a TRACE and a Bloomberg price in the same week. The rules didn't say which to use. We use
  TRACE, since it records transactions, and Bloomberg otherwise. Written while coding the panel,
  before any note intensity existed.
- **2026-11-25, fund notes: two screens added after the first run.** The first full run
  (kept in `outputs/survival-corps/phase6/first_run/`) had note intensities at the
  5-a-year cap or near 2 for CSWC, HTGC and NMFC, with price errors up to 40 points. Two causes:
  - Eleven notes are quoted per $25 of face (exchange-listed baby bonds) or per $1, not per
    100. Their prices of about 25 passed the 20-to-150 screen and priced as deep distress.
    Rule: a note whose median price is below 40 is out.
  - A few TRACE prints can't be straight bonds, like HTGC's 427096AB8 at 130 with a 6% coupon
    and a 7.6% yield (a convertible). Rule: a TRACE row whose price differs from the price its
    own yield implies by more than 5 points is out. Rows without a yield can't be checked and
    stay in.
  We didn't apply the second rule to Bloomberg rows. In the 4,301 weeks where both sources price
  the same note, Bloomberg's price is within 1 point of TRACE's 97.6% of the time, but its yield
  is off by more than 25bp 12.6% of the time. So Bloomberg's yield field is the unreliable one,
  and a yield screen would throw out good prices. The screens now run before the same-week
  dedupe, so a bad TRACE print falls back to the Bloomberg price for that week.
  The first run's base results, all not supported, were: rank correlation notes against breach
  −0.01 (p 0.52), notes against marks −0.04 (listed, p 0.60) and 0.05 (all, p 0.38), breach
  against marks 0.16 (p 0.17). Lead coefficients at one quarter were −0.0026 (−0.0055 to 0.0002)
  for notes and 0.052 (−0.010 to 0.113) for breach. The rules were changed because the prices
  were in the wrong units, not because of these numbers, and both runs are reported.
- **2026-11-25, fund-type test: one count corrected, no rule changed.** The section first said
  the across-manager test has 24 clusters. Built (before any mark was compared), the across
  sample has 2,831 borrower-quarters under 15 managers, because a borrower-quarter only counts
  when a listed fund of a different manager holds it too. Clustering is still by manager with
  Rademacher weights, and the simulation gate runs on that sample.
- **2026-11-25, fund-type test: the across-manager inference failed its gate, changed before
  any real estimate.** With the pre-registered unrestricted wild cluster bootstrap by manager,
  the across-manager test rejected a true zero 22.3% of the time over 1,000 simulated datasets,
  and covered a planted 1-point gap 77.7% of the time (`marks_sim_checks_unrestricted_failed.csv`).
  The within-manager test passed (7.6% and 92.4%). The cause is the holding structure: nine
  managers hold every non-traded row, and four of them (Blue Owl, Blackstone, Morgan Stanley,
  HPS) are almost all non-traded, so the indicator is close to a manager trait over a handful of
  large clusters. The across-manager test now uses the null-imposed wild cluster bootstrap
  (Webb weights, by manager), with the interval from inverting the test. It must pass the same
  gate. If it doesn't, the across-manager estimates are reported as a description only, with
  no claim of significance either way. The simulated manager styles are unchanged. No real mark
  had been compared across fund types when this was written.
- **2026-11-25, fund-type test: the across-manager gate failed again, so it is description
  only.** With the null-imposed bootstrap the across-manager test rejected a true zero 21.5% of
  the time and covered the planted gap 78.5% of the time over 1,000 datasets. Under the rule
  written in the entry above, the across-manager estimates (base, stressed loans, redemption
  wave) are a description with no significance claim. The within-manager test passed and stays
  a test. This was decided before the real run.
- **2026-11-25, borrower names and sectors: a data correction, no rule changed.** An audit of the
  name matching found that the borrower key read
  a schedule heading as the company in fifteen funds. In six of them, and in some HTGC filings, a
  book of 127 to 336 loans became 1 to 5 "borrowers". The build also dropped every key under
  four characters (6,507 positions), and a tranche number written onto the name ("Zendesk Inc 1")
  split one borrower into several. For MFIC, ADS and CCAP the sector was read from the
  legal-name column. All four are fixed in `src/mf772db/borrower.py` and
  `src/mf772db/loans.py`, with 40 tests. A hand check of 200 cross-manager matches on
  the new keys found no clearly different firms and 4 unclear pairs (at most 2%).
  - The database was rebuilt as tag 2026-11-25. Panels that don't read loans (banks, bonds,
    fund prices and notes, market) are byte-identical to 2026-11-21. The old panels and outputs were
    kept for comparison and are not in this repository.
  - Borrower-quarters go from 102,197 to 112,397, first non-accruals from 470 to 543, and
    borrower-quarters held by two or more managers from 8,751 to 13,512.
  - The rules are unchanged. Every phase that reads loans was rerun, each simulation gate first.

  | Result | Before (2026-11-21) | After (2026-11-25) | Verdict |
  |---|---|---|---|
  | Marks predict non-accrual, slope at 1 quarter (se) | 1.844 (0.086) | 1.885 (0.092) | unchanged |
  | Same, at 4 quarters | 1.357 (0.108) | 1.347 (0.115) | unchanged |
  | Rows in that test | 71,105 | 81,058 | |
  | Implied over realized default, 1 quarter (95% interval) | 8.34 (7.37 to 9.43) | 8.05 (7.18 to 9.15) | unchanged |
  | Same, 4 quarters | 7.14 (6.28 to 8.12) | 7.04 (6.25 to 8.16) | unchanged |
  | Later defaulters' rows, 1 quarter before | 365 | 420 | |
  | Loans against bonds, pooled log difference at 1 year | −0.926 | −0.940 | unchanged (loans below bonds) |
  | Breach test sample | 235 rows, 18 funds | 297 rows, 22 funds | |
  | Breach probability on write-downs (95% interval, p) | 0.299 (−0.092 to 0.691, 0.122) | 0.301 (0.029 to 0.573, 0.031) | **now supported** |
  | Breach probability on new non-accruals (95% interval, p) | 0.0146 (0.0009 to 0.0282, 0.042) | 0.0063 (−0.0053 to 0.0179, 0.249) | **now not supported** |
  | Rank agreement, mean rho, measures 1 to 3 (p) | 0.054 (0.37), 0.105 (0.21), 0.165 (0.17) | 0.032 (0.42), 0.106 (0.20), 0.186 (0.14) | unchanged nulls |
  | Fund-type gap within managers, points (95% interval) | −0.02 (−0.17 to 0.12) | +0.02 (−0.09 to 0.14) | unchanged, inside ±0.5 |
  | Same across managers, description only | −0.02 (−0.45 to 0.43), 8,433 rows | +0.11 (−0.23 to 0.45), 16,417 rows | |
  | Single tranche, same lien, within managers | −0.060 (−0.112 to −0.007) | +0.017 (−0.108 to 0.143) | the earlier hint is gone |
  | Bank returns and bank CDS | unchanged files | unchanged files | |

  The across-manager simulation gate still fails (size 19.7%, was 21.5%), so that comparison stays
  a description. The breach test is the one result whose verdicts moved. Its four new funds are
  CGBD, GSBD, PFLT and SLRC, four of the five the entry of 2026-11-24 found with "3 to 4 parsed
  loans per filing". Their median loans per filing went from 2 to 18 to between 101 and 164. The
  fifth, TRIN, now parses to about 105 loans per filing but stays out under the existing rule:
  its schedule names no lien class ("Secured Loan", "Equipment Financing"), so every TRIN loan is
  lien "other", and the loan tests take only the named liens. The two verdicts swap, so the write-up reports
  both runs and doesn't rest on either one. The audit's filing-date fix for this test comes next
  and may move it again.
- **2026-11-25, filing dates: a data correction for the breach test and a rule change for the
  note window, after a run.** An independent code audit (major 1)
  found two problems. The breach probability was solved with market cap and implied vol at
  quarter end, but debt, liabilities and NAV only become public at the SEC filing. And the note
  prices in the ranking test came from the 4 weeks to quarter end, while the marks they're
  compared with are published a median 41 days later. Checking this turned up a third problem:
  the fund-quarter panel's `filed` was wrong for 91 of 655 rows. For early-2022 quarters it was a
  comparison column in a filing a year later, up to 495 days after quarter end.
  - **Database (tag 2026-11-25b).** `filed` is now the 10-Q or 10-K schedule filing (533 rows).
    Without one, it's the SEC facts date when that is within the latest SEC deadline (33 rows),
    and the deadline itself otherwise (89 rows). The deadline is 45 days after a quarter and 90
    after the fund's fiscal year end. The new column `filed_source` says which. Only
    `fund_quarter` and the equity-model CDS column of `fund_week` changed. That column feeds no
    test. The old panels and outputs
    were kept for comparison and are not in this repository.
  - **Breach test: a data correction.** The rule already said "a listed fund at filing t". The
    market inputs (price, market cap, implied vol, dividend yield, put-skew vols, the 1-year
    rate) are now taken as of the filing date. P/NAV is the price at filing over NAV per share
    at period. The quarter-end version is kept (`fund_quarter_breach_qe.csv`) and reproduces
    the previous run exactly.
  - **Ranking test: a rule change.** The rule said notes "in the 4 weeks up to the quarter end".
    It now reads "in the 4 weeks before the filing". The breach probability is the filing-dated
    one, and the marks stay at period t, which became public at that filing. The quarter-end
    version is kept as a row and reproduces the previous run exactly.

  | Result | Quarter end (run of 2026-11-25) | Filing date (2026-11-25b) | Verdict |
  |---|---|---|---|
  | Breach test sample | 297 rows, 22 funds | 302 rows, 22 funds | |
  | Breach on write-downs (95% interval, p) | 0.301 (0.029 to 0.573, 0.031) | 0.138 (−0.168 to 0.444, 0.350) | **now not supported** |
  | Breach on new non-accruals | 0.0063 (−0.0053 to 0.0179, 0.249) | 0.0039 (−0.0073 to 0.0152, 0.438) | not supported |
  | Breach probability, fund-quarters solved or at barrier | 420 of 435 | 451 of 458 | |
  | Rank, notes against breach (the test) | 0.134 (p 0.16) | 0.164 (p 0.12) | unchanged null |
  | Rank, notes against marks, listed / all; breach against marks | 0.032, 0.106, 0.186 | 0.046, 0.141, 0.168 | unchanged nulls |
  | Notes → marks, 1 quarter (the test) | −0.60 (−1.68 to 0.47) | −0.010 (−0.039 to 0.020) | unchanged null |
  | Breach → marks, 1 quarter | 0.054 (−0.003 to 0.111) | −0.025 (−0.059 to 0.008) | unchanged null |
  | Marks → notes, 1 quarter (reverse) | 0.039 (0.025 to 0.054) | −0.011 (−0.054 to 0.032) | **no longer significant** |

  The reverse result turns on two fund-quarters, BBDC and MAIN at 2025-12-31. Before the filing
  their longest note is about 3.0 years from maturity, so the curve's last piece is unidentified
  and the 5-year intensity comes out at 52% and 31% (9.9% and 4.8% at quarter end). A diagnostic
  that sets intensities above 0.2 missing gives 0.015 (0.002 to 0.028, p 0.014) for marks →
  notes (`phase6/h5_lead_diag_two_fits_dropped.csv`). We chose that cut after seeing the rows, so
  it's reported beside the result, never in its place. A rule for identifying the last piece
  goes into the pre-registration before any further note run.
- **2026-11-25, bond benchmark intervals: a method fix, no rule or estimate changed.** An independent
  audit (major 2) found that the bond-ratio bootstrap resampled bond issuers but held the
  all-firm default model fixed, so its intervals left out that model's uncertainty. Each draw
  now reweights every CRSP firm (multinomial) and moves the seven lag logits by one Newton step
  from the full fit, with firm score sums and Hessians (`src/mf772/hazboot.py`). The
  same weights drive the bond sums, and the winsor bounds stay fixed. Checked against 20 full
  refits on the same weights (`phase4/hazboot_check.csv`): correlation 0.9995, standard
  deviations 0.66 and 0.67. Point estimates are unchanged.

  | Result | Model held fixed | Model refitted in each draw |
  |---|---|---|
  | Bond ratio, 1 year (95% interval) | 18.0 (15.6 to 21.1) | 18.0 (13.2 to 23.9) |
  | Bond ratio, 3 years | 4.9 (4.4 to 5.5) | 4.9 (3.9 to 6.1) |
  | Bond ratio, 5 years | 6.7 (6.3 to 7.3) | 6.7 (5.5 to 8.1) |
  | Loans against bonds, pooled log difference | −0.94 (−1.14 to −0.75) | −0.94 (−1.24 to −0.62) |

  Every interval in every Phase 4 table stays above 1, and loans stay below bonds. No verdict
  changed.
- **2026-11-25, bank test: an unbacked number saved, no rule changed.** The Phase 7 README said
  clustering by bank alone would reject a true zero 40% of the time, but no saved file had it.
  The simulation now also runs a bank-clustered bootstrap, with the same seed and no extra random
  draws, and saves it as a third, non-gating row of `phase7/banks_sim_checks.csv`: 35.9%. The two
  gate rows are byte-identical, and so is every result file.
- **2026-11-26, disagreement test: the ordinary logit failed its gate, changed before any
  outcome was joined.** Over 1,000 simulated datasets on the real holdings (about 57 events
  each), the pre-registered logit with borrower-clustered errors rejected a true zero 7.1% of
  the time (passes) but covered a planted slope only 85.4% of the time (needs 90%). The
  smallest detectable effect was an odds ratio of 1.20 per SD of D
  (`phase8/disagree_sim_checks_logit_failed.csv`). A diagnostic on 300 simulated datasets, not
  saved as a result, showed why: the mean slope was 0.164 against 0.146 planted (12% too high),
  and the mean standard error was 0.021 against a true spread of 0.025 (about 15% too small).
  This is the small-sample bias of a logit with rare events. The new inference: the slope on D
  comes from Firth's penalized logit (Jeffreys-prior penalty), with the same controls, and its
  95% interval is the percentile interval over 999 resamples of whole borrowers with
  replacement (seed 20261205). Supported if the whole interval is above 0. The gate is the same
  (1,000 datasets, seed 20261201, size 2.5% to 8%, coverage at least 90%), checked by the
  warp-speed method (Giacomini, Politis and White 2013): each dataset gets one Firth fit and one
  borrower resample. The interval in each dataset is its estimate plus the 2.5% and 97.5%
  quantiles of (resample minus estimate) pooled over all datasets. As a cross-check that does
  not gate, 100 datasets get a full 199-resample bootstrap. The smallest detectable slope is 2.8
  times the pooled resample SD. The ordinary logit with clustered errors is kept as a reported
  row. Two-way clusters cannot be done with a borrower resample, so that row stays an ordinary
  logit. Written before the rerun: if this gate also fails, the disagreement estimates are
  reported as a description with no significance claim either way.
- **2026-11-26, disagreement test: a fitting fix, the gate rerun, no rule changed.** The first
  Firth gate passed (size 4.0%, coverage 94.1%, smallest detectable odds ratio 1.25 per SD of D;
  the full-bootstrap cross-check gave 7.4% and 94.7% on 94 datasets). But 1 of the 1,000
  datasets and 6 of the 100 cross-check datasets failed. In a borrower resample that comes close
  to separating events from non-events, a full Newton step went so far that the weights
  p(1 − p) fell to zero and the next step hit a singular matrix. The fitting loop also accepted
  the last halved step even when it did not improve the penalized likelihood. The fit now caps
  each step at 5 per coefficient (as the R package logistf does), refuses any step that does
  not improve the penalized likelihood, and drops collinear columns (pivoted QR) as it already
  dropped levels missing from a resample. Dropping collinear columns turned out not to be the
  cause; a first rerun with only that change gave the same 1 and 6 failures. A resample whose
  disagreement column would be dropped gives no slope, and is counted. The gate was rerun with
  the same seed before any outcome was joined, and that rerun is the one reported.
- **2026-11-26, broader events: how the written rule is applied.** Written before any broader
  event was built. We counted exits and payment-in-kind switches in the loan panel and compared
  none of them to a mark. There are 7,185 exits (another 8,435 rows sit at a fund's last filing,
  where an exit can't be seen) and 1,144 first switches to payment in kind; 1,003 loans pay in
  kind from their first quarter. 1,018 of the 7,185 exits come back in a later filing of the
  same fund, which the rule as written doesn't address. How the rule is applied:
  (1) An exit is any absence from the fund's next filing, as written; that is the base. A
  second version counts only exits that never come back, and treats a return as a gap that
  censors, as in Phase 3. Both are reported. (2) The switch to payment in kind is the first such
  quarter after at least one cash-pay quarter in that fund, so a loan that pays in kind from its
  first quarter never switches. It counts if that quarter's mark is below the threshold.
  (3) Steps are the fund's filings, as in Phase 3. An exit is dated at the first filing the loan
  is missing from, one step after its last row, and counts there although the loan has no row.
  (4) A loan is at risk until its first event in the set being used. At one step the set is
  non-accrual and the switch, and every exit censors as in Phase 3; at two to four steps it is
  all three events. (5) The rerun of "do marks predict default" uses the Phase 3 base model and
  estimator (ordinary logit, borrower clusters), since it is a description placed next to
  Phase 3. (6) The competing-risk curve: the event is non-accrual, the competing event is an
  exit whose last mark is at or above the threshold, and a distressed exit or a fund's last
  filing censors. A second version lets every exit compete. Both are pooled over at-risk
  loan-quarters for steps 1 to 4, with 1,000 resamples of whole borrowers (seed 20261206). The
  ratio tables reuse the Phase 3 seed 20261124, so each draw matches its Phase 3 draw.
- **2026-11-26, maturity sensitivity: how the rule is applied, and one added row.** Written
  before any intensity was solved again. Counting rows only, 137 of the 94,702 loan-quarters
  with a solved intensity have any filled maturity, so the rule as written can barely move the
  results. It runs as written: each filled tranche maturity moves 1 year shorter or longer, and
  the loan's principal-weighted maturity is rebuilt from its tranches. Added, as a description
  that decides nothing: every maturity moved by 1 year, filled or not. A stated maturity is a
  contract date, and loans are often repaid before it, so this row is the one that measures how
  much the maturity matters. In every version the sample stays the Phase 3 sample. A shifted
  maturity below one quarter is set to one quarter, and the count of such rows is reported. The
  model, recovery, curve and solver are the Phase 3 ones. As a check, rebuilding with no shift
  must give the Phase 3 maturities and intensities exactly. The reported numbers are the
  one-filing slope (Phase 3 base model) and the pooled ratio at one to four filings (Phase 3
  seed 20261124).
- **2026-11-26, loan inference: how the rule is applied.** Written before any slope or ratio in
  this section was computed. Counting first non-accruals by filing date and fund only (no mark
  joined): the batch the audit named sits in the 2024-06-30 filings, 76 first flags, 42 of them
  at one fund (ADS). Those are the one-filing events of the loan rows dated 2024-03-31, which is
  how Phase 3 labels quarters, so "that quarter" means the rows dated 2024-03-31, as in the
  Phase 3 by-quarter table. How the rule is applied: (1) Two-way clusters use borrower and
  fund-quarter (fund ticker with row date), for every Phase 3 slope specification at one to four
  filings, by the Cameron, Gelbach and Miller formula that statsmodels implements. (2) The
  disagreement unit is a borrower-quarter held by several funds, so it has no single
  fund-quarter. Its second dimension is the quarter, which contains every fund-quarter; that row
  already sits in the Phase 8 disagreement table and is reported from there, not rerun.
  (3) The batch count is the number of the 2024-03-31 rows' one-filing events in each fund.
  (4) "Without that quarter" drops the rows dated 2024-03-31 from both the one-filing slope and
  the pooled ratio at one to four filings. The rows of earlier quarters keep their later steps,
  as the rule says nothing about them. (5) Leave-one-out drops each row date in turn, for the
  same two numbers, and reports the range. Ratios use the Phase 3 seed 20261124 and 1,000
  resamples, so each run matches Phase 3 draw for draw. All of this is description; no verdict
  changes.
- **2026-11-26, loans against bonds at the same risk: how the rule is applied, and one fix.**
  Written before the S&P-scored comparison or any new interval was computed. Counting rows only:
  the buckets with at least 500 rows in both markets are the 0 to 0.5%, 2 to 4% and 4 to 8%
  buckets (loans 757, 539 and 7,647 rows; bonds 8,205, 2,842 and 926 issuer-months, of which
  7,526, 2,554 and 828 carry an S&P rating). The Phase 4 loan-against-bond table, published
  before this rule was written, already shows these buckets under the stock-market model, and
  it has a flaw this section fixes: it drops a bootstrap draw whose loan resample has no event,
  where the loan ratio is unbounded. In a bucket with one event, as the lowest one has, that is
  about a third of the draws, all from the top of the distribution, so the interval is too
  narrow on the side the rule reads. How the rule is applied: (1) Rows are the rows each
  market brings to the bucket, loans as at-risk loan-quarters (as in Phase 4), bonds as
  issuer-months at base recovery that the scoring can score. A bucket is in if both counts
  reach 500 (prereg.RISK_MATCH_MIN_ROWS). (2) A loan draw with no event gives a loan-minus-bond
  log ratio of plus infinity, and it stays in the draws. A draw that is undefined for another
  reason is counted and reported. (3) Stock-market scoring: the Phase 4 bond draws, with the
  realized-default model refitted in each draw (seed 20261125), rebuilt from the saved issuer-
  month panel; as a check, the bucket ratios must equal the Phase 4 table. (4) S&P scoring:
  each rated issuer-month gets the 1-year intensity of its rating group from the Phase 4 rating
  check (the same S&P table, two-grade groups averaged); unrated issuer-months leave this
  scoring. The rates are published constants, so the interval resamples issuers only (seed
  20261125). (5) Loan draws are the Phase 3 ones (seed 20261124), independent of the bond draws,
  as in Phase 4. (6) "Majority" means more than half of the buckets that are in. The headline
  rule reads each scoring's count of buckets whose whole interval is below 0. (7) The loans'
  spread over expected loss is, per bucket, the mean of spread / (1 - R) over at-risk rows
  divided by the realized 1-year intensity, with the Phase 3 borrower bootstrap. It is a
  description, and it enters no rule.
- **2026-11-26, power behind every null and the Holm adjustment: how the rule is applied.**
  Written before any minimum detectable effect, new p-value or adjusted p-value was computed.
  We had read only which p-values and intervals the earlier phases saved. How the rule is
  applied: (1) The Holm family is the 13 primary tests the section names: marks predicting
  non-accrual at one filing; the pooled loan ratio above 1 at four filings; "marks move late"
  (section "The default model and the calibration": every cell at or above 16% a year below 1),
  which is the test that replaced the pre-default description, so it stands for "the pre-default
  ratio"; the bond ratio above 1 at 3 and at 5 years; the breach probability on each of its two
  outcomes; the ranking test on the claim's pair (notes against breach); the lead test at one
  quarter for each market measure (notes, breach), two tests; bank returns; bank CDS; and
  disagreement at one quarter. (2) Each test's p-value is the one its phase saved: the Wald p of
  the borrower-clustered logit; the symmetric wild-bootstrap p; the permutation p; the
  borrower-resample p. The three ratio tests saved intervals only, so their p-value is computed
  from their own bootstrap draws, rebuilt with the phase's seed (loans 20261124, bonds 20261125),
  as min(1, 2(1 + c)/(B + 1)), where c counts draws on the far side of 1 from the hypothesis.
  The "marks move late" test needs all 8 cells, so its p-value is the largest of the 8 cell
  p-values (an intersection-union test). As a check, the rebuilt draws must give the saved
  ratios. (3) Holm is the step-down adjustment at family size 13. (4) Power: every primary test
  that isn't supported gets 2.8 standard errors, in the units of its estimate. Every one of
  them has a bootstrap interval, so the standard error is the
  interval width over 3.92 throughout; ratio tests are read on the log scale. Phase 5 already
  reported 2.8 clustered standard errors, and that number stays next to the new one. The
  ranking test's interval is the whole-fund bootstrap of the mean correlation. The two
  secondary ranking pairs, the loans-against-bonds comparison (pooled, and the risk-matched
  buckets of section 6) and the lead regressions at two quarters get the same number as
  description. An interval with an unbounded end has no minimum detectable effect, and the row
  says so. No verdict changes.
- **2026-11-26, what the loan ratio is made of: how the rule is applied.** Written before any
  variant intensity, ratio or slope was computed. We counted rows and computed the repayment rate
  only, which uses exits of healthy loans and no default outcome. How the rule is applied:
  (1) *Repayment rate.* Over every derived loan-quarter that is at risk (accruing, never on
  non-accrual before), marked at 0.95 or above, with a known next filing: 4,789 of 76,243 leave
  the fund's next schedule, 6.28% a filing, or 0.259 a year as −4 ln(1 − 0.0628). An exit here
  is any absence, so sales and refinancings count as repayment; that overstates the rate, and it
  is stated as a limit. (2) *Repayment in the solve.* The loan repays at par at a constant rate
  π = 0.259, independent of default. Coupons and the maturity payment are weighted by
  exp(−(h + π)t); on the monthly grid, a step's leaving probability is split into default,
  share h / (h + π), paid at recovery, and repayment, share π / (h + π), paid at par. At π = 0
  this is the Phase 3 equation exactly, which is checked. Same curve, recovery, maturity, bounds
  and censoring rule as Phase 3. (3) *Fair value over cost.* The loan-quarter's summed fair value
  over its summed cost replaces fair value over principal as the mark; spread, maturity and
  recovery are unchanged. Rows whose value is 0 or below stay in, capped, as in Phase 3.
  (4) *First two quarters.* A row is out if it is among the loan's first two rows in that fund
  (`q` below 2), except loans already on the book at the fund's first filing, whose first
  quarters fall before the data: 13,187 rows out. The literal reading, every row with `q` below
  2 (20,359 rows), is a second row. (5) *Probabilities.* At each horizon, the mean implied
  probability 1 − exp(−λQ k/4) over the realized 1 − S(k); and the weighted median of the rows'
  λQ over the pooled λP(k), with the bootstrap weights applied to rows. (6) *Capped rows out:*
  222 rows. (7) *Spread part and mark part.* x = log max(λQ, 0.001) is split into
  log(spread / (1 − R)) and the remainder; both enter the Phase 3 base logit, at one to four
  filings, borrower clusters. (8) Every ratio uses the Phase 3 seed 20261124 and 1,000 borrower
  resamples, pooled at one to four filings and by bucket at four (buckets on each variant's own
  intensity). Variants that change the intensity also get the one-filing slope. All description.
- **2026-11-26, identifying the last piece of a curve: how the rule is applied.** Written before
  any curve was refitted under the rule or any ratio, rank or lead statistic was recomputed. We
  counted bond maturities only: of 29,722 bond issuer-months, 127 lose a free piece under the
  rule (19 go from 2 pieces to 1, 108 from 3 to 2); of 440 fund-quarters with notes, 22 do
  (3 and 19). How the rule is applied: (1) Pieces start at 0, 1 and 3 years. The first piece is
  always free. The second is free if the longest bond has at least 2 years left, the third if it
  has at least 4 (prereg.CURVE_ID_REACH_Y = 1). There are still never more free pieces than
  bonds. A fit whose free pieces don't change is the same fit, so only the changed curves are
  refitted, and the code checks that a refit of an unchanged curve gives the Phase 4 numbers.
  (2) Bonds: the Phase 4 pooled ratio at 1, 3 and 5 years and the ratio by rating group are
  rerun with the realized-default model refitted in each draw (seed 20261125), at base
  recovery. (3) Fund notes: the Phase 6 base rank test (all four pairs) and lead test (both
  market measures, one and two quarters) are rerun with every note curve fitted under the rule.
  (4) Fits at a bound: the bond pooled ratio without issuer-months whose fit ends on a bound,
  under the Phase 4 rule and under this one. (5) Simulation (seed 20261202): from each rating
  group's base-recovery issuer-months, 200 are drawn with replacement, keeping their bonds'
  maturities and coupons and the zero curve of their week. Prices come from each of the three
  Phase 4 curve shapes with clean-price noise of 0, 0.03 and 0.10 points, and are fitted under
  both rules. Reported: the mean relative bias and the median absolute relative error of the
  implied intensity at 1, 3 and 5 years, by rule, group, shape and noise, and separately for the
  draws whose free pieces the rule changes. No gate; all description.
- **2026-11-26, deeper checks: how the rule is applied.** Written before any of section 10 ran.
  We had read only code and column names. All of it is description or robustness; no verdict
  changes. (1) *Smoothed marks.* A loan's mark change is its mark at a filing minus its mark at
  the fund's previous filing, over the derived loan rows. The autocorrelation is the OLS slope of
  a change on the loan's previous change, over loans with three consecutive filings, with
  borrower-clustered errors; the Pearson correlation is reported next to it. The fund series for
  the moving-average model is the Phase 5 matched-loan mark return (minus the raw write-down,
  per unit of par) for funds with at least 12 consecutive filings, fitted as an MA(2) with a
  constant by maximum likelihood. Reported per fund: the weights θ0, θ1, θ2 scaled to sum to 1,
  and their sum of squares. If the slope's 95% interval is above 0, the fund's change in
  mark-implied intensity is unsmoothed as (d − ρ d₋₁)/(1 − ρ) with ρ that slope, within runs of
  consecutive quarters (the first change of a run drops), and the Phase 6 base lead regressions
  rerun on it. (2) *Another fund's mark.* Phase 3 rows whose borrower is held that quarter by at
  least one other manager. The other managers' mark is the mean over those managers of each
  one's principal-weighted log intensity (the section 1 manager collapse). It enters the Phase 3
  base logit with the row's own log intensity, at one to four filings, borrower clusters, with
  this fund's first flag as the event. Then the same with the first flag by any holder as the
  event (the section 1 borrower event), rows already flagged by a holder out. (3) *Barrier.* The
  Phase 5 base design, rows and wild cluster bootstrap (9,999 draws, seed 20261127), both
  outcomes, with the breach probability replaced by: reported asset coverage minus 1.5 (a
  larger margin should mean smaller losses, so the expected sign is negative); a naive breach
  probability with assets at market value of equity plus liabilities, asset vol (E σE + L
  (0.05 + 0.25 σE)) / (E + L), the same payout, barrier, rate and first-passage formula; the base
  breach probability without rows whose equity vol is the modeled implied vol; and the base
  without funds whose reported coverage is never below 2.0 in the panel, which are listed.
  (4) *Bank shock.* The Phase 7 base design and bootstrap, both outcomes, with the shock replaced
  by: the raw fund-index return in SD units, with exposure times each of the S&P 500, bank and
  regional-bank weekly returns as controls; and the orthogonal shock refitted each week on all
  weeks up to and including it, from the 52nd week on, scaled by the SD of its residuals to
  date (earlier weeks out). (5) *Block simulation* (seed 20261203, 1,000 datasets, 999 bootstrap
  draws): each outcome's residuals from its Phase 5 base fit; in each dataset every fund gets the
  time-ordered residuals of a fund drawn with replacement, cycled or cut to its length; the
  outcome is a planted effect times the breach probability plus those residuals. Planted 0 must
  be rejected between 2.5% and 8% of the time; a planted effect equal to the outcome's Phase 5
  minimum detectable effect must be covered at least 90% of the time. If it fails, the report
  says the Phase 5 intervals are suspect. (6) *By year.* The pooled table by calendar year of the
  row date, next to that year's mean CDX high-yield 5-year spread and VIX close; and pooled and
  by year with each row weighted by one over the number of the borrower's rows in the cell, so
  each borrower counts once (weights enter every sum of the Kaplan-Meier table; the borrower
  bootstrap is unchanged, seed 20261124).
- **2026-11-26, the rest (section 11): how the rule is applied.** Written before any of section
  11 ran. We had counted three things and compared no mark to any outcome or bond price. One fund
  (MSDL) changes its listed flag in the panel, from 2024-03-31. A plain name match (the borrower
  key against the TRACE issuer name under the same normalizer, `borrower._norm`) gives 32
  borrowers with a bond spread in a quarter they are held; most are public-company notes held by
  one fund or rows seen in a single quarter. And the across-manager sample has 23 managers: 13
  listed only, 1 non-traded only, 9 with both types. (1) *Pooled curves.* Rows: the Phase 3
  at-risk rows. Cell: lien by quarter. Value: the Phase 3 loan equation (same curve, coupons,
  monthly default grid, base recovery by lien) with h piecewise constant on [0, 1), [1, 3) and
  [3, ∞) years. Fit: least squares on the mark, each loan's residual divided by its risky
  annuity at its own flat intensity (as for bonds), h in [0, 5], the tie rule with the section 7
  reach of one year on the cell's maturities and never more free pieces than loans. The pooled
  intensity at k filings is the curve's average over the first k quarters; every row of a cell
  gets its cell's value. Reported: per cell the pieces, loans, free pieces, whether a piece sits
  at a bound and the price error in points; the pooled ratio table at each k on its own
  horizon's value (seed 20261124, 1,000 borrower draws); and the k = 1 Phase 3 base logit with
  the log pooled intensity in place of the row's own, without the censored and capped dummies
  (they describe the row's own solve). Because lien and quarter effects stay in, that slope is
  identified only from lien-by-quarter variation, and the report says so. (2) *Listing.* MSDL's
  rows in the fund-type sample (accruing, Phase 3 classes, a mark). Gap: MSDL's mark minus the
  mean mark of other managers' holders of the same borrower-quarter, in points of face, on
  borrower-quarters with at least one such holder. Before is 2023-03-31 to 2023-12-31, after is
  from 2024-03-31. Reported: the mean gap before and after and their difference by OLS with
  borrower clusters, then the difference with borrower effects (borrowers seen in both periods).
  One fund, so a description. (3) *Randomization inference.* The Phase 7 across-manager sample
  held fixed. The unit is a manager's side: a one-type manager is one unit, a two-type manager
  is two (its non-traded funds and its listed funds), 32 units of which 10 are non-traded. The
  non-traded label is permuted across the 32 units 9,999 times (seed 20261204); a row takes its
  unit's label. Statistic: the OLS coefficient on non-traded after absorbing borrower-quarter
  effects, as in Phase 7. A cell whose permuted labels are all equal adds nothing. Reported: the
  one-sided p, (1 + count of draws at or above the observed) / 10,000, and the two-sided p on
  absolute values. Permuting single managers only would leave 14 units with one non-traded,
  14 possible draws, which is why the sides are the unit. (4) *Timing test count.* A borrower
  counts toward the 30 only if it can enter the lead form: its normalized key equals a TRACE
  issuer's, it has a row in the Phase 3 classes at two consecutive filings of one fund (a mark
  change), and the issuer has a bond spread in the two quarters before the later filing (a
  lagged spread change). The plain count of 32 is reported next to it, with every matched name
  listed. We chose this reading after seeing the plain count; the report says that. Below 30,
  the timing test does not run and the report states it as a limit. (5) *The rename.* The
  report calls the Phase 3 bucket claim "implied default below realized in the riskiest
  buckets". Phase 3 output files keep their labels so they stay byte-identical.
- **2026-11-26, pooled curves: a second weighting, after seeing the fits and before any outcome.**
  The first run of item (1) was stopped inside the curve loop, before any ratio or logit was
  computed. Weighting each residual by the loan's risky annuity at its own flat intensity gives
  the capped rows (intensity 5) an annuity near 0.1 against a median of 3.1, so a few hundred
  distressed loans set the curve: in first lien at 2025-06-30 the fit misses the marks by 37
  points on average (1-year piece 1.88, middle piece at the bound of 5). With every loan's annuity
  taken at zero intensity (the risk-free annuity, which still turns a price error into a spread
  error) the same cell misses by 0.2 points on average, 1-year piece 0.29. Both are reported: the
  written weighting as "as written", the second as "annuity at zero intensity", and the report
  reads the second, saying why. Nothing else changes.
- **2026-11-26, disagreement gate: the coverage draw gets the borrower effect too, after the
  end-of-study audit and before any rerun.** An independent code audit found that the Phase 8 section 1
  gate drew the size datasets with a borrower random effect (standard deviation 0.5) and the
  coverage datasets without one. A logit is not invariant to an omitted borrower effect, so the
  coverage rate on file (0.942) was checked on an easier process than the size rate. The gate is
  rerun with the same borrower effect (0.5) in both draws, on the same 1,000 datasets and 100
  cross-check datasets and the same seed (20261201), and written to a new file,
  `disagree_sim_checks_borrower_effect.csv`. The original file stays on record unchanged. The
  rule does not change: size between 2.5% and 8%, coverage at least 90%. If the new coverage
  falls below 90%, the verdict on disagreement stays a null, and the report calls its interval
  approximate. The real-data slope is not refitted. Separately, the Phase 8 breach
  block-residual simulation also omits the fitted controls, but there the estimator is OLS with a
  wild cluster bootstrap, so adding them back shifts the estimate and the interval together and
  every hit is the same. It is documented and not rerun.
- **2026-11-26, recovery the marks imply: new exploratory analysis, written before any mark in a
  flagged quarter was read.** We added two extensions after the end-of-study
  review. The rule is section 12's first item. It uses the events, so it is exploratory and
  changes no registered result. My prior, from the one number already on file (the median mark
  one filing before the flag is 0.834): the first-lien mark at the flag sits above the assumed
  0.60, so measured recovery raises the implied intensity and the ratio rises above 7.0. Moody's
  US first-lien loans trade at a 5-year average of $60.3 per $100 thirty days after default
  (January 2026 report) and recover 82.8% at resolution (1987 to 2008), so a number between
  those would not surprise us. Whatever it is gets reported.
- **2026-11-26, the fund as a two-tranche structure: new exploratory calibration, written
  before any tranche number was computed.** The rule is section 12's second item. The prediction
  on file from the coverage review is
  that no reasonable correlation produces note spreads as large as the notes' own, because the
  equity cushion is large next to expected loss. With the mark-implied intensity (16.7% a year
  pooled) the pool's five-year expected loss is large too, so we hold no strong prior. Default
  correlation is not identified in our data (dropping one quarter moves the estimate from 0.019
  to 0.002), which is why it is a grid.
- **2026-11-26, the fund as a two-tranche structure: one added reading, after the first run and
  before it was computed.** The first run, as written, gives the debt zero expected loss in
  every one of 367 fund-quarters, at every correlation, for both intensities. That is not the
  copula: a pool can lose at most its loss given default (median 0.41 at the assumed recoveries)
  and the debt attaches above the equity cushion (median 0.46), so no default rate reaches it.
  The prediction on file holds by a bound. The added reading inverts the question: for each
  fund-quarter and each correlation on the grid, the loss given default at which the debt's
  loss rate equals the notes' own (solved on the interval from the attachment to 1), with the
  mark-implied and the realized intensity. It is reported as the recovery the notes' price would
  need, beside the recovery the marks give (section 12, first item) and Moody's. The first run's
  files stay as they are.
