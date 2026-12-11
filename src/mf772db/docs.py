"""Column descriptions for the MF772 data dictionary. Every panel column must appear here;
scripts/write_mf772_dictionary.py fails on any column without one."""
from __future__ import annotations

GRADE_SCALE = "AAA = 1, BBB- = 10, D = 22; Bloomberg v9"
COMMON = {
    "ticker": "fund ticker (listed or non-traded BDC), as in the SEC pull",
    "cik": "SEC central index key", "permno": "CRSP security id", "permco": "CRSP company id",
    "cusip": "9-character bond CUSIP", "week": "week ending Friday", "date": "calendar date",
    "price": "price, USD (absolute value; CRSP marks bid/ask midpoints negative)",
    "mktcap_usd": "market capitalization, USD (CRSP $k x 1e3; Bloomberg $mm x 1e6)",
    "source": "crsp, bloomberg or trace", "days": "trading days in the week",
    "ret_week": "compounded total return over the week, fraction",
}
PANEL = {
    "loan_position": {
        "identifier": "position name as tagged on the InvestmentIdentifierAxis",
        "fair_value": "fair value, USD", "cost": "amortized cost, USD",
        "principal": "principal or par, USD", "spread": "spread over the reference rate, fraction",
        "rate": "all-in interest rate, fraction", "pik_rate": "payment-in-kind rate, fraction",
        "floor": "reference-rate floor, fraction", "unfunded": "unfunded commitment, USD",
        "acquired": "acquisition date text", "non_accrual": "fund flags the position non-accrual",
        "instance": "XBRL document URL", "form": "10-Q or 10-K (or /A)",
        "period": "balance-sheet date (YYYY-MM-DD)", "filed": "filing date",
        "accession": "SEC accession number",
        "borrower_key": "normalized borrower name (src/mf772db/borrower.py, 2026-11-26): the "
                        "company part of the identifier, past headings, industries, lien and "
                        "tranche numbers, with suffix words such as Inc, LLC, Holdings removed",
        "borrower_key_v1": "the key before 2026-11-26 (text before the first separator), kept "
                           "for the audit",
        "borrower_name": "the company text borrower_key was made from",
        "industry_prefix": "MFIC, ADS, CCAP: position-name text before the brand or legal name",
        "manager": "fund manager", "traded": "listed on an exchange at this date",
        "lien": "lien class: first lien, second lien, unitranche, subordinated, unsecured, "
                "structured (CLO tranches), equity, other",
        "funded": "principal > 0, cost >= half of principal, no unit slip, not a rollup row",
        "rollup": "subtotal (a country, industry or borrower total), jv (a joint venture's own "
                  "loan) or duplicate; empty for the fund's own positions (src/mf772db/rollup.py)",
        "unit_slip": "value tagged in thousands and cost in dollars (left out of funded)",
        "pik": "pik_rate > 0", "mark": "fair_value / principal",
        "maturity_xbrl": "maturity tagged in XBRL", "maturity_html": "maturity read from the "
        "printed schedule", "maturity_text": "schedule cell the maturity came from",
        "industry_column": "industry text from the schedule's industry column or company row",
        "description": "business description column (funds without an industry column)",
        "heading": "last section heading above the row",
        "sector_heading": "last section heading that maps to a sector bucket",
        "lien_heading": "last schedule heading naming a lien (e.g. First Lien Debt)",
        "type_column": "the schedule's investment-type column",
        "lien_source": "position name, schedule heading, type column, same position, other "
                       "quarter (its lien in the fund's nearest quarter that names one), fund "
                       "10-K (the fund's own statement, src/mf772db/loans.py FUND_LIEN), or none",
        "maturity_name": "maturity written in the position name (\"Maturity Date ...\")",
        "maturity_date": "maturity_xbrl, else maturity_html, else maturity_name",
        "maturity_source": "xbrl, schedule, position name or none",
        "ttm_years": "observed years to maturity at period",
        "ttm_years_filled": "ttm_years, else the fund-quarter-lien median (funded debt only)",
        "ttm_filled_flag": "ttm_years_filled is a fill, not observed",
        "sector": "one of 13 buckets (src/survival/sectors.py)",
        "sector_label": "the text the bucket was read from",
        "sector_source": "position name before the company, industry column (not for MFIC, "
                         "ADS, CCAP, where it holds the legal name), schedule heading, business "
                         "description, or position name with the company removed"},
    "loan_quarter": {
        "manager": "fund manager", "traded": "listed at this date",
        "borrower_key": "normalized borrower name", "period": "balance-sheet date",
        "fair_value": "sum over the borrower's funded tranches, USD", "principal": "sum, USD",
        "cost": "sum, USD", "tranches": "funded tranches summed",
        "non_accrual": "any tranche flagged", "pik": "any tranche pays in kind",
        "ttm_any_filled": "any tranche's maturity is a fill",
        "mark": "fair_value / principal (rows above 1.5 left out)",
        "spread": "principal-weighted spread, fraction",
        "ttm_years": "principal-weighted years to maturity (filled values included)",
        "lien_main": "lien of the largest tranche", "sector": "sector of the largest tranche",
        "sector_source": "where that sector came from",
        "q": "order of the borrower's quarters in this fund, from 0",
        "first_na": "first quarter flagged non-accrual, after at least one earlier quarter",
        "first_pik": "first quarter paying in kind, after at least one earlier quarter",
        "next_period": "the fund's next filing date", "exit_next": "borrower absent from the "
        "fund's next filing (missing at the fund's last filing)"},
    "fund_daily": {"ret": "daily total return, fraction", "volume": "shares traded"},
    "fund_week": {
        "iv3m_100": "3-month implied vol at the money, percent",
        "iv3m_90": "3-month implied vol at 90% of spot, percent",
        "iv6m_100": "6-month ATM implied vol, percent", "iv6m_90": "6-month 90% vol, percent",
        "iv12m_100": "12-month ATM implied vol, percent",
        "iv12m_90": "12-month 90% vol, percent", "iv3m_80": "3-month 80% vol, percent",
        "iv3m_95": "3-month 95% vol, percent", "iv3m_110": "3-month 110% vol, percent",
        "iv1m_put25d": "1-month 25-delta put vol, percent",
        "put_open_interest": "total put open interest, contracts",
        "div_yield_12m": "trailing 12-month dividend yield, percent",
        "div_yield_ind": "indicated dividend yield, percent",
        "cds5y_bp": "5-year CDS spread, bp (ARCC and OBDC only, from Apr 2026)",
        "rv3m": "REALIZED volatility, 63 trading days of daily log returns, annualized, percent; "
                "not an implied vol (the stand-in where options don't trade, e.g. KBDC)",
        "iv3m_100_model": "MODEL: 3-month ATM implied vol predicted from realized vol and other "
                          "funds' IV (src/mf772db/models.py); never written into iv3m_100",
        "iv_model_spec": "har+peer (1, 3, 12-month realized vol and peer IV) or no 12m vol",
        "cds5y_note_model_bp": "MODEL: 5-year CDS-equivalent spread from the fund's note prices "
                               "(flat default intensity, 40% recovery); a bond spread, so it "
                               "sits above traded CDS by the bond-CDS basis",
        "notes_used": "notes behind cds5y_note_model_bp that week",
        "cds5y_equity_model_bp": "MODEL: CreditGrades 5-year spread from share price, equity "
                                 "vol and debt per share, fitted on ARCC and OBDC CDS",
        "cg_vol_source": "vol behind cds5y_equity_model_bp: iv3m_100, iv3m_100_model or rv3m",
        "short_interest_shares": "Bloomberg SHORT_INT, shares sold short at the latest settlement "
                                 "date public by this week (settlement + 14 days)",
        "short_interest_days": "SHORT_INT_RATIO: short interest / average daily volume, days",
        "short_interest_settle": "settlement date of that short-interest figure",
        "cds5y_source": "v3/v5 (ARCC and OBDC, the series the models are fitted on) or v10 "
                        "(another fund's CDS ticker from the v10 lookup, filled after the models)"},
    "fund_quarter": {
        "assets": "total assets, USD", "debt": "us-gaap:LongTermDebt, USD",
        "liabilities": "total liabilities, USD", "nav_per_share": "NAV per share, USD",
        "filed": ("date the quarter became public: the 10-Q/10-K schedule filing, else the "
                  "earliest filing in the facts capped at the SEC deadline (45 days, 90 at "
                  "fiscal year end)"),
        "filed_source": "schedule, xbrl or deadline: where filed comes from",
        "nii": "net investment income, quarter",
        "investment_income": "total investment income, quarter",
        "interest_expense": "interest expense, quarter", "dps": "distributions per share, quarter",
        "nii_per_share": "NII per share, quarter", "shares_out": "shares outstanding (sparse)",
        "net_assets": "net assets, USD", "unfunded_commitments": "unfunded commitments, USD",
        "non_debt_liabilities": "liabilities minus debt",
        "asset_coverage": "(assets - non-debt liabilities) / debt; the 1940 Act floor is 1.5",
        "bbg_filled": "columns filled from Bloomberg where SEC had no value: v7 quarterlies "
                      "(assets, liabilities, debt, shares_out) and v10 (interest_expense, nii); "
                      "';'-separated, empty if none",
        "sec_filled": "columns filled from the funds' other SEC tags (debt from "
                      "DebtLongtermAndShorttermCombinedAmount or line of credit, shares_out from "
                      "CommonStockSharesOutstanding, nav_per_share = net_assets / shares_out); "
                      "';'-separated, empty if none",
        "p_nav": "quarter-end price / NAV per share",
        "loans": "funded borrower positions", "book_principal": "their principal, USD",
        "book_value": "their fair value, USD", "new_non_accruals": "first_na events",
        "na_principal": "principal on non-accrual, USD", "loans_below70": "positions marked "
        "below 70%", "book_mark": "book_value / book_principal",
        "na_share": "na_principal / book_principal",
        **{f"{k}_num": f"{v}, as of quarter-end ({GRADE_SCALE})" for k, v in (
            ("rtg_sp_issuer", "S&P long-term issuer grade (equity ticker)"),
            ("rtg_mdy_issuer", "Moody's issuer grade"),
            ("rtg_mdy_senior_unsecured", "Moody's senior unsecured grade"),
            ("rtg_fitch_issuer", "Fitch long-term issuer default grade"),
            ("rtg_sp_note", "S&P grade of one note of the fund"),
            ("rtg_mdy_note", "Moody's grade of that note"),
            ("rtg_fitch_note", "Fitch grade of that note"),
            ("rtg_sp_best", "S&P: issuer grade, else the note's"),
            ("rtg_mdy_best", "Moody's: issuer, else senior unsecured, else the note's"),
            ("rtg_fitch_best", "Fitch: issuer, else the note's"),
        )},
        "rtg_median_num": "median of the agencies' best grades",
        "rtg_agencies": "agencies grading the fund at quarter-end (0 to 3)",
        "dps_regular_bbg": "regular cash dividends with ex-date in the quarter, per share "
                           "(Bloomberg DVD_HIST_ALL; listed funds only)",
        "dps_special_bbg": "special cash dividends with ex-date in the quarter, per share "
                           "(0 where the listed fund paid none)",
        "bbg_cash_musd": "Bloomberg cash and near cash, USD millions",
        "bbg_st_borrow_musd": "Bloomberg short-term borrowings, USD millions",
        "bbg_lt_borrow_musd": "Bloomberg long-term borrowings, USD millions",
        **{f"{c}_ytd_derived": f"{c} is a year-to-date difference, not a filed quarter"
           for c in ("nii", "investment_income", "interest_expense", "dps", "nii_per_share")},
        **{c: f"{c} on the last week up to quarter-end (see fund_week)"
           for c in ("iv3m_100", "iv3m_90", "iv3m_80", "iv1m_put25d", "rv3m", "div_yield_12m",
                     "cds5y_bp")}},
    "bond_week": {
        "last_trade_date": "date of the week's last institutional trade",
        "price": "last clean price that week, per 100", "yield": "its yield, percent",
        "trades": "trades that week", "volume": "par volume, USD",
        "cpn": "coupon, percent", "cpn_freq": "coupons a year", "day_cnt_des": "day count",
        "maturity": "maturity date", "issue_dt": "issue date", "callable": "Y/N",
        "amt_issued": "amount issued, USD", "issuer": "issuer name",
        "bond_to_eqy_ticker": "issuer's equity ticker (Bloomberg)",
        "industry_sector": "Bloomberg sector", "called": "Y/N", "called_dt": "call date",
        "ttm_years": "years to maturity at the last trade",
        "gsw_zero_pct": "GSW zero yield at ttm, percent",
        "spread_gsw_bp": "yield - GSW zero, bp (screening measure)",
        "issuer_equity": "Bloomberg equity security used for the rating",
        "rating_asof": "half-year date of the rating", "sp_grade": "S&P issuer grade",
        "sp_grade_num": "AAA = 1 ... D = 22", "sp_watch": "CreditWatch suffix",
        "ig": "investment grade (sp_grade_num <= 10)",
        "sample": "benchmark (Bloomberg terms), defaulter (bonds of listed firms that went "
                  "bankrupt; TRACE master-file terms) or benchmark_2026 (one bond per benchmark "
                  "issuer, Bloomberg weekly prices for 2026; no trade counts)",
        "seniority": "senior unsecured, or unknown where the TRACE master file has no debt type",
        "rating_source": "issuer (v6 issuer grid) or bond (v7 Ratings_Fix, the bond's own "
                         "RTG_SP); empty if unrated"},
    "fund_note_week": {
        "ytm": "yield to maturity, percent", "z_spread_bp": "Bloomberg Z-spread, bp (sparse)",
        "trades": "TRACE trades that week", "volume": "TRACE par volume, USD",
        "bbg_name": "Bloomberg issuer name", "cpn": "coupon, percent",
        "maturity": "maturity date", "ttm_years": "years to maturity",
        "spread_gsw_bp": "ytm - GSW zero, bp", "price": "clean price, per 100"},
    "issuer_month": {
        "month_end": "last trading day of the month", "ret": "monthly return, fraction",
        "siccd": "SIC code", "issuernm": "CRSP name", "delistingdt": "delisting date",
        "delreasontype": "CRSP delisting reason", "default_narrow": "bankruptcy delisting "
        "(BKPY) in the firm's last month", "default_broad": "BKPY, INSC, INSF, LP, FING, DELQ "
        "or EQRQ", "young_at_delist": "delisted within 3 years of listing (SPAC rule)",
        "spac_name": "name has ACQUISITION or SIC 6770", "ret_12m": "trailing 12-month return",
        "vol_12m": "trailing 12-month volatility, annualized", "log_rel_size": "log of market "
        "cap over total market cap that month",
        "benchmark_issuer": "one of the 229 benchmark bond issuers",
        "trace_bond_issuer": "has any bond in the bond-CRSP link",
        "bond_sample_issuer": "has a bond in bond_week (benchmark or defaulter sample)"},
    "bank_week": {
        "cds5y_bp": "5-year CDS, bp (23 banks from v3/v4, plus NTRS, ALLY, AXP, SYF, AMP "
                    "and BBT from v9)",
        "cds5y_source": "v3/v4 (equity-linked CDS) or v9 (ticker from CDS_SPREAD_TICKER_5Y)",
        "rssd": "FR Y-9C RSSD id",
        "y9c_qdate": "report date of the latest public Y-9C", "public_from": "y9c_qdate + 45 days",
        "nbfi_loans": "BHCKJ454 loans to nondepository financial institutions, USD thousands",
        "total_loans": "USD thousands", "total_assets": "USD thousands",
        "tier1_capital": "BHCA8274, USD thousands", "nbfi_to_tier1": "nbfi_loans / tier 1",
        "ndfi_business_credit": "BHCKPV06 loans to business credit intermediaries (from "
        "2026-03-31), USD thousands", "unused_business_credit": "BHCKPV13 unused commitments",
        "ndfi_private_equity": "BHCKPV07 loans to private equity funds",
        "unused_private_equity": "BHCKPV14 unused commitments",
        "link_extended": "WRDS bank link ended before the report date; latest link used",
        "log_mktcap": "log market cap, USD"},
}

MARKET_V9 = {
    "bbg_ig_oas_pct": "Bloomberg US Corporate (IG) index OAS, percent (LUACOAS)",
    "bbg_hy_oas_pct": "Bloomberg US Corporate High Yield OAS, percent (LF98OAS)",
    "bbg_ig_tr_index": "Bloomberg US Corporate total-return index level (LUACTRUU)",
    "bbg_hy_tr_index": "Bloomberg US High Yield total-return index level (LF98TRUU)",
    "bbg_cdx_ig_5y_bp": "CDX North America IG 5-year, on-the-run generic, spread bp",
    "bbg_cdx_hy_5y_bp": "CDX North America HY 5-year, on-the-run generic, spread bp",
    "bbg_cdx_hy_5y_price": "CDX North America HY 5-year, price per 100",
    "bbg_move_index": "ICE BofA MOVE Treasury implied vol index",
    "bbg_lsta_ll_index": "Morningstar LSTA US Leveraged Loan index level (SPBDAL), from 2013",
    "bbg_cliffwater_dl_index": "Cliffwater Direct Lending Index level, month-ends (Bloomberg v10)"}


def describe(panel: str, column: str) -> str | None:
    if column in PANEL.get(panel, {}):
        return PANEL[panel][column]
    if column in COMMON:
        return COMMON[column]
    if panel == "market_daily" and column in MARKET_V9:
        return MARKET_V9[column]
    if panel == "market_daily":
        prefix = column.split("_")[0]
        return {"fred": "FRED series (percent); ICE BofA spreads only from Nov 2023",
                "gsw": "GSW zero yield at the named maturity, percent",
                "bbg": "Bloomberg: _px level, _tr_pct daily total return in percent",
                "crsp": "CRSP daily return of the loan ETF, fraction",
                "ff": "Fama-French daily factor, percent"}.get(prefix)
    return None
