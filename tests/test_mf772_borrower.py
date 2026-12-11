"""Borrower keys from SEC schedule identifiers (src/mf772db/borrower.py, audit 2026-11-25).

The strings are copied from public 10-Q/10-K schedules of investments. Each expected key was
read off the filing by hand, not copied from the parser's output.
"""
from __future__ import annotations

import pytest

from src.mf772db import borrower as B

N = None
CASES = [
    ("ADS", "Professional Services Qualus Qinetic, Inc. Investment Type First Lien Secured Debt - "
     "Term Loan Interest Rate S+475, 0.75% Floor Maturity Date 05/02/2033",
     ["Qinetic, Inc.", "Qualus", "Professional Services", "Professional Services"], "qinetic"),
    ("CCAP", "Investments United States Debt Investments Household & Personal Products Lash Opco "
     "LLC Investment Type Unitranche First Lien Term Loan Interest Term S + 265 (plus 510 PIK) "
     "Interest Rate 12.13% Maturity/ Dissolution Date 09/2027",
     ["Lash Opco LLC", "Household & Personal Products", "Household & Personal Products",
      "Household & Personal Products"], "lashopco"),
    # the legal-name column holds the industry here, so it must not be taken as the name
    ("CCAP", "Investments United States Debt Investments Commercial & Professional Services ASP "
     "MCS Acquisition Corp. Investment Type Senior Secured Second Lien Term Loan Interest Term "
     "S + 600 (100 Floor) Interest Rate 11.68% Maturity/Dissolution Date 10/2025",
     ["Commercial & Professional Services", "Commercial & Professional Services",
      "Commercial & Professional Services", "Commercial & Professional Services"], "aspmcs"),
    ("CCAP", "Investments New Zealand Debt Investments Software & Services Pushpay USA, INC. "
     "Investment Type Unitranche First Lien Term Loan Interest Term S + 675 (75 Floor) Interest "
     "Rate 12.21% Maturity/Dissolution Date 05/2030",
     [N, "Software & Services", "Software & Services", "Software & Services"], "pushpayusa"),
    ("CGBD", "Investment, Non-Affiliated Issuer, First Lien Debt, Heartland Home Services, Inc., "
     "Consumer Services 2", ["Consumer Services", N, N, "Consumer Services"],
     "heartlandhomeservices"),
    ("CGBD", "Investment | Non-Affiliated Issuer | First Lien Debt | Whitney Merger Sub, Inc. | "
     "Leisure Products & Services", ["Leisure Products & Services", N, N,
                                     "Leisure Products & Services"], "whitneymergersub"),
    ("FDUS", "Non-control/Non-affiliate Investments US Fertility Enterprises, LLC Industry "
     "Healthcare Services Subordinated Debt Rate Cash 4.00% Rate PIK 9.75% Investment date "
     "5/19/2023 Maturity 6/1/2028", ["Healthcare Services", N, N, "Healthcare Services"],
     "usfertilityenterprises"),
    ("GSBD", "Investment Debt Investments - 212.84% United States - 200.15% 1st Lien/Senior "
     "Secured Debt - 188.54% Gainsight, Inc. Industry Software Interest Rate 12.15% Reference "
     "Rate and Spread S + 6.75% PIK Maturity 07/30/27", ["Software", N, N, "Software"],
     "gainsight"),
    ("GSBD", "Investment Debt Investments - 217.3% US - 204.3% 1st Lien/Senior Secured Debt - "
     "195.7% Premier Imaging, LLC (dba Lucid Health) Industry Health Care Providers & Services "
     "IR 10.34% Reference Rate & Spread S + 6.00% (Incl. 3.27% PIK) Mty 10/31/27 One",
     ["Health Care Providers & Services", N, N, "Health Care Providers & Services"],
     "premierimaging"),
    # a three-letter name must not fall back to the heading (was "investmentdebtinvestments")
    ("GSCR", "Investment Debt Investments - 116.03% United States - 105.72% 1st Lien/Senior "
     "Secured Debt - 95.93% USI, Inc. Industry Insurance Interest Rate 8.30% Reference Rate and "
     "Spread S + 3.00% Maturity 11/22/29", ["Insurance", N, N, "Insurance"], "usi"),
    ("HTGC", "Debt Investments Drug Discovery & Development and Phathom Pharmaceuticals, Inc., "
     "Senior Secured, Maturity Date December 2027, Prime + 1.35%, Floor rate 9.85%",
     [N, "Drug Discovery & Development", "Diversified Financial Services",
      "Diversified Financial Services"], "phathompharmaceuticals"),
    ("KBDC", "Commercial services & supplies-Gusmer Enterprises, Inc.-First lien senior secured "
     "delayed draw loan-SOFR(M)", [N, "Commercial services & supplies",
                                   "Commercial services & supplies",
                                   "Commercial services & supplies"], "gusmerenterprises"),
    ("KBDC", "Debt Investments - Household durables - Del-Air Heating, Air Conditioning & "
     "Refrigeration, LLC - First lien senior secured loan - Interest Rate 9.26% - Spread 5.50% - "
     "Reference SOFR(Q) - Maturity Date 2/4/2031",
     [N, "Household durables", "Household durables", "Household durables"], "delairheating"),
    ("MFIC", "Hotel, Gaming, Leisure, Restaurants Taco Cabana YTC Enterprises, LLC First Lien "
     "Secured Debt - Term Loan SOFR+636, 1.00% Floor Maturity Date 08/16/26",
     ["YTC Enterprises, LLC", "Taco Cabana", "Hotel, Gaming, Leisure, Restaurants",
      "Hotel, Gaming, Leisure, Restaurants"], "ytcenterprises"),
    ("MFIC", "Electronic Equipment, Instruments & Components Pro Vigil Pro-Vigil Holding Company, "
     "LLC First Lien Secured Debt - Term Loan SOFR+860 (Inclusive of 12.01% PIK), 1.00% Floor "
     "Maturity Date 07/31/26",
     ["Pro-Vigil Holding Company, LLC", "Pro Vigil",
      "Electronic Equipment, Instruments & Components", "Pro-Vigil Holding Company, LLC"],
     "provigilcompany"),
    ("MSDL", "Investments-non-controlled/non-affiliated Debt Investments Interactive Media & "
     "Services Triple Lift, Inc. Investment First Lien Debt Reference Rate and Spread S + 5.75% "
     "Interest Rate 9.58% Maturity Date 05/05/2028",
     [N, "Interactive Media & Services", "Interactive Media & Services",
      "Interactive Media & Services"], "triplelift"),
    ("PFLT", "Investments in Non-Controlled, Non-Affiliated Portfolio Companies First Lien Secured "
     "Debt Arcfield Acquisition Corp. Acquisition 10/28/2024 Maturity 10/28/2031 Industry "
     "Aerospace and Defense Current Coupon 9.31%",
     ["Aerospace and Defense", N, N, "Aerospace and Defense"], "arcfield"),
    # a pipe field carrying a lien phrase is a heading, not the company (was "lifescience")
    ("SLRC", "Senior Secured Loans 132.0% |First Lien Life Science Senior Secured Loans |Alimera "
     "Sciences Inc|Pharmaceuticals|S+515|4.60%|10.48 %|12/31/2019|5/1/2028",
     ["Pharmaceuticals", N, N, "Pharmaceuticals"], "alimerasciences"),
    ("TCPC", "Debt Investments Software GTY Technology Holdings Inc. Sr Secured Revolver Ref Prime "
     "Floor 1.00% Spread 5.00% Total Coupon 12.50% Maturity 7/9/2029",
     [N, "Software", "Software", "Software"], "gtytechnology"),
    # the row heading writes "SaaS" in quotes, the identifier doesn't
    ("TRIN", "Portfolio Company Debt Securities- United States Software as a Service (SaaS) All "
     "Seated, Inc. Type of Investment Secured Loan Investment Date February 28, 2022 Maturity "
     "Date March 1, 2027", [N, 'Software as a Service ("SaaS")', 'Software as a Service ("SaaS")',
                            'Software as a Service ("SaaS")'], "allseated"),
]


@pytest.mark.parametrize("ticker,identifier,context,expected", CASES)
def test_format_fund_keys(ticker: str, identifier: str, context: list, expected: str) -> None:
    assert B.key(ticker, identifier, context) == expected


def test_glued_industry_needs_fund_vocab() -> None:
    ident = ("Investments-non-controlled/ non-affiliated Debt Investments Insurance ServicesThrive "
             "Buyer, Inc. (Thrive Networks). Investment First Lien Debt Reference Rate and Spread "
             "S + 4.50% Interest Rate 8.23% Maturity Date 02/02/2032")
    ctx = [N, "IT Services", "IT Services", "IT Services"]  # the row's heading is the wrong one
    assert B.key("NHPIF", ident, ctx, frozenset({"Insurance Services", "IT Services"})) \
        == "thrive"  # "Buyer" is a suffix word for every fund


@pytest.mark.parametrize("identifier", [
    "Imperial Optical Midco Inc., One stop 1",
    "Acme Widgets, LLC | First lien senior secured loan",
    "Foo Bar Corp. - Term Loan",
])
def test_other_funds_keep_old_key(identifier: str) -> None:
    assert B.key("GBDC", identifier, [N, N, N, N]) == B.old_key(identifier)


@pytest.mark.parametrize("ticker,identifier,expected", [
    ("OCIC", "USI, Inc., First lien senior secured loan 1", "usi"),
    ("MAIN", "KMS, LLC, Secured Debt 3", "kms"),
    ("ARCC", "OA Buyer, Inc., First lien senior secured loan", "oabuyer"),
    ("BCRED", "QBS Parent, Inc. | First lien", "qbsparent"),
])
def test_short_names_are_kept(ticker: str, identifier: str, expected: str) -> None:
    assert B.key(ticker, identifier, [N, N, N, N]) == expected


def test_venture_prefix_is_removed() -> None:
    assert B.key("BCRED", "Emerald JV LP, Atlas Intermediate III, LLC 1", [N, N, N, N]) \
        == B.key("BCRED", "Atlas Intermediate III, LLC 1", [N, N, N, N])


def test_heading_only_falls_back() -> None:
    k = B.key("GSCR", "Investment Debt Investments - 116.03% United States - 105.72%", [N, N, N, N])
    assert isinstance(k, str) and k


def test_fund_vocab_counts() -> None:
    v = B.fund_vocab(["Software", "Software", "Software", "Acme Brand", None])
    assert v == frozenset({"Software"})


@pytest.mark.parametrize("ticker,a,b", [
    ("HLEND", "Zendesk Inc 1", "Zendesk Inc 2"),
    ("BCRED", "Cambrex Corp. 3 | Non-Affiliated Issuer", "Cambrex Corp."),
    ("NHPIF", "IQN Holding Corp. 2", "IQN Holding Corp."),
])
def test_tranche_number_is_not_part_of_the_name(ticker: str, a: str, b: str) -> None:
    assert B.key(ticker, a, [N, N, N, N]) == B.key(ticker, b, [N, N, N, N])


def test_number_inside_a_name_is_kept() -> None:
    assert B.key("BCRED", "Fortress Intermediate 3, Inc. | Verdelite JV LP", [N, N, N, N]) \
        == "fortress3"


def test_short_name_fallback_is_consistent() -> None:
    assert B.key("HLEND", "QBS Parent Inc 2", [N, N, N, N]) \
        == B.key("BCRED", "QBS Parent, Inc. | Non-Affiliated Issuer", [N, N, N, N]) == "qbsparent"
    assert B.key("GBDC", "LOV Acquisition LLC, Senior secured 1", [N, N, N, N]) == "lovacquisition"


def test_brand_equal_to_legal_name_is_kept() -> None:
    ident = ("Healthcare & Pharmaceuticals Maxor National Pharmacy Services, LLC Maxor National "
             "Pharmacy Services, LLC First Lien Secured Debt SOFR+700, 1.00% Floor Maturity Date "
             "03/01/29")
    ctx = ["Maxor National Pharmacy Services, LLC", "Maxor National Pharmacy Services, LLC",
           "Healthcare & Pharmaceuticals", "Healthcare & Pharmaceuticals"]
    assert B.key("MFIC", ident, ctx) == "maxornationalpharmacyservices"


def test_brand_in_legal_tag_is_not_the_name() -> None:
    ident = ("Commercial Services & Supplies Jones & Frank JF Acquisition, LLC First Lien Secured "
             "Debt - Revolver SOFR+560, 1.00% Floor Maturity Date 07/31/26")
    ctx = ["Jones & Frank", "Jones & Frank", "Heritage Environmental Services",
           "Commercial Services & Supplies"]
    vocab = frozenset({"Commercial Services & Supplies", "Jones & Frank"})
    assert B.key("MFIC", ident, ctx, vocab) == "jfacquisition"


def test_brand_that_starts_the_legal_name() -> None:
    ident = ("Health Care Equipment & Supplies Zeus Zeus Company LLC Investment Type First Lien "
             "Secured Debt - Delayed Draw Interest Rate S+550, 0.75% Floor")
    ctx = ["Zeus", "Zeus", "Health Care Equipment & Supplies", "Health Care Equipment & Supplies"]
    vocab = frozenset({"Health Care Equipment & Supplies", "Zeus"})
    assert B.key("ADS", ident, ctx, vocab) == "zeuscompany"


def test_pflt_issuer_name_heading() -> None:
    ident = ("Subordinate Debt Issuer Name Wash & Wax Systems LLC Acquisition 4/30/2025 Maturity "
             "7/30/2028 Industry Automobiles")
    assert B.key("PFLT", ident, ["Automobiles", N, N, "Automobiles"]) == "washwaxsystems"
