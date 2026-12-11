-- MF772: the 2026 split of FR Y-9C loans to nondepository financial institutions (NDFI).
-- New items from the 2026-03-31 report date (Fed MDRM, read 2026-11-20):
--   BHCKPV05 mortgage credit intermediaries     BHCKPV06 business credit intermediaries
--   BHCKPV07 private equity funds               BHCKPV08 consumer credit intermediaries
--   BHCKPV09 other NDFI loans
--   BHCKPV11 unused commitments, all NDFI       BHCKPV12-16 the same five-way split, unused
--   BHCKPV23 / PV24 / PV25 NDFI loans 30-89 days past due / 90+ days / nonaccrual
-- Units are thousands of USD, as filed. Exact duplicate (rssd, date) rows are collapsed as in
-- pv_bank_nbfi_exposure.sql. Entity-level and licensed: the snapshot is gitignored.
-- Params: {{start}} (inclusive), {{end}} (exclusive), report dates.
with b1 as (
    select distinct on (rssd9001, rssd9999) rssd9001, rssd9999, rssd9017, bhckj454,
           bhckpv05, bhckpv06, bhckpv07, bhckpv08, bhckpv09, bhckpv23, bhckpv24, bhckpv25
    from bank.wrds_holding_bhck_1
    where rssd9999 >= '{{start}}' and rssd9999 < '{{end}}'
    order by rssd9001, rssd9999, bhckj454 desc nulls last
), b2 as (
    select distinct on (rssd9001, rssd9999) rssd9001, rssd9999,
           bhckpv11, bhckpv12, bhckpv13, bhckpv14, bhckpv15, bhckpv16
    from bank.wrds_holding_bhck_2
    where rssd9999 >= '{{start}}' and rssd9999 < '{{end}}'
    order by rssd9001, rssd9999, bhckpv11 desc nulls last
)
select b1.rssd9001::bigint as rssd, b1.rssd9999 as qdate, b1.rssd9017 as name,
       b1.bhckj454 as nbfi_loans,
       b1.bhckpv05 as ndfi_mortgage, b1.bhckpv06 as ndfi_business_credit,
       b1.bhckpv07 as ndfi_private_equity, b1.bhckpv08 as ndfi_consumer, b1.bhckpv09 as ndfi_other,
       b2.bhckpv11 as unused_ndfi, b2.bhckpv12 as unused_mortgage,
       b2.bhckpv13 as unused_business_credit, b2.bhckpv14 as unused_private_equity,
       b2.bhckpv15 as unused_consumer, b2.bhckpv16 as unused_other,
       b1.bhckpv23 as ndfi_pastdue_30_89, b1.bhckpv24 as ndfi_pastdue_90, b1.bhckpv25 as ndfi_nonaccrual
from b1
left join b2 on b2.rssd9001 = b1.rssd9001 and b2.rssd9999 = b1.rssd9999
order by b1.rssd9999, b1.rssd9001
