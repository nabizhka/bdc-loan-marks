-- MF772 pivot: bank holding companies' loans to nondepository financial institutions.
-- FR Y-9C Schedule HC-C line BHCKJ454 (the bucket that holds lending to private-credit funds and
-- BDCs), with size and capital for scaling. Units are thousands of USD, as filed.
-- The WRDS holding tables carry exact duplicate (rssd, date) rows (1,244 since 2018 in each, seen
-- 2026-11-18), so each table is collapsed to one row per key before the join.
-- Tier 1 capital is the Basel III field BHCA8274 (BHCK8274 is empty for advanced-approach banks).
-- Entity-level and licensed: the snapshot is gitignored, only aggregates are committed.
-- Params: {{start}} (inclusive), {{end}} (exclusive), report dates.
with b1 as (
    select distinct on (rssd9001, rssd9999) rssd9001, rssd9999, rssd9017, bhckj454
    from bank.wrds_holding_bhck_1
    where rssd9999 >= '{{start}}' and rssd9999 < '{{end}}'
    order by rssd9001, rssd9999, bhckj454 desc nulls last
), b2 as (
    select distinct on (rssd9001, rssd9999) rssd9001, rssd9999, bhck2122, bhck2170, bhck3210
    from bank.wrds_holding_bhck_2
    where rssd9999 >= '{{start}}' and rssd9999 < '{{end}}'
    order by rssd9001, rssd9999, bhck2170 desc nulls last
), o1 as (
    select distinct on (rssd9001, rssd9999) rssd9001, rssd9999, bhca8274, bhcaa223
    from bank.wrds_holding_other_1
    where rssd9999 >= '{{start}}' and rssd9999 < '{{end}}'
    order by rssd9001, rssd9999, bhca8274 desc nulls last
)
select b1.rssd9001::bigint as rssd,
       b1.rssd9999         as qdate,
       b1.rssd9017         as name,
       b1.bhckj454         as nbfi_loans,
       b2.bhck2122         as total_loans,
       b2.bhck2170         as total_assets,
       b2.bhck3210         as equity,
       o1.bhca8274         as tier1_capital,
       o1.bhcaa223         as rwa
from b1
left join b2 on b2.rssd9001 = b1.rssd9001 and b2.rssd9999 = b1.rssd9999
left join o1 on o1.rssd9001 = b1.rssd9001 and o1.rssd9999 = b1.rssd9999
order by b1.rssd9999, b1.rssd9001
