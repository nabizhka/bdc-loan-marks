-- Study:   MF772 survival-corps. Phase 1 snapshot (replaces the server-side event count in
--          p1_fallen_angels.sql, which ran past WRDS's statement limit and was dropped).
-- Purpose: TRACE master-file history rows for the bond universe, with the CRSP issuer link.
--          Reference metadata only (no prices or trades). Events are counted locally by
--          src/survival/fallen_angels.py, where the rule is unit-tested.
-- Source:  trace_enhanced.camasterfile, wrdsapps_link_crsp_bond.bondcrsp_link
-- Params:  {{start}} (bonds maturing before it are dropped)
-- Universe: corporate, fixed plain-vanilla, non-convertible, public, senior unsecured OR missing
--          debt type (flagged), linked to CRSP.
-- Licensed: saved under data/snapshots/survival-corps/ (gitignored); only the manifest is committed.
with latest as (
    select distinct on (cusip_id) cusip_id, sub_prdct_type, cpn_type_cd, cnvrb_fl, ind_144a,
           debt_type_cd, mtrty_dt
    from trace_enhanced.camasterfile order by cusip_id, stdt desc
),
uni as (
    select cusip_id, debt_type_cd from latest
    where sub_prdct_type = 'CORP' and cpn_type_cd = 'FXPV' and cnvrb_fl = 'N' and ind_144a = 'N'
      and mtrty_dt >= date '{{start}}'
      and (debt_type_cd in ('S-NT', 'S-CBND', 'S-BND', 'S-DEB') or debt_type_cd is null)
      and cusip_id in (select cusip from wrdsapps_link_crsp_bond.bondcrsp_link)
)
select m.cusip_id, m.grade, m.stdt, m.enddt, m.cpn_rt, m.mtrty_dt, u.debt_type_cd,
       m.company_symbol
from trace_enhanced.camasterfile m join uni u using (cusip_id)
order by m.cusip_id, m.stdt
