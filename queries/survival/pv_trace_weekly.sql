-- MF772 merged design: weekly bond prices from TRACE Enhanced for a CUSIP list.
-- Used for (1) the corporate-bond benchmark curves (H8) and (2) the BDCs' own notes (H7).
-- Trades: original reports (trc_st = 'T'), institutional size (entrd_vol_qt >= {{min_size}}).
--   Dick-Nielsen cancel/correct matching is not applied; this is the coverage-grade cleaning
--   used in phase 1, and the last institutional trade of the week sets the price.
-- Params: {{cusips}} ('A','B',...), {{start}} inclusive, {{end}} exclusive, {{min_size}}.
-- Returns: one row per bond-week: last price and yield, trade count, volume.
with tr as (
    select t.cusip_id, date_trunc('week', t.trd_exctn_dt)::date as wk, t.trd_exctn_dt,
           t.trd_exctn_tm, t.rptd_pr, t.yld_pt, t.entrd_vol_qt
    from trace_enhanced.trace_enhanced t
    where t.trd_exctn_dt >= date '{{start}}' and t.trd_exctn_dt < date '{{end}}'
      and t.trc_st = 'T' and t.entrd_vol_qt >= {{min_size}}
      and t.cusip_id in ({{cusips}})
)
select distinct on (cusip_id, wk) cusip_id, wk, trd_exctn_dt as last_trade_date,
       rptd_pr as price, yld_pt as yield,
       count(*) over (partition by cusip_id, wk) as trades,
       sum(entrd_vol_qt) over (partition by cusip_id, wk) as volume
from tr
order by cusip_id, wk, trd_exctn_dt desc, trd_exctn_tm desc
