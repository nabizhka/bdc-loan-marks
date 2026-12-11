-- Study:   MF772 survival-corps. Phase 1 snapshot for validating the TRACE grade signal.
-- Purpose: S&P long-term issuer ratings (comp.adsprate ends 2017-02-28), plus the CCM link to
--          map gvkey -> permco. Ratings history only, monthly.
-- Params:  {{start}}, {{end}}
-- Licensed: gitignored snapshot; manifest committed.
select r.gvkey, r.datadate, r.splticrm, c.lpermco as permco, c.linkdt, c.linkenddt
from comp.adsprate r
join crsp_a_ccm.ccmxpf_lnkhist c
  on c.gvkey = r.gvkey and c.linktype in ('LU', 'LC') and c.linkprim in ('P', 'C')
 and r.datadate between c.linkdt and coalesce(c.linkenddt, date '2099-12-31')
where r.datadate >= date '{{start}}' and r.datadate < date '{{end}}' and r.splticrm is not null
