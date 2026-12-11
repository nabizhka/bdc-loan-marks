-- MF772 merged design, H8 benchmark: CRSP firm-months for the physical default model (lambda P).
-- Sample: ordinary common shares of operating companies (securitysubtype COM, sharetype NS,
--   issuertype CORP), the same universe as p1_defaults_v2.sql.
-- Event: the delisting in crsp.stkdelists (delactiontype GDR) in that month, with its reason, so
--   narrow (BKPY) and broad (BKPY + INSC, INSF, LP, FING, DELQ, EQRQ) defaults are coded later in
--   Python. SPAC and listing-age rules are also applied in Python, as in phase 1.
-- Params: {{start}}, {{end}}.
select m.permno, m.permco, m.mthcaldt as month_end, m.mthret as ret, m.mthcap as mktcap,
       m.mthprc as price, m.siccd, m.issuernm, d.delistingdt, d.delreasontype
from crsp.msf_v2 m
left join crsp.stkdelists d
  on d.permno = m.permno and d.delactiontype = 'GDR'
 and date_trunc('month', d.delistingdt) = date_trunc('month', m.mthcaldt)
where m.mthcaldt >= date '{{start}}' and m.mthcaldt < date '{{end}}'
  and m.securitysubtype = 'COM' and m.sharetype = 'NS' and m.issuertype = 'CORP'
order by m.permno, m.mthcaldt
