-- MF772 merged design, H8: every CRSP delisting of an ordinary common share (GDR action), with
-- reason and first listing date, for the physical default model. Attached to each firm's last
-- observed month in Python (the delisting month itself often has no msf_v2 row).
-- Params: {{start}}, {{end}}.
with first_listed as (select permno, min(namedt) as first_dt from crsp.stocknames_v2 group by 1)
select s.permno, s.delistingdt, s.delreasontype, f.first_dt, n.siccd, n.issuernm
from crsp.stkdelists s
join crsp.stocknames_v2 n on n.permno = s.permno and s.delistingdt between n.namedt and n.nameenddt
join first_listed f on f.permno = s.permno
where s.delistingdt >= date '{{start}}' and s.delistingdt < date '{{end}}'
  and s.delactiontype = 'GDR'
  and n.securitysubtype = 'COM' and n.sharetype = 'NS' and n.issuertype = 'CORP'
