-- MF772 pivot: CRSP daily price, return and market cap for a permco list (banks linked to FR Y-9C).
-- Common shares only (sharetype NS, securitytype EQTY). Params: {{permcos}}, {{start}}, {{end}}.
select d.permno, d.permco, d.dlycaldt as date, d.dlyprc as price, d.dlyret as ret,
       d.dlycap as mktcap, d.dlyvol as volume
from crsp.dsf_v2 d
where d.permco in ({{permcos}}) and d.dlycaldt between '{{start}}' and '{{end}}'
  and d.sharetype = 'NS' and d.securitytype = 'EQTY'
order by d.permco, d.dlycaldt
