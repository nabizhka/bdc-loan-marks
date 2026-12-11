-- MF772 pivot: latest CRSP ticker, 8-digit CUSIP and name for a permno list (the banks with prices).
-- Feeds the Bloomberg workbook, which needs a ticker to ask for 2026 prices. Params: {{permnos}}.
select distinct on (permno) permno, permco, ticker, cusip, issuernm, namedt, nameenddt
from crsp.stocknames_v2
where permno in ({{permnos}})
order by permno, namedt desc
