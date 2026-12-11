-- MF772 pivot: CRSP daily price, return, market cap and volume for a ticker list (the listed BDCs).
-- A ticker counts only while its name record overlaps the window, so recycled tickers drop out.
-- Params: {{tickers}} ('A','B',...), {{start}} inclusive, {{end}} inclusive.
-- One row per permno (a name change inside the window gives two name records; take the latest).
with ids as (
    select distinct on (permno) permno, ticker, issuernm
    from crsp.stocknames_v2
    where ticker in ({{tickers}}) and nameenddt >= '{{start}}' and namedt <= '{{end}}'
    order by permno, nameenddt desc
)
select d.permno, i.ticker, i.issuernm, d.dlycaldt as date, d.dlyprc as price, d.dlyret as ret,
       d.dlycap as mktcap, d.dlyvol as volume
from crsp.dsf_v2 d
join ids i on i.permno = d.permno
where d.dlycaldt between '{{start}}' and '{{end}}'
order by i.ticker, d.dlycaldt
