-- MF772 pivot: WRDS link from bank RSSD id to CRSP permco, rows alive on or after {{start}}.
select rssd9001::bigint as rssd, permco::bigint as permco, name, inst_type, dt_start, dt_end
from bank.wrds_bank_crsp_link
where dt_end >= '{{start}}' and permco is not null
