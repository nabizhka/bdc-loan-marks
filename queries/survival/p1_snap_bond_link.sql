-- Study:   MF772 survival-corps. Phase 1 snapshot: bond CUSIP -> CRSP permno/permco link rows.
-- Source:  wrdsapps_link_crsp_bond.bondcrsp_link (all rows; ~383k, identifiers and dates only)
-- Licensed: gitignored snapshot; manifest committed.
select cusip, permno, permco, link_startdt, link_enddt from wrdsapps_link_crsp_bond.bondcrsp_link
