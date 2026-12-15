SELECT gvkeyx, datadate, prccd, prccddiv
FROM comp.idx_daily
WHERE gvkeyx = '000003' AND datadate >= make_date(2005, 1, 1) AND datadate < make_date(2026, 1, 1)
