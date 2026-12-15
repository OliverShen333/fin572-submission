SELECT gvkeyx,datadate,prccd,prccddiv FROM comp.idx_daily WHERE gvkeyx='000003' AND datadate>=make_date(1959, 1, 1) AND datadate<=make_date(2004, 12, 31)
