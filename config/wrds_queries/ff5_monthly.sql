SELECT date,mktrf,smb,hml,rmw,cma,rf FROM ff.fivefactors_monthly WHERE date >= make_date(1963, 1, 1) AND date < make_date(2026, 1, 1) ORDER BY date
