SELECT date,mktrf,smb,hml,rf FROM ff.factors_daily WHERE date >= make_date(2022, 1, 1) AND date < make_date(2026, 1, 1) ORDER BY date
