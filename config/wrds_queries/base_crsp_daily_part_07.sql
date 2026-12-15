SELECT permno, dlycaldt, dlyret, dlyretx, dlyprc, dlycap, dlyprevcap, dlyvol, dlyprcvol, shrout, dlycumfacpr, dlycumfacshr, dlydelflg, dlyretmissflg, dlyretdurflg, dlyprcflg, dlyorddivamt, dlynonorddivamt FROM crsp_q_stock.dsf_v2 WHERE dlycaldt >= make_date(1967, 1, 1) AND dlycaldt < make_date(1968, 1, 1) AND permno IN (SELECT h.permno FROM crsp_q_stock.stksecurityinfohist h
WHERE h.securitytype = 'EQTY' AND h.securitysubtype = 'COM'
AND h.primaryexch IN ('N','A','Q') AND h.secinfostartdt < make_date(2005, 1, 1)
AND (h.secinfoenddt >= make_date(1960, 1, 1) OR h.secinfoenddt IS NULL))
