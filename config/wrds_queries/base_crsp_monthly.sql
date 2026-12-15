SELECT permno, permco, mthcaldt, mthprc, mthcap, mthprevprc, mthprevcap, mthret, mthretx, mthvol, mthprcvol, mthcumfacpr, mthcumfacshr, shrout, mthretflg, mthdelflg, mthcompflg, mthcompsubflg, mthprcflg, mthdiscnt, mthvolflg, siccd, primaryexch, usincflg, issuertype, securitytype, securitysubtype, sharetype, conditionaltype, tradingstatusflg FROM crsp_q_stock.msf_v2 WHERE mthcaldt >= make_date(1960, 1, 1) AND mthcaldt < make_date(2005, 1, 1) AND permno IN (SELECT h.permno FROM crsp_q_stock.stksecurityinfohist h
WHERE h.securitytype = 'EQTY' AND h.securitysubtype = 'COM'
AND h.primaryexch IN ('N','A','Q') AND h.secinfostartdt < make_date(2005, 1, 1)
AND (h.secinfoenddt >= make_date(1960, 1, 1) OR h.secinfoenddt IS NULL))
