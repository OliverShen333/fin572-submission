SELECT permno, permco, secinfostartdt, secinfoenddt, securitybegdt, securityenddt, primaryexch, exchangetier, conditionaltype, tradingstatusflg, shareclass, usincflg, issuertype, securitytype, securitysubtype, sharetype, securityactiveflg, delactiontype, delstatustype, delreasontype, delpaymenttype, siccd, naics FROM crsp_q_stock.stksecurityinfohist WHERE permno IN (SELECT h.permno FROM crsp_q_stock.stksecurityinfohist h
WHERE h.securitytype = 'EQTY' AND h.securitysubtype = 'COM'
AND h.primaryexch IN ('N','A','Q') AND h.secinfostartdt < make_date(2026, 1, 1)
AND (h.secinfoenddt >= make_date(2022, 1, 1) OR h.secinfoenddt IS NULL)) AND secinfostartdt < make_date(2026, 1, 1)
