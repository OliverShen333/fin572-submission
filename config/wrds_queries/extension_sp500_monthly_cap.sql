SELECT indno,mthcaldt,mthtotret,mthprcret,mthtotval FROM crsp_q_stock.indmthseriesdata WHERE indno IN (1000500,1000502) AND mthcaldt >= make_date(2022, 1, 1) AND mthcaldt < make_date(2026, 1, 1)
