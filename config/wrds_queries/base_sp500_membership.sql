SELECT permno,indno,mbrstartdt,mbrenddt,mbrflg FROM crsp_q_indexes.dsp500list_v2 WHERE mbrstartdt<=make_date(2021, 12, 31) AND (mbrenddt>=make_date(1959, 1, 1) OR mbrenddt IS NULL)
