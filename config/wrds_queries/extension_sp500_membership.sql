SELECT permno,indno,mbrstartdt,mbrenddt,mbrflg FROM crsp_q_indexes.dsp500list_v2 WHERE mbrstartdt < make_date(2026, 1, 1) AND (mbrenddt >= make_date(2022, 1, 1) OR mbrenddt IS NULL)
