"""Signals of the monthly-formed factors: nominal price, firm age and long-term reversal."""
import numpy as np
import pandas as pd

from .common import dated_attributes, industry49_lookup, map_industry, read_extract

LOOKBACK_MONTHS = 48
LOOKBACK_END_LAG = 12


def long_reversal(monthly):
    """Compounded return over the 48 consecutive months that end 12 months before the formation month."""
    trailing = monthly[["permno", "month", "mthret"]].copy()
    trailing["log_gross"] = np.log1p(trailing.mthret.where(trailing.mthret.gt(-1)))
    trailing["zero_gross"] = trailing.mthret.eq(-1)
    trailing.loc[trailing.zero_gross, "log_gross"] = 0.0
    by_security = trailing.groupby("permno", sort=False)
    rolled = by_security[["log_gross", "zero_gross"]].rolling(LOOKBACK_MONTHS, min_periods=LOOKBACK_MONTHS).sum()
    rolled = rolled.reset_index(level=0, drop=True).reindex(trailing.index)
    first_in_window = by_security.month.shift(LOOKBACK_MONTHS - 1)
    contiguous = first_in_window.eq(trailing.month - (LOOKBACK_MONTHS - 1))
    value = np.expm1(rolled.log_gross).where(rolled.zero_gross.eq(0), -1.0)
    trailing["ltrev"] = value.where(contiguous & rolled.log_gross.notna())
    trailing["month"] += LOOKBACK_END_LAG
    return trailing.loc[trailing.ltrev.notna(), ["permno", "month", "ltrev"]]


def formation_panel(monthly, history, first, through):
    """Securities at each month end from the June before the first holding month through the month before the last."""
    start = pd.Period(str(first), freq="M") - 1
    last = pd.Period(str(through), freq="M") - 1
    rows = monthly.loc[monthly.month.between(start, last)]
    dated = dated_attributes(rows, history)
    dated = dated.merge(rows[["permno", "mthcaldt", "month", "mthprc"]], on=["permno", "mthcaldt"], validate="one_to_one")
    dated["industry"] = map_industry(dated.siccd, industry49_lookup()).to_numpy()
    return dated


def build(monthly, history, first, through):
    dated = formation_panel(monthly, history, first, through)
    dated["nomprice"] = dated.mthprc.abs().where(dated.mthprc.ne(0))
    starts = read_extract("security_history.csv.gz", "secinfostartdt", through,
                          usecols=["permno", "securitybegdt", "secinfostartdt"], parse_dates=["securitybegdt"])
    if starts.groupby("permno").securitybegdt.nunique().gt(1).any():
        raise ValueError("Conflicting security inception dates")
    start_month = starts.groupby("permno").securitybegdt.min().dt.to_period("M")
    first_valid = monthly.loc[monthly.me.gt(0)].groupby("permno").month.min()
    inception = dated.permno.map(start_month).combine_first(dated.permno.map(first_valid))
    valid = inception.notna() & inception.le(dated.month)
    dated["firmage"] = np.nan
    dated.loc[valid, "firmage"] = dated.loc[valid, "month"].astype("int64") - inception.loc[valid].astype("int64") + 1
    dated = dated.merge(long_reversal(monthly), on=["permno", "month"], how="left", validate="one_to_one")
    dated["formation_yyyymm"] = dated.month.dt.year*100 + dated.month.dt.month
    return dated
