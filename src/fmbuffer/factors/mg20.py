"""Value-weighted monthly returns of the 20 two-digit-SIC industry groups."""
import pandas as pd

from fmbuffer.momentum.strategies import cross_sectional_momentum

from .common import dated_attributes, industry20_map, read_extract
from .market import read_monthly

def industry_returns(root, first, through):
    """Weights are market equity at the end of the previous month; groups come from the dated classification."""
    monthly = read_monthly(through)
    history = read_extract("security_history.csv.gz", "secinfostartdt", through)
    start = pd.Period(str(first), freq="M") - 1
    last = pd.Period(str(through), freq="M")
    formation = dated_attributes(monthly.loc[monthly.month.between(start - 1, last - 1)], history)
    table = industry20_map(root)
    sic = pd.to_numeric(formation.siccd, errors="coerce")
    formation["industry"] = pd.Series(table[(sic.fillna(0).astype(int)//100).clip(0, 99).to_numpy()], index=formation.index).where(sic.between(1, 9998))
    formation["month"] = formation.mthcaldt.dt.to_period("M") + 1
    positions = formation.merge(monthly[["permno", "month", "mthret"]], on=["permno", "month"], how="left", validate="one_to_one")
    positions = positions.dropna(subset=["industry", "mthret"])
    positions["weighted"] = positions.me*positions.mthret
    total = positions.groupby(["month", "industry"])[["weighted", "me"]].sum()
    total["return"] = total.weighted/total.me
    total = total.reset_index()
    total["yyyymm"] = total.month.dt.year*100 + total.month.dt.month
    total["industry"] = total.industry.astype(int)
    return total[["yyyymm", "industry", "return"]]

def momentum(industries):
    """Long-short return using the previous calendar month's industry returns."""
    wide = industries.pivot(index="yyyymm", columns="industry", values="return")
    if wide.empty:
        return pd.DataFrame(columns=["yyyymm", "return"])
    months = pd.period_range(str(wide.index.min()), str(wide.index.max()), freq="M")
    wide = wide.reindex(months.year*100 + months.month).rename_axis("yyyymm")
    return cross_sectional_momentum(wide).rename("return").reset_index()
