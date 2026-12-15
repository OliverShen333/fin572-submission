"""Monthly stock panel, next-month holdings and industry returns."""
import numpy as np
import pandas as pd

from .common import SECURITY_FLAGS, industry49_lookup, map_industry, read_extract, regular_common_shares, splice_extract

MONTHLY_COLUMNS = ["permno", "permco", "mthcaldt", "mthprc", "mthcap", "mthret", "mthvol", "shrout", "mthcumfacshr",
                   "mthdelflg", "siccd", *SECURITY_FLAGS]


def read_monthly(through, evaluation_start=None):
    """Monthly stock records with market equity in millions and the common-share eligibility flag."""
    options = {"usecols": MONTHLY_COLUMNS, "parse_dates": ["mthcaldt"]}
    history = pd.read_csv("raw/wrds/base/monthly_history.csv.gz", **options)
    current = read_extract("crsp_monthly.csv.gz", "mthcaldt", through, **options)
    data = pd.concat([history, current], ignore_index=True)
    if evaluation_start is not None:
        data = splice_extract(data, "crsp_monthly.csv.gz", "mthcaldt", through, evaluation_start, **options)
    data = data.drop_duplicates(["permno", "mthcaldt"], keep="last")
    data["month"] = data.mthcaldt.dt.to_period("M")
    data["yyyymm"] = data.mthcaldt.dt.year*100 + data.mthcaldt.dt.month
    data["me"] = data.mthcap/1000
    data["eligible"] = regular_common_shares(data) & data.me.gt(0) & data.mthdelflg.eq("N")
    return data.sort_values(["permno", "month"], ignore_index=True)


def next_month_key(yyyymm):
    return np.where(yyyymm % 100 == 12, (yyyymm//100 + 1)*100 + 1, yyyymm + 1)


def holdings(monthly, lookup, first, through):
    """Eligible securities held for the month after formation, with value weights, returns and industry returns."""
    held = monthly.loc[monthly.eligible, ["permno", "yyyymm", "me", "siccd"]].copy()
    held["formation_yyyymm"] = (held.yyyymm//100 - (held.yyyymm % 100 < 6))*100 + 6
    held["formation_year"] = held.formation_yyyymm//100
    held["holding_industry"] = map_industry(held.siccd, lookup).to_numpy()
    held["yyyymm"] = next_month_key(held.yyyymm.to_numpy())
    held = held.loc[held.yyyymm.between(first, through)].drop(columns="siccd")
    realized = monthly[["permno", "yyyymm", "mthret"]].rename(columns={"mthret": "retnm"})
    held = held.merge(realized, on=["permno", "yyyymm"], how="left", validate="one_to_one")
    paid = held.loc[held.retnm.notna() & held.holding_industry.notna()].copy()
    paid["weighted"] = paid.me*paid.retnm
    industry = paid.groupby(["yyyymm", "holding_industry"])[["weighted", "me"]].sum()
    industry["iretnm"] = industry.weighted/industry.me
    held = held.merge(industry[["iretnm"]].reset_index(), on=["yyyymm", "holding_industry"], how="left", validate="many_to_one")
    return held, industry.reset_index()[["yyyymm", "holding_industry", "iretnm"]]


def stock_months(monthly, lookup):
    """Return and industry group of every stock-month, used to hold monthly-formed portfolios."""
    table = monthly[["permno", "yyyymm", "mthret"]].copy()
    table["holding_industry"] = map_industry(monthly.siccd, lookup).to_numpy()
    return table


def build(first, through):
    lookup = industry49_lookup()
    monthly = read_monthly(through)
    held, industry = holdings(monthly, lookup, first, through)
    return monthly, held, industry
