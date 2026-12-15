"""June-formed Campbell, Hilscher and Szilagyi distress score from annual accounts."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import expit

from fmbuffer.buffer.common import setup

from .annual_signals import latest_standard, read_accounting, zero_fill
from .common import ccm_links, dated_attributes, read_extract, security_history
from .market import read_monthly

KEYS = ["permno", "mthcaldt"]
COEFFICIENTS = pd.Series({
    "nimtaavg": -20.26, "tlmta": 1.42, "exretavg": -7.13, "sigma": 1.41,
    "rsize": -.045, "cashmta": -2.13, "mb": .075, "price": -.058,
})


def benchmark_return(through):
    daily = read_extract("sp500_daily.csv.gz", "datadate", through, parse_dates=["datadate"])
    daily = daily.loc[daily.prccddiv.gt(0)].sort_values("datadate")
    levels = daily.groupby(daily.datadate.dt.to_period("M")).prccddiv.last()
    prices = read_extract("sp500_monthly_prices.csv.gz", "datadate", through, parse_dates=["datadate"])
    prices["month"] = prices.datadate.dt.to_period("M")
    prices = prices.sort_values("datadate").drop_duplicates("month", keep="last").set_index("month")
    fallback = np.log((prices.prccm + prices.dvpsxm)/prices.prccm.shift())
    return np.log(levels).diff().combine_first(fallback)


def benchmark_cap(monthly, june_dates, through):
    members = read_extract("sp500_membership.csv.gz", "mbrstartdt", through, parse_dates=["mbrstartdt", "mbrenddt"])
    members = members.loc[members.indno.eq(1000500)].merge(pd.DataFrame({"mthcaldt": june_dates}), how="cross")
    active = members.mbrstartdt.le(members.mthcaldt) & (members.mbrenddt.isna() | members.mbrenddt.ge(members.mthcaldt))
    active = members.loc[active, KEYS].drop_duplicates()
    caps = active.merge(monthly[KEYS + ["me"]], on=KEYS, how="left", validate="one_to_one")
    totals = caps.groupby(caps.mthcaldt.dt.to_period("M")).me.sum(min_count=1)
    index = read_extract("sp500_monthly_cap.csv.gz", "mthcaldt", through, parse_dates=["mthcaldt"])
    index = index.loc[index.indno.eq(1000500)].sort_values("mthcaldt")
    index["month"] = index.mthcaldt.dt.to_period("M")
    fallback = index.drop_duplicates("month", keep="last").set_index("month").mthtotval/1000
    return totals.where(totals.gt(0)).combine_first(fallback)


def accounts_at_formation(formation, accounts, links):
    linked = formation[KEYS].merge(links, left_on="permno", right_on="lpermno")
    date = linked.mthcaldt
    inside = (linked.linkdt.isna() | linked.linkdt.le(date)) & (linked.linkenddt.isna() | linked.linkenddt.ge(date))
    linked = linked.loc[inside, KEYS + ["gvkey"]].drop_duplicates()
    linked = linked.loc[~linked.duplicated(KEYS, keep=False)]
    accounts = zero_fill(latest_standard(accounts))
    equity = accounts.seq.combine_first(accounts.ceq + accounts.pstk).combine_first(accounts["at"] - accounts["lt"])
    preferred = accounts.pstkrv.combine_first(accounts.pstkl).combine_first(accounts.pstk).fillna(0)
    accounts["be"] = equity + accounts.txditc.fillna(0) - preferred
    accounts["available"] = accounts.datadate + pd.DateOffset(months=6)
    fields = ["gvkey", "datadate", "available", "be", "lt", "che", "ni"]
    joined = pd.merge_asof(linked.sort_values(["mthcaldt", "gvkey"]), accounts[fields].sort_values(
        ["available", "gvkey", "datadate"]), by="gvkey", left_on="mthcaldt", right_on="available",
        direction="backward", tolerance=pd.Timedelta(days=365))
    return formation.merge(joined[KEYS + ["be", "lt", "che", "ni"]], on=KEYS, how="left", validate="one_to_one")


def trailing_average(history, formation, field, step, periods):
    lookup = history.set_index(["permno", "month"])[field]
    by_month = history.groupby("month")[field].mean()
    weights = 2 ** (-np.arange(periods)*step/3)
    result = np.zeros(len(formation))
    for lag, weight in enumerate(weights/weights.sum()):
        months = formation.month - lag*step
        keys = pd.MultiIndex.from_arrays([formation.permno, months])
        values = lookup.reindex(keys).to_numpy()
        result += weight*np.where(np.isnan(values), months.map(by_month), values)
    return result


def score(rows, caps):
    market_assets = (rows.firm_me + rows["lt"]).where(lambda value: value.gt(0))
    adjusted_equity = rows.be + .1*(rows.firm_me - rows.be)
    features = rows.assign(tlmta=rows["lt"]/market_assets, cashmta=rows.che/market_assets,
                           rsize=np.log(rows.firm_me/rows.month.map(caps)),
                           mb=rows.firm_me/adjusted_equity.mask(adjusted_equity.le(0), 1e-6),
                           price=np.log(rows.mthprc.abs().where(rows.mthprc.ne(0)).clip(upper=15)),
                           sigma=rows.sigma.fillna(rows.groupby("month").sigma.transform("mean")))
    values = features[list(COEFFICIENTS.index)].replace([np.inf, -np.inf], np.nan)
    grouped = values.groupby(rows.month)
    limited = values.clip(grouped.transform("quantile", q=.05), grouped.transform("quantile", q=.95))
    logit = -9.16 + limited.mul(COEFFICIENTS).sum(axis=1, min_count=len(COEFFICIENTS))
    return expit(logit).where(rows.nimta.notna() & rows.exret.notna())


def run(root):
    months = setup(root)["months"]
    through = months["evaluation_end"]
    evaluation_start = months["evaluation_start"]
    monthly = read_monthly(through, evaluation_start)
    history = security_history(through, evaluation_start)
    shares = monthly.loc[monthly.eligible, KEYS + ["month", "permco", "me", "mthprc", "mthret"]].copy()
    shares["firm_me"] = shares.groupby(["permco", "month"]).me.transform("sum").where(shares.permco.notna(), shares.me)
    shares["exret"] = np.log1p(shares.mthret.where(shares.mthret.gt(-1))) - shares.month.map(benchmark_return(through))
    dated = dated_attributes(monthly.loc[monthly.month.dt.month.mod(3).eq(0)], history)
    formation = dated[KEYS].merge(shares.drop(columns=["permco", "me", "mthret"]), on=KEYS, validate="one_to_one")
    formation = accounts_at_formation(formation, read_accounting(through, evaluation_start),
                                      ccm_links(through, evaluation_start=evaluation_start))
    formation["nimta"] = (formation.ni/4)/(formation.firm_me + formation["lt"]).replace(0, np.nan)
    june = formation.loc[formation.month.dt.month.eq(6)].copy()
    june["exretavg"] = trailing_average(shares, june, "exret", 1, 12)
    june["nimtaavg"] = trailing_average(formation, june, "nimta", 3, 4)
    volatility = pd.read_parquet("work/factors/daily_signals.parquet", columns=["permno", "month", "sigma"])
    volatility["month"] = pd.PeriodIndex(volatility.month, freq="M")
    june = june.merge(volatility, on=["permno", "month"], how="left", validate="one_to_one")
    caps = benchmark_cap(monthly, june.mthcaldt.unique(), through)
    june["chs_distress"] = score(june, caps)
    june["formation_year"] = june.month.dt.year
    june[["permno", "formation_year", "chs_distress"]].to_parquet("work/factors/distress_signals.parquet", index=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    run(parser.parse_args().root)


if __name__ == "__main__":
    main()

