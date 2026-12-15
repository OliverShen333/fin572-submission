"""Monthly industry returns and size/value portfolio momentum."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from fmbuffer.factors import mg20
from fmbuffer.factors import market
from fmbuffer.factors.common import percentiles, industry49_lookup

from .common import bounds, write_stata


def momentum(frame, key, value):
    """Equal-weighted extreme-median portfolios, with a calendar-month lag."""
    wide = frame.pivot(index="yyyymm", columns=key, values=value).sort_index()
    months = pd.period_range(str(wide.index.min()), str(wide.index.max()), freq="M")
    wide = wide.reindex(months.year * 100 + months.month)
    signal = wide.shift(1)
    median = signal.median(axis=1)
    high = wide.where(signal.gt(median, axis=0)).mean(axis=1)
    low = wide.where(signal.lt(median, axis=0)).mean(axis=1)
    return (high - low).rename_axis("yyyymm")


def portfolio_returns(annual, holding):
    """NYSE June deciles and independent five-by-five sorts, held July to June."""
    result = []
    for year, group in annual.groupby("formation_year", sort=True):
        for family, count in (("sz_", 10), ("bm_", 10), ("sz_bm_", 5)):
            fields = ["me"] if family == "sz_" else ["me", "booktomarket"]
            cross = group.dropna(subset=fields).copy()
            nyse = cross.primaryexch.eq("N")
            if not nyse.any():
                continue

            def bins(column):
                cuts = percentiles(cross.loc[nyse, column], np.arange(1, count) / count)
                return np.searchsorted(cuts, cross[column], side="left") + 1

            cross["portfolio"] = bins("me") if family == "sz_" else bins("booktomarket")
            if family == "sz_bm_":
                cross["portfolio"] = (bins("me") - 1) * 5 + bins("booktomarket")
            rows = holding.loc[holding.formation_year.eq(year)].merge(cross[["permno", "portfolio"]],
                                                                     on="permno", validate="many_to_one")
            rows = rows.dropna(subset=["me", "retnm"]).copy()
            rows["weighted"] = rows.me * rows.retnm
            totals = rows.groupby(["yyyymm", "portfolio"])[["weighted", "me"]].sum()
            part = (totals.weighted / totals.me).rename("ret").reset_index()
            result.append(part.assign(family=family))
    return pd.concat(result, ignore_index=True)


def run(root):
    first, last = bounds(root)
    industries = mg20.industry_returns(root, first // 100 * 100 + 1, last)
    industries = industries.rename(columns={"industry": "industryid", "return": "mgindustryret"})
    industries["dateindex"] = (industries.yyyymm // 100 - 1900) * 12 + industries.yyyymm % 100
    write_stata(industries, "industryreturns.dta")
    industry = pd.read_parquet("work/factors/industry_returns.parquet").rename(
        columns={"holding_industry": "industry", "iretnm": "return"})
    industry = industry.loc[industry.yyyymm.between(first, last)]
    write_stata(momentum(industry, "industry", "return").rename("imom2").reset_index(), "ff49_industry_momentum.dta")
    annual = pd.read_parquet("work/factors/annual_signals.parquet")
    # The June before the first sample month supplies the momentum signal's
    # preceding June return, through the preceding formation year's portfolio.
    monthly = market.read_monthly(last)
    preceding = pd.Period(str(first), freq="M") - 1
    holding, _ = market.holdings(monthly, industry49_lookup(), preceding.year * 100 + preceding.month, last)
    portfolios = portfolio_returns(annual, holding)
    parts = [momentum(group, "portfolio", "ret").rename(family + "mom")
             for family, group in portfolios.groupby("family", sort=True)]
    write_stata(pd.concat(parts, axis=1).reset_index().query("yyyymm <= @last"), "lewellenmomentum.dta")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    run(parser.parse_args().root)


if __name__ == "__main__":
    main()
