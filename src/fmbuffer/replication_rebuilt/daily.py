"""Daily six-cell factor returns and capitalization-weighted industry returns."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from fmbuffer.factors.common import dated_attributes, industry20_map, read_extract
from fmbuffer.factors.market import read_monthly

from .common import WORK, SHARDS, bounds, daily_file, years
from .memberships import assignments


def factor_returns(daily, member, factor):
    """Missing payoffs contribute zero numerator and retain their positive weight."""
    merged = daily.merge(member, on=["permno", "yyyymm"], how="inner", validate="many_to_one")
    dates = np.sort(daily.date.unique())
    output = pd.DataFrame(index=pd.DatetimeIndex(dates, name="date"))
    for label, target in (("std", "factorret"), ("ind", "factorret_in")):
        valid = merged[label].between(1, 6) & merged.dlyprevcap.gt(0)
        rows = merged.loc[valid].copy()
        rows["weighted"] = rows.dlyprevcap * rows.dlyret.fillna(0)
        grouped = rows.groupby(["date", label])[["weighted", "dlyprevcap"]].sum()
        cell = (grouped.weighted / grouped.dlyprevcap).unstack(label).reindex(index=dates, columns=range(1, 7))
        if factor == "size":
            value = (cell[1] + cell[2] + cell[3]) / 3 - (cell[4] + cell[5] + cell[6]) / 3
        else:
            value = (cell[3] + cell[6] - cell[1] - cell[4]) / 2
        output[target] = value
    return output.dropna(how="all").reset_index().assign(factorname=factor)


def industry_returns(daily, classification):
    """Dated common-share eligibility and observed daily payoff; no month-end survival gate."""
    rows = daily.merge(classification, on=["permno", "yyyymm"], how="inner", validate="many_to_one")
    rows = rows.loc[rows.dlyprevcap.gt(0) & rows.dlyret.notna() & rows.industryid.notna()].copy()
    rows["weighted"] = rows.dlyprevcap * rows.dlyret
    total = rows.groupby(["date", "industryid"])[["weighted", "dlyprevcap"]].sum()
    return (total.weighted / total.dlyprevcap).rename("mgindustryret").reset_index()


def run(root, shard):
    first, last = bounds(root)
    monthly = read_monthly(last)
    history = read_extract("security_history.csv.gz", "secinfostartdt", last)
    # Security attributes are evaluated at the current month end; eligibility
    # for daily returns depends on daily capitalization rather than monthly cap.
    rows = monthly.assign(me=1., mthdelflg="N")
    classified = dated_attributes(rows, history)
    classified["yyyymm"] = classified.mthcaldt.dt.year * 100 + classified.mthcaldt.dt.month
    sic = classified.siccd
    lookup = industry20_map(root)
    classified["industryid"] = pd.Series(lookup[(sic.fillna(0).astype(int) // 100).clip(0, 99)],
                                          index=classified.index).where(sic.between(1, 9998))
    character = pd.read_parquet(WORK / "characteristics.parquet")
    beta_members = {}
    for factor in ("ltrev", "idiosyncraticvol", "marketbeta"):
        cross = character[["permno", "formation_yyyymm", "me", "primaryexch", "industry", factor]].rename(
            columns={"me": "formation_me", "primaryexch": "exchange"}).copy()
        cross["z"] = cross[factor]
        beta_members[factor] = assignments(factor, cross)
    factor_parts, industry_parts, beta_parts = [], [], []
    for year in years(first, last, shard):
        daily = pd.read_csv(daily_file(year), usecols=["permno", "dlycaldt", "dlyret", "dlyprevcap"],
                            parse_dates=["dlycaldt"]).rename(columns={"dlycaldt": "date"})
        daily["yyyymm"] = daily.date.dt.year * 100 + daily.date.dt.month
        if daily.duplicated(["permno", "date"]).any():
            raise ValueError("Repeated daily security records")
        bounded = daily.loc[daily.yyyymm.between(first, last)]
        for index in range(SHARDS):
            member = pd.read_parquet(WORK / f"memberships_{index}.parquet",
                                     filters=[("yyyymm", ">=", year * 100 + 1), ("yyyymm", "<=", year * 100 + 12)])
            for factor, group in member.groupby("factor", sort=True):
                factor_parts.append(factor_returns(bounded, group.drop(columns="factor"), factor))
        industry_parts.append(industry_returns(daily.loc[daily.yyyymm.between(first // 100 * 100 + 1, last)],
                                               classified[["permno", "yyyymm", "industryid"]]))
        for factor, member in beta_members.items():
            beta_parts.append(factor_returns(bounded, member, factor))
    WORK.mkdir(parents=True, exist_ok=True)
    for parts, name, columns in ((factor_parts, "daily_factors", ["date", "factorname", "factorret", "factorret_in"]),
                                  (industry_parts, "daily_industries", ["date", "industryid", "mgindustryret"]),
                                  (beta_parts, "beta_daily", ["date", "factorname", "factorret", "factorret_in"])):
        schema = {column: "datetime64[ns]" if column == "date" else "object" if column == "factorname" else "float64"
                  for column in columns}
        result = pd.concat(parts, ignore_index=True) if parts else pd.DataFrame(columns=columns).astype(schema)
        result.to_parquet(WORK / f"{name}_{shard}.parquet", index=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("shard", type=int, choices=range(SHARDS))
    args = parser.parse_args()
    run(args.root, args.shard)


if __name__ == "__main__":
    main()
