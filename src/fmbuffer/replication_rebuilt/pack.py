"""Serialize daily factors, industry returns and characteristic momentum inputs."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from fmbuffer.factors.common import percentiles
from fmbuffer.factors.daily_signals import french_daily
from fmbuffer.replication.inputs import external_factors

from .common import ALIASES, DEST, WORK, SHARDS, bounds, write_stata
from .memberships import FACTORS


def cluster_momentum(characteristics, clusters, kind):
    """Value-weight current and following returns within each eligible cluster."""
    data = characteristics.copy()
    cutoff = data.loc[data.primaryexch.eq("N")].groupby("yyyymm").me.apply(lambda value: percentiles(value, [.2])[0])
    data = data.loc[data.me.gt(data.yyyymm.map(cutoff))].copy()
    data = data.merge(clusters, on=["permno", "yyyymm"], how="left", validate="one_to_one")
    data = data.sort_values(["permno", "yyyymm"])
    ordinal = data.yyyymm // 100 * 12 + data.yyyymm % 100
    parts = []
    columns = [column for column in clusters if column.startswith(("kmeans", "ward"))]
    for column in columns:
        member = data[column]
        if kind == "small":
            formation = ordinal.where(member.notna()).groupby(data.permno).ffill()
            member = member.groupby(data.permno).ffill().where(ordinal.sub(formation).between(0, 11))
        rows = data.assign(cluster=member).dropna(subset=["cluster"])
        count = rows.groupby(["yyyymm", "cluster"]).permno.transform("count")
        rows = rows.loc[count.ge(10)].dropna(subset=["me", "retnm", "mthret"]).copy()
        rows["weighted"] = rows.me * rows.retnm
        rows["weighted_signal"] = rows.me * rows.mthret
        totals = rows.groupby(["payoff_month", "cluster"])[["me", "weighted", "weighted_signal"]].sum()
        totals["ret"] = totals.weighted / totals.me
        totals["signal"] = totals.weighted_signal / totals.me
        totals = totals.reset_index()
        median = totals.groupby("payoff_month").signal.transform("median")
        totals["side"] = np.sign(totals.signal - median)
        sides = totals.loc[totals.side.ne(0)].groupby(["payoff_month", "side"]).ret.mean().unstack("side")
        value = sides.reindex(columns=[-1., 1.])[1.] - sides.reindex(columns=[-1., 1.])[-1.]
        name = column + ("_big" if kind == "big" else "")
        parts.append(value.rename(name))
    return pd.concat(parts, axis=1).rename_axis("yyyymm").reset_index()


def characteristics(root):
    data = pd.read_parquet(WORK / "characteristics.parquet")
    for kind in ("small", "big"):
        clusters = pd.concat([pd.read_parquet(WORK / f"clusters_{kind}_{shard}.parquet") for shard in range(SHARDS)],
                             ignore_index=True)
        name = "characteristicmomentum" + ("_big" if kind == "big" else "") + ".dta"
        write_stata(cluster_momentum(data, clusters, kind), name)


def factors(root):
    first, last = bounds(root)
    daily = pd.concat([pd.read_parquet(WORK / f"daily_factors_{shard}.parquet") for shard in range(SHARDS)], ignore_index=True)
    daily = daily.sort_values(["factorname", "date"], ignore_index=True)
    if daily.duplicated(["factorname", "date"]).any():
        raise ValueError("Repeated daily factor returns")
    daily["factorid"] = daily.factorname.map({name: index + 1 for index, name in enumerate(FACTORS)})
    write_stata(daily[["factorid", "factorname", "date", "factorret", "factorret_in"]], "fmfactors_daily.dta")
    industry = pd.concat([pd.read_parquet(WORK / f"daily_industries_{shard}.parquet") for shard in range(SHARDS)], ignore_index=True)
    industry["yyyymmdd"] = industry.date.dt.year * 10000 + industry.date.dt.month * 100 + industry.date.dt.day
    industry["industryid"] = industry.industryid.astype("int32")
    if industry.duplicated(["industryid", "date"]).any():
        raise ValueError("Repeated daily industry returns")
    write_stata(industry.sort_values(["industryid", "date"]), "industryreturns_daily.dta")


def beta_controls(root):
    first, last = bounds(root)
    monthly = pd.read_stata(DEST / "fmfactors.dta", convert_categoricals=False)
    daily = pd.read_stata(DEST / "fmfactors_daily.dta", convert_categoricals=False)
    retained = pd.concat([pd.read_parquet(WORK / f"beta_daily_{shard}.parquet") for shard in range(SHARDS)], ignore_index=True)
    public = Path("raw/public")
    ff_month = external_factors(public, last)[["mktrf", "rf"]].reset_index()
    ff_day = french_daily(last).rename(columns={"dlycaldt": "date", "mkt_rf": "mktrf"})
    ff_day["yyyymmdd"] = ff_day.date.dt.year * 10000 + ff_day.date.dt.month * 100 + ff_day.date.dt.day
    for frequency, key, frame, benchmark in (("monthly", "yyyymm", monthly, ff_month),
                                             ("daily", "date", daily, ff_day[["date", "yyyymmdd", "mktrf", "rf"]])):
        portfolio = frame.loc[frame.factorname.isin(ALIASES)].pivot(index=key, columns="factorname", values="factorret")
        portfolio = portfolio.rename(columns=ALIASES)
        for name in (("cma", "ltrev", "rvar", "bab") if frequency == "monthly" else ("cma",)):
            portfolio[name] *= -1
        if frequency == "daily":
            controls = retained.pivot(index="date", columns="factorname", values="factorret").rename(columns=ALIASES)
            portfolio = portfolio.drop(columns=["ltrev", "rvar", "bab"]).join(controls, how="outer", validate="one_to_one")
        result = benchmark.merge(portfolio.reset_index(), on=key, how="outer", validate="one_to_one").sort_values(key)
        write_stata(result, f"fm_{frequency}factors3.dta")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("command", choices=("characteristics", "factors", "beta_controls"))
    args = parser.parse_args()
    {"characteristics": characteristics, "factors": factors, "beta_controls": beta_controls}[args.command](args.root)


if __name__ == "__main__":
    main()
