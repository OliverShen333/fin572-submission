"""Monthly characteristic panel, NYSE percentiles and characteristic clusters."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from fmbuffer.buffer.common import random_seed
from fmbuffer.factors import annual_signals, daily_signals, quality
from fmbuffer.factors.common import ccm_links, dated_attributes
from fmbuffer.factors.common import read_extract
from fmbuffer.factors.market import read_monthly
from fmbuffer.factors.portfolios import next_month
from fmbuffer.replication.inputs import external_factors

from .common import WORK, SHARDS, bounds, years

FIELDS = ["size", "booktomarket", "ffprofitability", "assetgrowth", "ltrev", "idiosyncraticvol", "qmj", "marketbeta"]


def quality_accounts(pulls):
    """Accounting values retain missing fields and use exact fiscal-calendar lags."""
    data = annual_signals.standard_format(pulls)
    data = data.loc[~data.duplicated(["gvkey", "datadate"], keep=False)].copy()
    data["fiscal_calendar_year"] = data.datadate.dt.year
    data["at"] = data["at"].where(data["at"].ne(0))
    equity = data.seq.combine_first(data.ceq + data.pstk).combine_first(data["at"] - data["lt"])
    preferred = data.pstkrv.combine_first(data.pstkl).combine_first(data.pstk).fillna(0)
    data["be"] = equity + data.txditc.fillna(0) - preferred
    data["wc"] = data.act - data.lct - data.che + data.dlc + data.txp
    prior = data.sort_values("datadate").drop_duplicates(["gvkey", "fiscal_calendar_year"], keep="last")
    prior = prior[["gvkey", "fiscal_calendar_year", "wc", "ib"]].rename(columns={"wc": "l1wc", "ib": "l1ib"})
    prior["fiscal_calendar_year"] += 1
    return data.merge(prior, on=["gvkey", "fiscal_calendar_year"], how="left", validate="many_to_one")


def monthly_quality(monthly, history, through):
    """Six-month accounting availability and monthly profitability, growth and safety ranks."""
    pulls = annual_signals.read_accounting(through)
    raw = quality_accounts(pulls)
    links = ccm_links(through)
    dated = dated_attributes(monthly, history)
    keys = ["permno", "mthcaldt"]
    linked = dated.merge(links, left_on="permno", right_on="lpermno")
    linked = linked.loc[(linked.linkdt.isna() | linked.linkdt.le(linked.mthcaldt))
                        & (linked.linkenddt.isna() | linked.linkenddt.ge(linked.mthcaldt))][keys + ["gvkey"]].drop_duplicates()
    linked = dated.merge(linked.loc[~linked.duplicated(keys, keep=False)], on=keys, validate="one_to_one")
    accounts = raw.copy()
    accounts["available"] = accounts.datadate + pd.DateOffset(months=6)
    panel = pd.merge_asof(linked.sort_values(["mthcaldt", "gvkey"]), accounts.sort_values(["available", "gvkey", "datadate"]),
                          by="gvkey", left_on="mthcaldt", right_on="available", direction="backward",
                          tolerance=pd.Timedelta(days=365))
    panel = panel.loc[panel.available.notna()].copy()
    panel["month"] = panel.mthcaldt.dt.to_period("M")
    panel["formation_year"] = panel.month.dt.year
    december = monthly.loc[monthly.month.dt.month.eq(12), ["permno", "month", "me"]].copy()
    december["formation_year"] = december.month.dt.year + 1
    panel = panel.merge(december[["permno", "formation_year", "me"]].rename(columns={"me": "december_me"}),
                         on=["permno", "formation_year"], how="left", validate="many_to_one")
    panel["cashflow"] = panel.ib + panel.dp - (panel.wc - panel.l1wc) - panel.capx
    panel["roe"] = annual_signals.divide(panel.ib, panel.be)
    panel["adj_shares"] = (panel.csho * panel.ajex).where(panel.csho.gt(0) & panel.ajex.gt(0))
    for field, value in {"at": panel["at"], "gp": panel.sale - panel.cogs, "be": panel.be, "ib": panel.ib,
                         "cf": panel.cashflow, "sale": panel.sale}.items():
        panel["adj_" + field] = annual_signals.divide(value, panel.adj_shares)
    # The characteristic-panel producer uses this accounting proxy in its
    # safety score; factor portfolios use their own annual quality score.
    panel["oiadp"] = panel.ni + panel.xint + panel.txp
    panel["formation_year"] = panel.month
    return quality.score(panel.copy(), panel)[["permno", "month", "qmj"]]


def monthly_beta(monthly, public, through):
    factors = external_factors(public, through).reset_index()
    factors["month"] = pd.PeriodIndex(factors.yyyymm.astype(str), freq="M")
    rows = monthly[["permno", "month", "mthret"]].merge(factors[["month", "mktrf", "rf"]], on="month")
    rows["y"] = rows.mthret - rows.rf
    rows = rows.dropna(subset=["y", "mktrf"])
    terms = rows[["permno", "month", "y"]].copy()
    terms["n"], terms["yy"], terms["mkt_rf"] = 1., rows.y ** 2, rows.mktrf
    terms["mkt_rf_y"], terms["mkt_rf_mkt_rf"] = rows.mktrf * rows.y, rows.mktrf ** 2
    stats = daily_signals.rolling_months(terms.set_index(["permno", "month"]).sort_index(), 60)
    return daily_signals.regression(stats, ["mkt_rf"], 24, 2)[1].rename("marketbeta").reset_index()


def panel(root):
    first, last = bounds(root)
    monthly = read_monthly(last)
    formed = pd.read_parquet("work/factors/monthly_formation.parquet")
    formed["month"] = pd.PeriodIndex(formed.formation_yyyymm.astype(str), freq="M")
    formed["formation_year"] = formed.month.dt.year - formed.month.dt.month.lt(6).astype(int)
    annual = pd.read_parquet("work/factors/annual_signals.parquet")
    columns = ["permno", "formation_year", "me", *FIELDS[1:4]]
    formed = formed.merge(annual[columns].rename(columns={"me": "size"}), on=["permno", "formation_year"],
                           how="left", validate="many_to_one")
    stats = pd.concat([pd.read_parquet(f"work/factors/daily_statistics_{shard}.parquet") for shard in range(SHARDS)],
                      ignore_index=True)
    stats["month"] = pd.PeriodIndex(stats.month, freq="M")
    stats = stats.loc[stats.month.le(pd.Period(str(last), freq="M"))].set_index(["permno", "month"]).sort_index()
    volatility = daily_signals.regression(stats, daily_signals.FACTORS, 15, 4)[0].rename("idiosyncraticvol")
    formed = formed.merge(volatility.reset_index(), on=["permno", "month"], how="left", validate="one_to_one")
    formed = formed.merge(monthly_beta(monthly, Path("raw/public"), last), on=["permno", "month"], how="left", validate="one_to_one")
    history = read_extract("security_history.csv.gz", "secinfostartdt", last)
    formed = formed.merge(monthly_quality(monthly, history, last), on=["permno", "month"], how="left", validate="one_to_one")
    formed = formed.merge(monthly[["permno", "month", "mthret"]], on=["permno", "month"], how="left", validate="one_to_one")
    formed["yyyymm"] = formed.formation_yyyymm
    payoff = monthly[["permno", "yyyymm", "mthret"]].rename(columns={"mthret": "retnm"})
    formed["payoff_month"] = next_month(formed.yyyymm.to_numpy())
    formed = formed.merge(payoff.rename(columns={"yyyymm": "payoff_month"}), on=["permno", "payoff_month"],
                           how="left", validate="one_to_one")
    formed = formed.loc[formed.yyyymm.ge(first // 100 * 100 + 6) & formed.payoff_month.le(last)].copy()
    WORK.mkdir(parents=True, exist_ok=True)
    formed.drop(columns="month").to_parquet(WORK / "characteristics.parquet", index=False)


def percentile_ranks(frame, fields):
    """NYSE rank interpolation retains the source's global value ordering."""
    frame = frame.sort_values(["permno", "yyyymm"]).set_index(["yyyymm", "permno"])
    result = frame[["primaryexch", *fields]].copy()
    for index, field in enumerate(fields):
        data = result[["primaryexch", field]].dropna()
        rank = data.loc[data.primaryexch.eq("N"), field].groupby(level=0).rank()
        data["p"] = rank / (rank.groupby(level=0).max() + 1)
        for method, edge in (("idxmin", 0.), ("idxmax", 1.)):
            keys = getattr(data[field].groupby(level=0), method)()
            data.loc[keys, "p"] = data.loc[keys, "p"].fillna(edge)
        result[f"p{index}"] = data.sort_values(field).p.interpolate()
    return result[[f"p{i}" for i in range(len(fields))]].reset_index()


def ranks(root):
    frame = pd.read_parquet(WORK / "characteristics.parquet").dropna(subset=FIELDS[:4])
    for kind, fields in (("small", FIELDS[:4]), ("big", FIELDS)):
        use = frame.loc[frame.yyyymm.mod(100).eq(6)] if kind == "small" else frame
        percentile_ranks(use, fields).to_parquet(WORK / f"ranks_{kind}.parquet", index=False)


def clusters(root, shard):
    from sklearn.cluster import AgglomerativeClustering, KMeans
    first, last = bounds(root)
    seed = random_seed(root)
    for kind, count in (("small", 4), ("big", 8)):
        parts = []
        fields = [f"p{i}" for i in range(count)]
        for year in years(first, last, shard):
            rng = np.random.RandomState(seed + year - first // 100 + (10000 if kind == "big" else 0))
            table = pd.read_parquet(WORK / f"ranks_{kind}.parquet",
                                    filters=[("yyyymm", ">=", year * 100 + 1), ("yyyymm", "<=", year * 100 + 12)])
            for month, group in table.groupby("yyyymm", sort=True):
                group = group.dropna(subset=fields).copy()
                if len(group) < 100:
                    continue
                for number in (10, 25, 50, 100):
                    if kind == "small" or number in (25, 50):
                        group[f"kmeans{number}"] = KMeans(n_clusters=number, init="k-means++", n_init=100,
                                                          tol=1e-6, random_state=rng).fit(group[fields]).labels_
                    group[f"ward{number}"] = AgglomerativeClustering(n_clusters=number).fit(group[fields]).labels_
                parts.append(group.drop(columns=fields))
        columns = ["permno", "yyyymm", *[f"{method}{number}" for number in (10, 25, 50, 100)
                                         for method in ("kmeans", "ward") if kind == "small" or method == "ward" or number in (25, 50)]]
        result = pd.concat(parts, ignore_index=True) if parts else pd.DataFrame(columns=columns)
        result.to_parquet(WORK / f"clusters_{kind}_{shard}.parquet", index=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("command", choices=("panel", "ranks", "clusters"))
    parser.add_argument("shard", type=int, nargs="?", choices=range(SHARDS))
    args = parser.parse_args()
    if args.command == "clusters":
        clusters(args.root, args.shard)
    else:
        {"panel": panel, "ranks": ranks}[args.command](args.root)


if __name__ == "__main__":
    main()
