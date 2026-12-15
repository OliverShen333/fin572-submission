"""Two-by-three value-weighted sorts and the long-short factor returns built from them.

Stocks are split at the NYSE median of market equity and at the NYSE 30th and 70th percentiles of the
signal. The industry-neutral version subtracts the equal-weighted industry mean of the signal before
the signal sort. A signal that takes at most three distinct values uses those values as the bins.
"""
import numpy as np
import pandas as pd

from .common import percentiles

KEY = ["permno", "formation_yyyymm"]
BIN_COLUMNS = ["size_bin", "signal_bin", "neutral_size_bin", "neutral_signal_bin"]


def memberships(cross, factor):
    """Bin assignment for one cross-section with columns permno, formation_me, exchange, industry, z."""
    usable = cross.loc[np.isfinite(cross.z) & cross.formation_me.gt(0)]
    if usable.empty:
        return None
    z = usable.z.to_numpy()
    nyse = usable.exchange.eq("N").to_numpy()
    size = usable.formation_me.to_numpy()
    median = percentiles(size[nyse], [.5])[0]
    if not np.isfinite(median):
        return None
    size_bin = np.where(size <= median, 1., 2.)
    low, high = percentiles(z[nyse], [.3, .7])
    signal_bin = np.select([z <= low, z <= high], [1., 2.], default=3.)
    signal_bin[z == z.max()] = 3.
    values = np.unique(z)
    discrete = len(values) <= 3
    if discrete:
        labels = [3.] if len(values) == 1 else [1., 3.] if len(values) == 2 else [1., 2., 3.]
        signal_bin = pd.Series(z).map(dict(zip(values, labels))).to_numpy()
    industry = usable.industry
    center = pd.Series(z, index=usable.index).groupby(industry).transform("mean").to_numpy()
    relative = z - center
    low, high = percentiles(relative[nyse], [.3, .7])
    neutral_bin = np.select([relative <= low, relative <= high], [1., 2.], default=3.)
    neutral_bin[~np.isfinite(relative) | ~np.isfinite(low) | ~np.isfinite(high)] = np.nan
    if discrete:
        neutral_bin = signal_bin.copy()
    neutral_bin[industry.isna().to_numpy()] = np.nan
    neutral_size = size_bin
    if factor == "size":
        adjusted = usable.formation_me - usable.formation_me.groupby(industry).transform("mean")
        cut = percentiles(adjusted.to_numpy()[nyse], [.5])[0]
        neutral_size = np.where(adjusted.le(cut).to_numpy(), 1., 2.)
        neutral_size[adjusted.isna().to_numpy() | ~np.isfinite(cut)] = np.nan
        neutral_size[industry.isna().to_numpy()] = np.nan
    result = usable[["permno"]].copy()
    result["size_bin"], result["signal_bin"] = size_bin, signal_bin
    result["neutral_size_bin"], result["neutral_signal_bin"] = neutral_size, neutral_bin
    return result


def leg_returns(positions, factor):
    """Monthly standard and industry-neutral long-short returns from value-weighted cell returns."""
    months = np.sort(positions.yyyymm.unique())
    result = pd.DataFrame(index=months)
    for neutral, size_name, signal_name in ((False, "size_bin", "signal_bin"), (True, "neutral_size_bin", "neutral_signal_bin")):
        rows = positions.loc[positions[size_name].notna() & positions[signal_name].notna()]
        if neutral:
            rows = rows.loc[rows.iretnm.notna()]
        cell = (rows[size_name].astype(int) - 1)*3 + rows[signal_name].astype(int) - 1
        rows = rows.assign(cell=cell, weighted=rows.me*rows.retnm)
        total = rows.groupby(["yyyymm", "cell"])[["weighted", "me"]].sum()
        mean = (total.weighted/total.me).unstack("cell").reindex(index=months, columns=range(6))
        if factor == "size":
            value = (mean[0] + mean[1] + mean[2])/3 - (mean[3] + mean[4] + mean[5])/3
        else:
            value = (mean[2] + mean[5] - mean[0] - mean[3])/2
        result["factorret_in" if neutral else "factorret"] = value
    result.index.name = "yyyymm"
    return result.reset_index()


def annual_factor(factor, cross, holdings, first_year, last_year):
    """June-formed factor: one sort per formation year held for the following twelve months."""
    parts = []
    paid = holdings.loc[holdings.me.gt(0) & holdings.retnm.notna()]
    held_by_year = {year: frame for year, frame in paid.groupby("formation_year")}
    for year in range(first_year, last_year + 1):
        group = cross.loc[cross.formation_year.eq(year)]
        member = memberships(group, factor) if len(group) else None
        held = held_by_year.get(year)
        if member is None or held is None:
            continue
        positions = held.merge(member, on="permno", how="inner")
        parts.append(leg_returns(positions, factor))
    return pd.concat(parts, ignore_index=True).drop_duplicates("yyyymm")


def next_month(yyyymm):
    return np.where(yyyymm % 100 == 12, (yyyymm//100 + 1)*100 + 1, yyyymm + 1)


def monthly_factor(factor, cross, stock_months, industry_returns, first, through):
    """Monthly-formed factor: one sort per formation month held for the following month.

    `cross` carries permno, formation_yyyymm, formation_me, exchange, industry and z. Holdings use the
    formation-month equity as weight, the next-month return and the next-month return of the stock's industry.
    """
    parts = []
    for formation, group in cross.groupby("formation_yyyymm", sort=True):
        member = memberships(group, factor)
        if member is not None:
            parts.append(member.merge(group[["permno", "formation_me"]], on="permno").assign(formation_yyyymm=formation))
    member = pd.concat(parts, ignore_index=True)
    member["yyyymm"] = next_month(member.formation_yyyymm.to_numpy())
    member = member.loc[member.yyyymm.between(first, through)]
    realized = stock_months[["permno", "yyyymm", "mthret"]].rename(columns={"mthret": "retnm"})
    industry = stock_months[["permno", "yyyymm", "holding_industry"]].rename(columns={"yyyymm": "formation_yyyymm"})
    positions = member.merge(realized, on=["permno", "yyyymm"], how="left", validate="one_to_one")
    positions = positions.merge(industry, on=["permno", "formation_yyyymm"], how="left", validate="many_to_one")
    positions = positions.merge(industry_returns, on=["yyyymm", "holding_industry"], how="left", validate="many_to_one")
    positions = positions.rename(columns={"formation_me": "me"})
    positions = positions.loc[positions.me.gt(0) & positions.retnm.notna()]
    return leg_returns(positions, factor)
