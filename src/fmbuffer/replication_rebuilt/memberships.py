"""Holding-month portfolio assignments using the formation signals of the factor tasks."""
import argparse
from pathlib import Path

import pandas as pd

from fmbuffer.factors import portfolios, returns

from .common import WORK, SHARDS, bounds

FACTORS = sorted([*returns.ANNUAL_FACTORS, *returns.FORMATION_FACTORS, *returns.DAILY_FACTORS])
SOURCE = Path("work/factors")


def encode(member):
    for target, size, signal in (("std", "size_bin", "signal_bin"),
                                 ("ind", "neutral_size_bin", "neutral_signal_bin")):
        member[target] = (3 * (member[size] - 1) + member[signal]).fillna(0).astype("int8")
    return member[["permno", "std", "ind"]]


def assignments(factor, cross, holding_keys=None):
    annual = factor in returns.ANNUAL_FACTORS
    key = "formation_year" if annual else "formation_yyyymm"
    parts = []
    for formation, group in cross.groupby(key, sort=True):
        member = portfolios.memberships(group, factor)
        if member is not None:
            member = encode(member)
            member[key] = formation
            parts.append(member)
    if not parts:
        return pd.DataFrame(columns=["permno", "yyyymm", "std", "ind"])
    member = pd.concat(parts, ignore_index=True)
    if annual:
        # Eligibility for these daily portfolios is the holding-month assignment;
        # a missing monthly payoff does not erase an otherwise assigned stock.
        member = holding_keys.merge(member, on=["permno", key], how="inner", validate="many_to_one")
    else:
        member["yyyymm"] = portfolios.next_month(member.formation_yyyymm.to_numpy())
    return member[["permno", "yyyymm", "std", "ind"]]


def run(root, shard):
    first, last = bounds(root)
    annual = pd.read_parquet(SOURCE / "annual_signals.parquet")
    annual = annual.merge(pd.read_parquet(SOURCE / "distress_signals.parquet"),
                          on=["permno", "formation_year"], how="left", validate="one_to_one")
    holding = pd.read_parquet(SOURCE / "holdings.parquet", columns=["permno", "yyyymm", "formation_year"])
    formation = pd.read_parquet(SOURCE / "monthly_formation.parquet")
    daily = pd.read_parquet(SOURCE / "daily_signals.parquet")
    dates = pd.PeriodIndex(daily.month, freq="M")
    daily["formation_yyyymm"] = dates.year * 100 + dates.month
    formation = formation.merge(daily.drop(columns=["month", "sigma"]), on=["permno", "formation_yyyymm"],
                                 how="left", validate="one_to_one")
    parts = []
    for factor in FACTORS[shard::SHARDS]:
        if factor in returns.ANNUAL_FACTORS:
            cross = annual.rename(columns={"me": "formation_me", "primaryexch": "exchange"}).copy()
            cross["z"] = cross["booktomarket" if factor == "size" else factor]
        else:
            cross = formation.rename(columns={"me": "formation_me", "primaryexch": "exchange"}).copy()
            cross["z"] = cross[factor]
        member = assignments(factor, cross, holding)
        parts.append(member.loc[member.yyyymm.between(first, last)].assign(factor=factor))
    result = pd.concat(parts, ignore_index=True)
    if result.duplicated(["factor", "permno", "yyyymm"]).any():
        raise ValueError("Repeated holding-month assignments")
    WORK.mkdir(parents=True, exist_ok=True)
    result.to_parquet(WORK / f"memberships_{shard}.parquet", index=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("shard", type=int, choices=range(SHARDS))
    args = parser.parse_args()
    run(args.root, args.shard)


if __name__ == "__main__":
    main()
