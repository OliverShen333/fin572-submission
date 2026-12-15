"""Standard and industry-neutral monthly returns of every rebuilt factor."""
import argparse
from pathlib import Path

import pandas as pd

from fmbuffer.buffer.common import setup

from . import portfolios
INPUT = Path("work/factors")
ANNUAL_FACTORS = (
    "abnormalinvestment accruals accruals_beme assetgrowth aturnoverchg booktomarket cashflowtoequity chs_distress debtissuance "
    "earningsprice enterprisemultiple ffprofitability grossprofitability indadjcapxgrowth inventorygrowth "
    "investmenttoassets investmenttocapital invgrowthrate leverage netoperatingassets netwcap_changes oscore "
    "piotroskiF profitability profitmargin qmj returnonequity salesgrowth salesminusinventory salestoprice "
    "shareissuance1 shareissuance5 size sustainablegrowth total_xfin zscore"
).split()
FORMATION_FACTORS = ("firmage", "nomprice", "ltrev")
DAILY_FACTORS = ("amihud", "gkm_voldist", "idiosyncraticvol", "marketbeta")


def run(root):
    months = setup(root)["months"]
    first, through = months["sample_start"], months["evaluation_end"]
    annual = pd.read_parquet(INPUT / "annual_signals.parquet")
    distress = pd.read_parquet(INPUT / "distress_signals.parquet")
    annual = annual.merge(distress, on=["permno", "formation_year"], how="left", validate="one_to_one")
    holdings = pd.read_parquet(INPUT / "holdings.parquet")
    formation = pd.read_parquet(INPUT / "monthly_formation.parquet")
    stock_months = pd.read_parquet(INPUT / "stock_months.parquet")
    industry = pd.read_parquet(INPUT / "industry_returns.parquet")
    daily = pd.read_parquet(INPUT / "daily_signals.parquet")
    daily["formation_yyyymm"] = pd.PeriodIndex(daily.month, freq="M").year*100 + pd.PeriodIndex(daily.month, freq="M").month
    formation = formation.merge(daily.drop(columns=["month", "sigma"]), on=["permno", "formation_yyyymm"], how="left", validate="one_to_one")
    first_year = first//100 - (first % 100 <= 6)
    last_year = through//100 - (1 if through % 100 < 6 else 0)
    parts = []
    for factor in ANNUAL_FACTORS:
        cross = pd.DataFrame({"permno": annual.permno, "formation_year": annual.formation_year, "formation_me": annual.me,
                              "exchange": annual.primaryexch, "industry": annual.industry,
                              "z": annual["booktomarket" if factor == "size" else factor]})
        parts.append(portfolios.annual_factor(factor, cross, holdings, first_year, last_year).assign(factor=factor))
    for factor in (*FORMATION_FACTORS, *DAILY_FACTORS):
        cross = formation.rename(columns={"me": "formation_me", "primaryexch": "exchange"})[
            ["permno", "formation_yyyymm", "formation_me", "exchange", "industry", factor]].rename(columns={factor: "z"})
        cross = cross.loc[cross.z.notna()]
        parts.append(portfolios.monthly_factor(factor, cross, stock_months, industry, first, through).assign(factor=factor))
    result = pd.concat(parts, ignore_index=True)
    result.to_parquet("work/factor_portfolios.parquet", index=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    run(parser.parse_args().root)


if __name__ == "__main__":
    main()
