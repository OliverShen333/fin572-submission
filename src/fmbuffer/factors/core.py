"""Core panels: monthly stock records, June accounting signals, monthly price signals and industry returns."""
import argparse
from pathlib import Path

import pandas as pd

from fmbuffer.buffer.common import setup

from . import annual_signals, market, monthly_signals, quality
from .common import industry49_lookup, security_history

OUTPUT = Path("work/factors")


def run(root):
    months = setup(root)["months"]
    first, through = months["sample_start"], months["evaluation_end"]
    OUTPUT.mkdir(parents=True, exist_ok=True)
    lookup = industry49_lookup()
    evaluation_start = months["evaluation_start"]
    monthly = market.read_monthly(through, evaluation_start)
    held, industry = market.holdings(monthly, lookup, first, through)
    history = security_history(through, evaluation_start)
    pulls = annual_signals.read_accounting(through, evaluation_start)
    joined, signals, records, links = annual_signals.build(monthly, history, pulls, first, through, evaluation_start=evaluation_start)
    score = quality.build(monthly, history, annual_signals.latest_standard(pulls), records, links)
    annual = pd.concat([joined[["permno", "formation_year", "me", "primaryexch", "industry"]], signals], axis=1)
    annual = annual.merge(score, on=["permno", "formation_year"], how="left", validate="one_to_one")
    annual.to_parquet(OUTPUT / "annual_signals.parquet", index=False)
    held.to_parquet(OUTPUT / "holdings.parquet", index=False)
    industry.to_parquet(OUTPUT / "industry_returns.parquet", index=False)
    market.stock_months(monthly, lookup).to_parquet(OUTPUT / "stock_months.parquet", index=False)
    formation = monthly_signals.build(monthly, history, first, through)
    formation = formation[["permno", "formation_yyyymm", "me", "primaryexch", "industry", "nomprice", "firmage", "ltrev"]]
    formation.to_parquet(OUTPUT / "monthly_formation.parquet", index=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    run(parser.parse_args().root)


if __name__ == "__main__":
    main()
