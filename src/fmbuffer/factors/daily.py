"""Daily-record statistics by calendar year and the signals derived from them."""
import argparse
from pathlib import Path

import pandas as pd

from fmbuffer.buffer.common import setup

from . import daily_signals
from .market import read_monthly

OUTPUT = Path("work/factors")


def statistics(root, index, count):
    months = setup(root)["months"]
    through = months["evaluation_end"]
    factors = daily_signals.french_daily(through)
    last_year = int(str(through)[:4])
    OUTPUT.mkdir(parents=True, exist_ok=True)
    parts = []
    for year in range(daily_signals.first_year(months["sample_start"]), last_year + 1):
        if (year - daily_signals.EARLIEST_DAILY_YEAR) % count == index:
            parts.append(daily_signals.year_statistics(year, factors, through).reset_index())
    table = pd.concat(parts, ignore_index=True)
    table["month"] = table.month.astype(str)
    table.to_parquet(OUTPUT / f"daily_statistics_{index}.parquet", index=False)


def combine(root, count):
    through = setup(root)["months"]["evaluation_end"]
    parts = []
    for index in range(count):
        part = pd.read_parquet(OUTPUT / f"daily_statistics_{index}.parquet")
        part["month"] = pd.PeriodIndex(part.month, freq="M")
        parts.append(part)
    table = pd.concat(parts, ignore_index=True).set_index(["permno", "month"]).sort_index()
    monthly = read_monthly(through)
    result = daily_signals.signals(table, monthly, daily_signals.french_daily(through))
    result = result.reset_index()
    result["month"] = result.month.astype(str)
    result.to_parquet(OUTPUT / "daily_signals.parquet", index=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("command", choices=("statistics", "combine"))
    parser.add_argument("count", type=int)
    parser.add_argument("index", type=int, nargs="?")
    args = parser.parse_args()
    if args.command == "statistics":
        statistics(args.root, args.index, args.count)
    else:
        combine(args.root, args.count)


if __name__ == "__main__":
    main()
