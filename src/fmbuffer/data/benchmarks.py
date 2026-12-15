"""Join public monthly benchmark returns and WRDS evaluation returns."""
import argparse
import csv
import io
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd

from fmbuffer.buffer.common import month, setup

FIVE = ["mktrf", "smb", "hml", "rmw", "cma", "rf"]


def public_monthly(path, columns, cutoff):
    with ZipFile(path) as archive:
        members = [name for name in archive.namelist() if name.lower().endswith(".csv")]
        if len(members) != 1:
            raise ValueError(f"Expected one benchmark CSV in {path}")
        with archive.open(members[0]) as stream:
            records = []
            for row in csv.reader(io.TextIOWrapper(stream, encoding="utf-8-sig")):
                key = row[0].strip() if row else ""
                if key.isdecimal() and len(key) == 6 and int(key) <= cutoff:
                    if len(row) != len(columns) + 1:
                        raise ValueError(f"Invalid benchmark row in {path}")
                    records.append([int(key), *[float(value)/100 for value in row[1:]]])
    return pd.DataFrame(records, columns=["yyyymm", *columns]).set_index("yyyymm").sort_index()


def wrds_monthly(path, columns):
    data = pd.read_csv(path, usecols=["date", *columns], parse_dates=["date"])
    data["yyyymm"] = data.date.dt.year*100 + data.date.dt.month
    return data.drop(columns="date").set_index("yyyymm").sort_index()


def run(root):
    months = setup(root)["months"]
    cutoff = months["validation_end"]
    public = Path("raw/public")
    wrds = Path("raw/wrds/benchmarks")
    archive = public_monthly(public / "ff_benchmark_five.zip", FIVE, cutoff).join(
        public_monthly(public / "ff_benchmark_momentum.zip", ["umd"], cutoff), validate="one_to_one"
    )
    extension = wrds_monthly(wrds / "ff5_monthly.csv.gz", FIVE).join(
        wrds_monthly(wrds / "ff3_mom_monthly.csv.gz", ["umd"]), validate="one_to_one"
    )
    overlap = archive.join(extension, how="inner", lsuffix="_public", rsuffix="_wrds")
    rows = []
    for column in archive:
        difference = 1e4*(overlap[f"{column}_wrds"]-overlap[f"{column}_public"])
        rows.append(dict(series=column, months=difference.count(), mean_absolute_difference_bps=difference.abs().mean(),
                         max_absolute_difference_bps=difference.abs().max()))
    start, end = months["evaluation_start"], months["evaluation_end"]
    target = extension.loc[start:end]
    keys = pd.period_range(month(start), month(end), freq="M")
    if not np.array_equal(target.index, keys.year*100+keys.month) or target.isna().any().any():
        raise ValueError("Incomplete evaluation benchmarks")
    pd.concat([archive, target]).to_csv("work/benchmark_returns.csv.gz")
    pd.DataFrame(rows).to_csv("results/benchmark_overlap.csv", index=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    args = parser.parse_args()
    run(args.root)


if __name__ == "__main__":
    main()
