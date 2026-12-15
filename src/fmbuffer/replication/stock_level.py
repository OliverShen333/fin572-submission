"""Stock-level results of the original paper: betas, Table 11 for stocks, Table 12 and IA Table A2.

The authors did not publish their stock panel or the code behind these cells, so
the inputs are built from the CRSP exports: ordinary common
stocks by their monthly flags, their daily returns in excess of the risk-free
rate, and the authors' own nine daily and monthly factors. Betas come from
backward three-month daily regressions in Stata. The tasks are optional because
the daily stock files are large.
"""
import argparse
import csv
import contextlib
import gzip
from pathlib import Path
import shutil
import tempfile

import numpy as np
import pandas as pd

from fmbuffer.buffer.common import random_seed
from . import stata

FACTORS = ["mktrf", "smb", "hml", "rmw", "cma", "ltrev", "rvar", "qmj", "bab"]
FIRST_YEAR = 1963
LAST_YEAR = 2021  # the original paper's sample ends in 2021
ORIGINAL_SAMPLE_END = LAST_YEAR * 100 + 12
SHARDS = 8
GROUPS = 10
STATA_FILES = Path(__file__).with_name("stata")
WORK = Path("work/stock_level")
RESULTS = Path("results/replication/stock_level")
EXCHANGE = {"N": 1, "A": 2, "Q": 3}
MONTHLY_COLUMNS = ["permno", "mthcaldt", "mthret", "mthcap", "primaryexch", "securitytype", "securitysubtype", "sharetype",
                   "usincflg", "issuertype", "conditionaltype", "tradingstatusflg"]
SHARD_NAMES = "abcdefgh"
GROUP_NAMES = "abcdefghij"
REGISTER = "reference/replication_registers/stock_level_cells.csv"


def years(shard):
    return [year for year in range(FIRST_YEAR, LAST_YEAR + 1) if (year - FIRST_YEAR) % SHARDS == shard]


def daily_file(year):
    """The yearly export that holds the daily returns of a calendar year."""
    return f"raw/wrds/{'base' if year < 2005 else 'extension'}/crsp_daily_part_{year - 1960:02d}.csv.gz"


def day_key(year, month, day):
    return year * 10000 + month * 100 + day


def read_gated(path, columns, first, last, date_column):
    """Read rows whose date is inside the sample; numbers are parsed only after the date check."""
    rows = []
    with gzip.open(path, "rt", newline="") as stream:
        reader = csv.reader(stream)
        header = next(reader)
        index = {name: header.index(name) for name in columns}
        position = index[date_column]
        for row in reader:
            text = row[position]
            if first <= int(text[:4] + text[5:7] + text[8:10]) <= last:
                rows.append([row[index[name]] for name in columns])
    return pd.DataFrame(rows, columns=columns)


def ordinary_stocks(frame):
    keep = ((frame.securitytype == "EQTY") & (frame.securitysubtype == "COM") & (frame.sharetype == "NS")
            & frame.primaryexch.isin(list(EXCHANGE)) & (frame.usincflg == "Y") & frame.issuertype.isin(["ACOR", "CORP"])
            & (frame.conditionaltype == "RW") & (frame.tradingstatusflg == "A"))
    return frame.loc[keep]


def monthly_panel(frames):
    """Monthly returns, lagged returns and market caps of ordinary stocks, with calendar keys."""
    data = ordinary_stocks(pd.concat(frames, ignore_index=True))
    data = data[["permno", "mthcaldt", "mthret", "mthcap", "primaryexch"]].copy()
    data["permno"] = data.permno.astype("int32")
    data["ret"] = pd.to_numeric(data.pop("mthret"), errors="coerce")
    data["me"] = pd.to_numeric(data.pop("mthcap"), errors="coerce")
    date = pd.to_datetime(data.pop("mthcaldt"))
    data["monthindex"] = ((date.dt.year - 1900) * 12 + date.dt.month).astype("int32")
    data["yyyymm"] = (date.dt.year * 100 + date.dt.month).astype("int32")
    data["exchcd"] = data.pop("primaryexch").map(EXCHANGE).astype("int8")
    data = data.sort_values(["permno", "monthindex"]).reset_index(drop=True)
    if data.duplicated(["permno", "monthindex"]).any():
        raise ValueError("Duplicate stock months")
    group = data.groupby("permno")
    consecutive = group.monthindex.shift() == data.monthindex - 1
    data["Lret"] = group.ret.shift().where(consecutive)
    data["Lme"] = group.me.shift().where(consecutive)
    return data


def factor_files(public):
    """The authors' factors with the risk-free rate, monthly and daily."""
    monthly = pd.read_stata(public / "archive_three_factors_monthly.dta", columns=["yyyymm", "rf", *FACTORS]).dropna(subset=["yyyymm"])
    daily = pd.read_stata(public / "archive_three_factors_daily.dta", columns=["yyyymmdd", "rf", *FACTORS]).dropna(subset=["yyyymmdd"])
    if monthly.yyyymm.max() > ORIGINAL_SAMPLE_END or daily.yyyymmdd.max() > ORIGINAL_SAMPLE_END * 100 + 31:
        raise ValueError("The factor files extend beyond the original sample")
    monthly["yyyymm"] = monthly.yyyymm.astype("int32")
    daily["yyyymmdd"] = daily.yyyymmdd.astype("int32")
    daily["yyyymm"] = (daily.yyyymmdd // 100).astype("int32")
    return monthly, daily


def run_monthly():
    frames = [read_gated(Path(f"raw/wrds/{part}/crsp_monthly.csv.gz"), MONTHLY_COLUMNS, day_key(1960, 1, 1), ORIGINAL_SAMPLE_END * 100 + 31, "mthcaldt")
              for part in ("base", "extension")]
    data = monthly_panel(frames)
    WORK.mkdir(parents=True, exist_ok=True)
    data.to_stata(WORK / "monthly.dta", write_index=False, version=118)
    data[["permno", "yyyymm"]].to_parquet(WORK / "membership.parquet", index=False)
    monthly, daily = factor_files(Path("raw/public"))
    monthly.to_stata(WORK / "factors_monthly.dta", write_index=False, version=118)
    daily.to_parquet(WORK / "factors_daily.parquet", index=False)


def daily_returns(frame, membership, factors):
    """Daily returns in excess of the risk-free rate for stocks that are in the monthly panel."""
    date = pd.to_datetime(frame.pop("dlycaldt"))
    if date.max() > pd.Timestamp(LAST_YEAR, 12, 31):
        raise ValueError("Daily returns extend beyond the original sample")
    frame["yyyymmdd"] = (date.dt.year * 10000 + date.dt.month * 100 + date.dt.day).astype("int32")
    frame["yyyymm"] = (date.dt.year * 100 + date.dt.month).astype("int32")
    frame["ret"] = pd.to_numeric(frame.pop("dlyret"), errors="coerce")
    frame = frame.merge(membership, on=["permno", "yyyymm"], validate="many_to_one")
    frame = frame.merge(factors, on=["yyyymm", "yyyymmdd"], validate="many_to_one")
    frame["retrf"] = frame.ret - frame.rf
    frame = frame.drop(columns=["ret", "rf"]).sort_values(["permno", "yyyymmdd"])
    frame["permno"] = frame.permno.astype("int32")
    return frame


def run_daily(shard):
    membership = pd.read_parquet(WORK / "membership.parquet")
    factors = pd.read_parquet(WORK / "factors_daily.parquet")
    for year in years(shard):
        frame = read_gated(Path(daily_file(year)), ["permno", "dlycaldt", "dlyret"], day_key(year, 1, 1), day_key(year, 12, 31), "dlycaldt")
        frame["permno"] = pd.to_numeric(frame.permno)
        member = membership[membership.yyyymm.between(year * 100 + 1, year * 100 + 12)]
        daily_returns(frame, member, factors).to_stata(WORK / f"daily_{year}.dta", write_index=False, version=118)


@contextlib.contextmanager
def scratch_folder():
    folder = Path(tempfile.mkdtemp(prefix="stock."))
    try:
        yield folder
    finally:
        if Path.cwd() != Path("/job"):  # inside the sandbox the scratch folder is memory that disappears with the task
            shutil.rmtree(folder, ignore_errors=True)


def run_betas(shard):
    for year in years(shard):
        with scratch_folder() as scratch:
            for name in ("stock_beta.do", "stock_beta.mata"):
                shutil.copy(STATA_FILES / name, scratch / name)
            for needed in ([year, year - 1] if year > FIRST_YEAR else [year]):
                (scratch / f"daily_{needed}.dta").symlink_to((WORK / f"daily_{needed}.dta").resolve())
            stata.run(scratch / "stock_beta.do", "STOCK_BETA_COMPLETE", [str(year)], defined={"folder": scratch})
            parts = [pd.read_stata(path) for path in sorted(scratch.glob("beta_*.dta"))]
            pd.concat(parts, ignore_index=True).to_parquet(WORK / f"betas_{year}.parquet", index=False)


def run_bootstrap(group, seed):
    with scratch_folder() as scratch:
        for name in ("stock_bootstrap.do", "stock_decompose.mata"):
            shutil.copy(STATA_FILES / name, scratch / name)
        (scratch / "monthly.dta").symlink_to((WORK / "monthly.dta").resolve())
        stata.run(scratch / "stock_bootstrap.do", "STOCK_BOOTSTRAP_COMPLETE", [str(group)], defined={"folder": scratch, "seed": seed})
        RESULTS.mkdir(parents=True, exist_ok=True)
        pd.read_stata(scratch / f"group_{group}.dta").to_csv(RESULTS / f"bootstrap_{group}.csv", index=False)


def run_tables():
    with scratch_folder() as scratch:
        for name in ("stock_tables.do",):
            shutil.copy(STATA_FILES / name, scratch / name)
        for name in ("monthly.dta", "factors_monthly.dta"):
            (scratch / name).symlink_to((WORK / name).resolve())
        (scratch / "industryreturns.dta").symlink_to(Path("raw/public/archive_industries.dta").resolve())
        pd.read_csv("work/replication/external_factors.csv").to_stata(scratch / "fffactors_2021dec.dta", write_index=False, version=118)
        betas = pd.concat([pd.read_parquet(WORK / f"betas_{year}.parquet") for year in range(FIRST_YEAR, LAST_YEAR + 1)], ignore_index=True)
        betas.to_stata(scratch / "betas.dta", write_index=False, version=118)
        stata.run(scratch / "stock_tables.do", "STOCK_TABLES_COMPLETE", defined={"folder": scratch})
        RESULTS.mkdir(parents=True, exist_ok=True)
        for name in ("panelA", "panelB", "regressions"):
            shutil.copyfile(scratch / f"{name}.csv", RESULTS / f"{name}.csv")


def estimate_values(draws, panel_a, panel_b, regressions):
    """The value of each printed cell of Table 11 for stocks, Table 12 and IA Table A2."""
    draws = draws.sort_values("bs")
    if draws.bs.nunique() != 100:
        raise ValueError("Table 11 needs 100 bootstrap samples")
    for column in ("mom", "autocov_ret", "crosscov_ret"):
        draws[column] = draws[column] * (10 / np.sqrt(12)) / draws.sd_mom
    draws["meaneff"] = draws.mom - draws.autocov_ret - draws.crosscov_ret
    values = {}
    for column in ("autocov", "crosscov", "autocov_ret", "crosscov_ret", "meaneff", "mom"):
        values[("11", column + "_mean")] = draws[column].mean()
        values[("11", column + "_SE")] = draws[column].std()
    for k in range(1, 6):
        for method in ("FMB", "Pooled"):
            values[("12", f"A_model{k}_{method}_adjR2_pct")] = float(panel_a[(panel_a.model == k) & (panel_a.method == method)].value.iloc[0]) * 100
    for j in range(1, 7):
        rows = panel_b[panel_b.model == j]
        for term in (["Lret"] if j % 2 else ["Lsret", "Lret_e"]):
            row = rows[rows.term == term].iloc[0]
            values[("12", f"B_col{j}_{term}_b")] = row.b
            values[("12", f"B_col{j}_{term}_t")] = row.t
        values[("12", f"B_col{j}_avgN")] = rows.N.iloc[0]
        values[("12", f"B_col{j}_adjR2_pct")] = rows.r2.iloc[0] * 100
    for row in regressions.itertuples():
        stem = f"{row.model}_{row.regression}"
        values[("A2", f"{stem}_alpha_pct")] = row.alpha
        values[("A2", f"{stem}_t")] = row.t
        values[("A2", f"{stem}_adjR2_pct")] = row.r2 * 100
    return values


def compare_cells(register, values):
    register = register.copy()
    register["computed_value"] = [values[(item, cell)] for item, cell in zip(register["item"], register.cell)]
    register["difference"] = register.computed_value - register.published_value
    register["within_precision"] = register.difference.abs() < 0.5 * 10.0 ** (-register.decimals) + 1e-10
    return register


def run_cells():
    register = pd.read_csv(REGISTER, dtype={"item": str})
    draws = pd.concat([pd.read_csv(RESULTS / f"bootstrap_{group}.csv") for group in range(1, GROUPS + 1)])
    values = estimate_values(draws, pd.read_csv(RESULTS / "panelA.csv"), pd.read_csv(RESULTS / "panelB.csv"),
                               pd.read_csv(RESULTS / "regressions.csv"))
    compare_cells(register, values).to_csv("results/stock_level.csv", index=False)


PARTS = {
    "monthly": lambda argument, seed: run_monthly(),
    "daily": lambda argument, seed: run_daily(argument),
    "betas": lambda argument, seed: run_betas(argument),
    "bootstrap": lambda argument, seed: run_bootstrap(argument + 1, seed),
    "tables": lambda argument, seed: run_tables(),
    "cells": lambda argument, seed: run_cells(),
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("part", choices=sorted(PARTS))
    parser.add_argument("index", nargs="?", type=int, default=0)
    args = parser.parse_args()
    PARTS[args.part](args.index, random_seed(args.root))


if __name__ == "__main__":
    main()
