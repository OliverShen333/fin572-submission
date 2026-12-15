"""Factor panels, agreement with the archive and pool definitions."""
import argparse
import re
import tomli
from pathlib import Path

import pandas as pd

from fmbuffer.buffer.common import setup

LEGS = {"std": "factorret", "in": "factorret_in"}
# Sample periods of the agreement statistics; the original sample ends in month 202112.
PERIODS = {"full": (196307, 202112), "pre2005": (196307, 200412), "post2005": (200501, 202112), "2015_2021": (201501, 202112)}
POOLS = ("pool43", "pool40", "pool37_neutral", "pool37_prior")


def read_do_file(path):
    text = Path(path).read_text(errors="replace")
    flips = re.search(r"foreach var in (.*?) \{\n\s*qui replace factorret = -factorret", text).group(1).split()
    order = re.search(r"foreach var in (size booktomarket.*?) \{", text).group(1).split()
    if len(order) != 43:
        raise ValueError("Expected 43 factors in the construction loop")
    return set(flips), order


def read_archive(path, order, first, last):
    columns = ["yyyymm", "factorname", "factorret", "factorret_in"]
    chunks = []
    for chunk in pd.read_stata(path, columns=columns, iterator=True, chunksize=100000, convert_categoricals=False):
        chunks.append(chunk.loc[chunk.yyyymm.between(first, last) & chunk.factorname.isin(order)])
    return pd.concat(chunks, ignore_index=True).rename(columns={"factorname": "factor"})


def agreement(rebuilt, archive, order, thresholds):
    """Correlation and mean gap between each rebuilt series and the archive series in the raw sign convention."""
    rows = []
    for factor in order:
        row = {"factor": factor}
        mine = rebuilt.loc[rebuilt.factor.eq(factor)].set_index("yyyymm")
        theirs = archive.loc[archive.factor.eq(factor)].set_index("yyyymm")
        for prefix, leg in LEGS.items():
            pair = pd.concat([mine[leg].rename("rebuilt"), theirs[leg].rename("archive")], axis=1, join="inner").dropna()
            for name, (low, high) in PERIODS.items():
                part = pair.loc[low:high]
                row[f"{prefix}_corr_{name}"] = part.rebuilt.corr(part.archive)
            row[f"{prefix}_gap_bps"] = (pair.rebuilt - pair.archive).mean()*1e4
            row[f"{prefix}_months"] = len(pair)
            row[f"{prefix}_pass"] = bool(row[f"{prefix}_corr_full"] >= thresholds["minimum_correlation"]
                                         and abs(row[f"{prefix}_gap_bps"]) <= thresholds["maximum_abs_gap_bps"])
        rows.append(row)
    return pd.DataFrame(rows)


def pool_table(table, excluded):
    pools = pd.DataFrame({"factor": table.factor, "pool43": True, "pool40": table.std_pass.to_numpy(),
                          "pool37_neutral": table.in_pass.to_numpy(), "pool37_prior": ~table.factor.isin(excluded).to_numpy()})
    return pools


def signed_panel(series, order, pools, flips, first, last):
    """Signed monthly panel on the complete factor-month grid."""
    months = pd.period_range(pd.Period(year=first//100, month=first % 100, freq="M"), pd.Period(year=last//100, month=last % 100, freq="M"))
    grid = pd.MultiIndex.from_product([months.year*100 + months.month, order], names=["yyyymm", "factor"])
    panel = series.set_index(["yyyymm", "factor"]).reindex(grid).reset_index()
    for leg in LEGS.values():
        panel.loc[panel.factor.isin(flips), leg] *= -1
    panel = panel.rename(columns={"factorret": "standard_return", "factorret_in": "industry_neutral_return"})
    return panel.merge(pools, on="factor", how="left", validate="many_to_one")


def split(panel, months):
    training = panel.loc[panel.yyyymm.le(months["training_end"])]
    validation = panel.loc[panel.yyyymm.between(months["validation_start"], months["validation_end"])]
    return training, validation


def run_training_validation(root):
    config = setup(root)
    months = config["months"]
    with (Path(root) / "config/pools.toml").open("rb") as stream:
        pools_config = tomli.load(stream)
    flips, order = read_do_file("raw/public/momentum_commands.do")
    rebuilt = pd.read_parquet("work/factor_portfolios.parquet")
    archive = read_archive("raw/public/archive_factors.dta", order, months["sample_start"], months["validation_end"])
    last = months["validation_end"]
    table = agreement(rebuilt.loc[rebuilt.yyyymm.le(last)], archive, sorted(order), pools_config["agreement"])
    pools = pool_table(table, pools_config["pool37_prior"]["excluded"])
    table.to_csv("results/factor_agreement.csv", index=False)
    pools.to_csv("results/pool_definitions.csv", index=False)
    for source, series in (("rebuilt", rebuilt), ("archive", archive)):
        panel = signed_panel(series.loc[series.yyyymm.le(last)], sorted(order), pools, flips, months["sample_start"], last)
        for name, part in zip(("training", "validation"), split(panel, months)):
            part.to_csv(f"work/{source}_{name}_panel.csv.gz", index=False)


def run_evaluation(root):
    from .mg20 import industry_returns, momentum
    config = setup(root)
    months = config["months"]
    flips, order = read_do_file("raw/public/momentum_commands.do")
    pools = pd.read_csv("results/pool_definitions.csv")
    rebuilt = pd.read_parquet("work/factor_portfolios.parquet")
    panel = signed_panel(rebuilt, sorted(order), pools, flips, months["sample_start"], months["evaluation_end"])
    panel.to_csv("work/rebuilt_evaluation_panel.csv.gz", index=False)
    industries = industry_returns(root, months["sample_start"], months["evaluation_end"])
    industries.to_csv("work/industry_returns.csv.gz", index=False)
    momentum(industries).to_csv("work/mg20_momentum.csv.gz", index=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("stage", choices=("training_validation", "evaluation"))
    args = parser.parse_args()
    {"training_validation": run_training_validation, "evaluation": run_evaluation}[args.stage](args.root)


if __name__ == "__main__":
    main()
