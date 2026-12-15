"""Comparison of the rebuilt factor statistics with the reference statistics in reference/factors. No other task reads its output."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import tomli

from fmbuffer.buffer.common import setup

LEGS = ("standard_return", "industry_neutral_return")
AGREEMENT_COLUMNS = [
    "std_corr_full", "std_corr_pre2005", "std_corr_post2005", "std_corr_2015_2021", "std_gap_bps",
    "in_corr_full", "in_corr_pre2005", "in_corr_post2005", "in_corr_2015_2021", "in_gap_bps",
]


def panel_statistics(panel, period, low, high):
    rows = []
    window = panel.loc[panel.yyyymm.between(low, high)]
    for leg in LEGS:
        for factor, group in window.groupby("factor"):
            values = group[leg].dropna()
            rows.append({"period": period, "factor": factor, "leg": leg, "months": len(values),
                         "mean": values.mean() if len(values) else np.nan,
                         "std": values.std(ddof=1) if len(values) > 1 else np.nan,
                         "minimum": values.min() if len(values) else np.nan,
                         "maximum": values.max() if len(values) else np.nan})
    return pd.DataFrame(rows)


def difference_table(reference, rebuilt, keys, quantities, tolerance):
    merged = reference.merge(rebuilt, on=keys, how="left", suffixes=("_reference", "_rebuilt"))
    rows = []
    for _, row in merged.iterrows():
        for quantity in quantities:
            a, b = row[f"{quantity}_reference"], row[f"{quantity}_rebuilt"]
            both = pd.notna(a) and pd.notna(b)
            difference = abs(a - b) if both else np.nan
            rows.append({**{key: row[key] for key in keys}, "quantity": quantity, "reference": a, "rebuilt": b,
                         "absolute_difference": difference,
                         "relative_difference": difference/abs(a) if both and a != 0 else np.nan,
                         "missing_pattern_equal": bool(pd.isna(a) == pd.isna(b)),
                         "within_tolerance": bool(both and difference <= tolerance["atol"] + tolerance["rtol"]*abs(a))})
    return pd.DataFrame(rows)


def run(root):
    root = Path(root)
    with (root / "config/comparison_tolerances.toml").open("rb") as stream:
        tolerance = tomli.load(stream)["A"]
    months = setup(root)["months"]
    reference_statistics = pd.read_csv("reference/factors/panel_statistics.csv")
    training = pd.read_csv("work/rebuilt_training_panel.csv.gz")
    validation = pd.read_csv("work/rebuilt_validation_panel.csv.gz")
    evaluation = pd.read_csv("work/rebuilt_evaluation_panel.csv.gz")
    history = pd.concat([training, validation], ignore_index=True)
    rebuilt = pd.concat([panel_statistics(history, "history", 0, months["validation_end"]),
                         panel_statistics(evaluation, "evaluation", months["evaluation_start"], months["evaluation_end"])])
    statistics = difference_table(reference_statistics, rebuilt, ["period", "factor", "leg"], ["months", "mean", "std", "minimum", "maximum"], tolerance)
    statistics.insert(0, "table", "panel_statistics")
    reference_agreement = pd.read_csv("reference/factors/agreement.csv")
    rebuilt_agreement = pd.read_csv("results/factor_agreement.csv")
    agreement = difference_table(reference_agreement[["factor", *AGREEMENT_COLUMNS]], rebuilt_agreement[["factor", *AGREEMENT_COLUMNS]],
                                 ["factor"], AGREEMENT_COLUMNS, tolerance)
    agreement.insert(0, "table", "agreement")
    flags = reference_agreement.set_index("factor")[["std_pass", "in_pass"]].join(
        rebuilt_agreement.set_index("factor")[["std_pass", "in_pass"]], lsuffix="_reference", rsuffix="_rebuilt")
    pools = pd.DataFrame({"table": "pool_membership", "factor": flags.index, "quantity": "std_pass_and_in_pass",
                          "missing_pattern_equal": True,
                          "within_tolerance": ((flags.std_pass_reference == flags.std_pass_rebuilt)
                                               & (flags.in_pass_reference == flags.in_pass_rebuilt)).to_numpy()})
    result = pd.concat([statistics, agreement, pools], ignore_index=True)
    result.to_csv("results/factor_comparison.csv", index=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    run(parser.parse_args().root)


if __name__ == "__main__":
    main()
