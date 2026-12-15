"""Circular block intervals and training selection optimism."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from .common import block_indices, setup
from .grid import OUTPUT
from .selection import choose
from fmbuffer.oos.settings_guard import selection_months


def matrix(frame, column, widths):
    return frame.pivot(index="yyyymm", columns="width", values=column).reindex(columns=widths).to_numpy()


def run(root, count=None):
    settings = setup(root)
    months, config = settings["months"], settings["estimation"]
    widths = config["widths"]
    draw_count = count or config["bootstrap_draws"]
    selections = json.loads((OUTPUT / "selected_width.json").read_text())
    training = pd.read_csv(OUTPUT / "training_monthly.csv")
    selection_months(training, months["training_end"])
    validation = pd.read_csv(OUTPUT / "validation_monthly.csv")
    if validation.yyyymm.max() > months["validation_end"]:
        raise ValueError("Validation monthly paths contain evaluation months")
    optimism, intervals = [], []
    for scenario, train in training.groupby("scenario"):
        cost = train.cost_bps.iloc[0]
        net = matrix(train, "net_return", widths) * 10000
        deltas = net - net[:, [0]]
        means = deltas.mean(axis=0)
        samples = block_indices(len(net), draw_count, config["block_length"], config["seed"])
        for draw, sample in enumerate(samples):
            data = deltas[sample]
            choice = choose(data, widths)
            for rule in ("one_se", "maximum_mean"):
                width = choice[rule]
                column = widths.index(width)
                value = data[:, column].mean()
                optimism.append(dict(scenario=scenario, rule=rule, draw=draw, width=width,
                                     selection_optimism_bps=value-means[column], bootstrap_mean_bps=value))
        for period, frame in (("training", train), ("validation", validation[validation.scenario.eq(scenario)])):
            gross = matrix(frame, "gross_return", widths) * 10000
            turn = matrix(frame, "one_way_turnover", widths)
            samples = block_indices(len(gross), draw_count, config["block_length"], config["seed"])
            for rule in ("one_se", "maximum_mean"):
                width = selections[scenario][rule]
                column = widths.index(width)
                saving = turn[:, 0] - turn[:, column]
                delta = gross[:, column] - gross[:, 0]
                metrics = {
                    "gross_delta_bps": delta[samples].mean(axis=1),
                    "net_delta_bps": (delta + cost * saving)[samples].mean(axis=1),
                    "turnover_reduction_pct": 100*saving[samples].mean(axis=1)/turn[:, 0][samples].mean(axis=1),
                }
                for metric, values in metrics.items():
                    low, high = np.quantile(values, [.025, .975])
                    intervals.append(dict(scenario=scenario, period=period, rule=rule, width=width, metric=metric,
                                          bootstrap_low=low, bootstrap_high=high, draws=draw_count))
    pd.DataFrame(optimism).to_csv(OUTPUT / "selection_optimism.csv", index=False)
    pd.DataFrame(intervals).to_csv(OUTPUT / "bootstrap_intervals.csv", index=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--draws", type=int)
    args = parser.parse_args()
    run(args.root, args.draws)


if __name__ == "__main__":
    main()
