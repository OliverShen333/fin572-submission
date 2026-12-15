"""Adaptive, neighbor-smoothed and Sharpe-based width choices."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from .common import EXTENDED_POOLS, SOURCES, block_indices, intervals, load, month, month_keys, paths, setup, sharpe, wide
from .grid import OUTPUT
from fmbuffer.oos.settings_guard import selection_months

SMOOTHING = {"plain": [1.], "smooth": [1., .5, .25], "wide": [1., .7, .4], "narrow": [1., .5]}


def smoothing(size, weights):
    matrix = np.eye(size)
    for row in range(1, size):
        for column in range(1, size):
            offset = abs(row - column)
            matrix[row, column] = weights[offset] if offset < len(weights) else 0
        matrix[row] /= matrix[row].sum()
    return matrix


def pick(scores, weights, include_baseline):
    score = smoothing(len(scores), weights) @ scores
    if not include_baseline:
        score[0] = -np.inf
    return int(np.argmax(score))


def portfolio_arrays(raw, config):
    strategy = paths(raw, config["widths"])
    gross = np.column_stack([value[0].gross_return.to_numpy() for value in strategy.values()]) * 10000
    turnover = np.column_stack([value[0].one_way_turnover.to_numpy() for value in strategy.values()])
    exposure = np.stack([value[1].to_numpy() for value in strategy.values()], axis=1)
    return gross, turnover, exposure


def annual_indices(index, train_start, validation, trailing):
    holding = np.flatnonzero(validation)
    for year in np.unique(index[holding].year):
        apply = holding[index[holding].year == year]
        history = np.flatnonzero((index >= train_start) & (index < index[apply[0]]))
        yield year, history[-trailing:] if trailing else history, apply


def walk_forward(index, gross, turn, weights, months, config, draws):
    train_start = month(months["training_start"])
    start = month(months["validation_start"])
    end = month(months["validation_end"])
    validation = (index >= start) & (index <= end)
    positions = np.flatnonzero(validation)
    widths = config["widths"]
    rows, monthly, choices = [], [], []
    for cost in config["costs"]:
        net = gross - cost*turn
        for window, trailing in (("expanding", None), ("rolling", 120)):
            selected = np.zeros(len(index), dtype=int)
            switch = np.zeros(len(index))
            direct = np.zeros(len(index))
            for year, history, apply in annual_indices(index, train_start, validation, trailing):
                delta = (net[history] - net[history, 0][:, None]).mean(axis=0)
                column = int(np.argmax(delta))
                selected[apply] = column
                direct[apply] = turn[apply, column]
                first = apply[0]
                if first > positions[0]:
                    prior = selected[first - 1]
                    switch[first] = .5*np.abs(weights[first-1, column] - weights[first-1, prior]).sum()
                    direct[first] = .5*np.abs(weights[first, column] - weights[first-1, prior]).sum()
                choices.append(dict(cost_bps=cost, window=window, year=year, width=widths[column],
                                    training_months=len(history), training_net_bps=delta[column]))
            columns = selected[positions]
            chosen_gross = gross[positions, columns]
            natural = turn[positions, columns]
            indices = block_indices(len(positions), draws, config["block_length"], config["seed"])
            for accounting, observed in (("additive", natural + switch[positions]),
                                         ("direct", direct[positions]), ("within_path", natural)):
                base_gross = gross[positions, 0]
                base_turn = turn[positions, 0]
                realized = chosen_gross - cost*observed
                difference = realized - net[positions, 0]
                record = dict(cost_bps=cost, window=window, switching=accounting)
                monthly.append(pd.DataFrame(dict(**record, yyyymm=month_keys(index[positions]),
                                                 width=np.asarray(widths)[columns], net_bps=realized,
                                                 net_difference_bps=difference, switch_turnover=switch[positions])))
                for metric, values in (("net_bps", difference), ("gross_bps", chosen_gross-base_gross),
                                       ("turnover", observed-base_turn), ("saved_bps", cost*(base_turn-observed))):
                    rows.append(dict(**record, metric=metric, **intervals(values, indices)))
    return rows, choices, monthly


def training_choices(index, gross, turn, weights, months, config, draws, method):
    training = (index >= month(months["training_start"])) & (index <= month(months["training_end"]))
    validation = (index >= month(months["validation_start"])) & (index <= month(months["validation_end"]))
    training_keys = pd.DataFrame({"yyyymm": month_keys(index[training])})
    selection_months(training_keys, months["training_end"])
    widths = config["widths"]
    rows = []
    for cost in config["costs"]:
        net = gross - cost*turn
        base = net[:, 0]
        means = (net[training] - base[training, None]).mean(axis=0)
        if method == "smoothed_choice":
            choices = [(scheme, baseline, pick(means, coefficients, baseline))
                       for scheme, coefficients in SMOOTHING.items() for baseline in (True, False)]
        else:
            scores = sharpe(net[training])
            choices = [("net_mean", True, int(np.argmax(means))), ("sharpe", True, int(np.argmax(scores)))]
        for rule, baseline, column in choices:
            for period, mask in (("training", training), ("validation", validation)):
                sample = net[mask, column]
                comparator = base[mask]
                indices = block_indices(len(sample), draws, config["block_length"], config["seed"])
                boot_sharpe = (np.sqrt(12)*sample[indices].mean(axis=1)/sample[indices].std(axis=1, ddof=1)
                               - np.sqrt(12)*comparator[indices].mean(axis=1)/comparator[indices].std(axis=1, ddof=1))
                low, high = np.nanquantile(boot_sharpe, [.025, .975])
                rows.append(dict(rule=rule, include_baseline=baseline, cost_bps=cost, width=widths[column],
                                 period=period, net_difference_bps=(sample-comparator).mean(),
                                 sharpe_difference=sharpe(sample)-sharpe(comparator),
                                 sharpe_bootstrap_low=low, sharpe_bootstrap_high=high))
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("method", choices=("walk_forward", "smoothed_choice", "sharpe_choice"))
    parser.add_argument("--draws", type=int)
    args = parser.parse_args()
    settings = setup(args.root)
    months, config = settings["months"], settings["estimation"]
    draws = args.draws or config["bootstrap_draws"]
    rows, choices, monthly = [], [], []
    for source in SOURCES:
        panel = load(source, "validation", months)
        for pool in EXTENDED_POOLS:
            raw = wide(panel, pool)
            inputs = (raw.index, *portfolio_arrays(raw, config), months, config, draws)
            if args.method == "walk_forward":
                stats, selected, series = walk_forward(*inputs)
                choices.extend(dict(source=source, pool=pool, **row) for row in selected)
                monthly.extend(frame.assign(source=source, pool=pool) for frame in series)
            else:
                stats = training_choices(*inputs, args.method)
            rows.extend(dict(source=source, pool=pool, **row) for row in stats)
    pd.DataFrame(rows).to_csv(OUTPUT / f"{args.method}.csv", index=False)
    if choices:
        pd.DataFrame(choices).to_csv(OUTPUT / "walk_forward_choices.csv", index=False)
        pd.concat(monthly, ignore_index=True).to_csv(OUTPUT / "walk_forward_monthly.csv", index=False)


if __name__ == "__main__":
    main()
