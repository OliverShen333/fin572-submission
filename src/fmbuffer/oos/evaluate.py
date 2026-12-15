"""Evaluate trained width and descriptive width curves on evaluation months."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from fmbuffer.buffer.common import block_indices, intervals, month, month_keys, paths, setup, sharpe, wide, window
from fmbuffer.runner.receipts import digest
from .settings_guard import read_panel

OUTPUT = Path("results/oos")


def analyze(portfolios, widths, cost, scenario, months, indices):
    rows, levels, monthly = [], [], []
    holdings = {}
    for width in widths:
        frame = window(portfolios[width][0], months["evaluation_start"], months["evaluation_end"]).copy()
        frame["net_return"] = frame.gross_return - cost/1e4*frame.one_way_turnover
        holdings[width] = frame
        monthly.append(frame.assign(yyyymm=month_keys(frame.index), width=width, scenario=scenario, cost_bps=cost))
        levels.append(dict(scenario=scenario, width=width, cost_bps=cost, months=len(frame),
                           gross_bps=1e4*frame.gross_return.mean(), net_bps=1e4*frame.net_return.mean(),
                           turnover=frame.one_way_turnover.mean(), gross_sharpe=sharpe(frame.gross_return),
                           net_sharpe=sharpe(frame.net_return)))
    baseline = holdings[0]
    for width in widths:
        frame = holdings[width]
        metrics = {
            "gross_bps": 1e4*(frame.gross_return - baseline.gross_return),
            "net_bps": 1e4*(frame.net_return - baseline.net_return),
            "cost_saved_bps": cost*(baseline.one_way_turnover - frame.one_way_turnover),
            "turnover_change_bps": 1e4*(frame.one_way_turnover - baseline.one_way_turnover),
        }
        for label, values in metrics.items():
            rows.append(dict(scenario=scenario, width=width, cost_bps=cost, metric=label, months=len(frame),
                             **intervals(values, indices)))
    return rows, levels, monthly


def verify_validation(portfolios, history, widths, scenario):
    reference = history.loc[history.scenario.eq(scenario)]
    if reference.empty:
        raise ValueError(f"Validation paths missing for {scenario}")
    for width in widths:
        frame = reference.loc[reference.width.eq(width)].set_index("yyyymm")
        data = portfolios[width][0].copy()
        data.index = month_keys(data.index)
        for field in ("gross_return", "one_way_turnover"):
            np.testing.assert_allclose(data.loc[frame.index, field], frame[field], rtol=1e-9, atol=1e-9)


def run(root, mode, draws):
    settings = setup(root)
    months, config = settings["months"], settings["estimation"]
    selection = json.loads(Path("results/buffer/selected_width.json").read_text())
    chosen = selection["rebuilt_pool43"]
    if selection["settings_sha256"] != digest(root / "config/analysis_settings.toml") or chosen["training_end"] != months["training_end"]:
        raise ValueError("results/buffer/selected_width.json was written with other settings or another training end than config/analysis_settings.toml. Run the training task again")
    selected = chosen["maximum_mean"]
    if selected not in config["widths"]:
        raise ValueError("Selected width is outside the width grid")
    panel = read_panel(Path("work/rebuilt_evaluation_panel.csv.gz"), months["sample_start"], months["evaluation_end"])
    months_index = pd.period_range(month(months["evaluation_start"]), month(months["evaluation_end"]), freq="M")
    indices = block_indices(len(months_index), draws or config["bootstrap_draws"], config["block_length"], config["seed"])
    if mode == "descriptive_grid":
        scenarios = [(pool, pool, config["widths"], cost) for pool in ("pool43", "pool40", "pool37_neutral")
                     for cost in config["costs"]]
    else:
        candidate_widths = sorted({0, selected})
        scenarios = [
            ("primary", "pool43", candidate_widths, 10),
            ("descriptive_widths", "pool43", [0, 5, 13], 10),
            ("descriptive_pool", "pool40", candidate_widths, 10),
            ("descriptive_lower_cost", "pool43", candidate_widths, 5),
            ("descriptive_higher_cost", "pool43", candidate_widths, 30),
            ("descriptive_daily_signals", "pool43", candidate_widths, 10),
        ]
    history = pd.read_csv("results/buffer/validation_monthly.csv")
    rows, levels, monthly, years = [], [], [], []
    for scenario, pool, widths, cost in scenarios:
        raw = wide(panel, pool)
        if scenario == "descriptive_daily_signals":
            raw = raw.drop(columns=["marketbeta", "idiosyncraticvol"], errors="ignore")
        portfolios = paths(raw, widths)
        if scenario != "descriptive_daily_signals":
            verify_validation(portfolios, history, widths, f"rebuilt_{pool}")
        statistics, series_levels, series = analyze(portfolios, widths, cost, scenario, months, indices)
        rows.extend(statistics)
        levels.extend(series_levels)
        monthly.extend(series)
        if scenario == "primary":
            baseline, buffered = series[0], series[-1]
            for year in np.unique(months_index.year):
                mask = buffered.index.year == year
                years.append(dict(year=year, months=mask.sum(), width=selected,
                                  net_difference_bps=1e4*(buffered.net_return-baseline.net_return).loc[mask].mean(),
                                  gross_difference_bps=1e4*(buffered.gross_return-baseline.gross_return).loc[mask].mean(),
                                  saved_bps=cost*(baseline.one_way_turnover-buffered.one_way_turnover).loc[mask].mean()))
    statistics = pd.DataFrame(rows)
    statistics.to_csv(OUTPUT / f"{mode}_statistics.csv", index=False)
    pd.DataFrame(levels).to_csv(OUTPUT / f"{mode}_levels.csv", index=False)
    if mode == "evaluation":
        pd.concat(monthly, ignore_index=True).to_csv(OUTPUT / "evaluation_monthly.csv", index=False)
        pd.DataFrame(years).to_csv(OUTPUT / "evaluation_by_year.csv", index=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("mode", choices=("evaluation", "descriptive_grid"))
    parser.add_argument("--draws", type=int)
    args = parser.parse_args()
    run(args.root, args.mode, args.draws)


if __name__ == "__main__":
    main()
