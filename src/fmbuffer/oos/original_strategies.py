"""Estimate factor and industry momentum and reciprocal spanning models."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from fmbuffer.buffer.common import NORMAL_95, POWER_80, block_indices, hac, setup, sharpe
from fmbuffer.momentum.strategies import cross_sectional_momentum, scale_and_signal, simulate, time_series_momentum
from .evaluate import OUTPUT
from .settings_guard import read_panel

BENCHMARKS = ["mktrf", "smb", "hml", "rmw", "cma", "umd"]
STRATEGIES = ("standard", "neutral", "industry")


def returns(factors, industries):
    strategies = {}
    for label, field in (("standard", "standard_return"), ("neutral", "industry_neutral_return")):
        wide = factors.pivot(index="yyyymm", columns="factor", values=field).sort_index()
        scale, scaled = scale_and_signal(wide)
        if label == "standard":
            # The standard strategy is the gross return of the unbuffered baseline: a held factor without a payoff earns zero.
            strategies[label] = simulate(wide, scale, scaled, 0)[0].gross_return
            strategies["time_series"] = time_series_momentum(scaled)
        else:
            strategies[label] = cross_sectional_momentum(scaled)
    wide = industries.pivot(index="yyyymm", columns="industry", values="return").sort_index()
    strategies["industry"] = cross_sectional_momentum(wide)
    return pd.DataFrame(strategies).sort_index()


def inference(values, predictors, indices):
    mean, se, t_stat = hac(values, predictors)
    if predictors is None:
        draws = values[indices].mean(axis=1)
    else:
        design = np.column_stack([np.ones(len(values)), predictors])
        draws = np.array([np.linalg.lstsq(design[sample], values[sample], rcond=None)[0][0] for sample in indices])
    low, high = np.quantile(draws, [.025, .975])
    return dict(estimate=mean, hac_se=se, hac_t=t_stat, hac_low=mean-NORMAL_95*se,
                hac_high=mean+NORMAL_95*se, bootstrap_low=low, bootstrap_high=high, mde_80=POWER_80*se)


def evaluate(frame, config, draws):
    indices = block_indices(len(frame), draws, config["block_length"], config["seed"])
    ff5 = frame[BENCHMARKS[:-1]].to_numpy()
    ff6 = frame[BENCHMARKS].to_numpy()
    result = []
    for label in (*STRATEGIES, "time_series"):
        available = frame[label].notna().to_numpy()
        values = frame.loc[available, label].to_numpy()
        count = len(values)
        draws_for_strategy = block_indices(count, draws, config["block_length"], config["seed"])
        for model, predictors in (("mean", None), ("ff5", ff5[available]), ("ff6", ff6[available])):
            result.append(dict(strategy=label, model=model, months=count,
                               **inference(values*1e4, predictors, draws_for_strategy)))
        deviation = values.std(ddof=1)
        influence = np.sqrt(12)*((values-values.mean())/deviation
                                - values.mean()*((values-values.mean())**2-deviation**2)/(2*deviation**3))
        se = hac(influence)[1]
        estimate = sharpe(values)
        samples = values[draws_for_strategy]
        boot = np.sqrt(12)*samples.mean(axis=1)/samples.std(axis=1, ddof=1)
        low, high = np.quantile(boot, [.025, .975])
        result.append(dict(strategy=label, model="sharpe", months=count, estimate=estimate, hac_se=se,
                           hac_t=estimate/se, hac_low=estimate-NORMAL_95*se, hac_high=estimate+NORMAL_95*se,
                           bootstrap_low=low, bootstrap_high=high))
    for left, right in (("industry", "standard"), ("industry", "neutral"), ("standard", "industry"), ("neutral", "industry")):
        result.append(dict(strategy=left, model=f"ff5_with_{right}", months=len(frame), **inference(
            frame[left].to_numpy()*1e4, np.column_stack([ff5, frame[right]]), indices)))
    result.append(dict(strategy="standard_minus_neutral", model="mean", months=len(frame), **inference(
        (frame.standard-frame.neutral).to_numpy()*1e4, None, indices)))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--draws", type=int)
    args = parser.parse_args()
    settings = setup(args.root)
    months, config = settings["months"], settings["estimation"]
    factor_panel = read_panel(Path("work/rebuilt_evaluation_panel.csv.gz"), months["sample_start"], months["evaluation_end"])
    industry_panel = pd.read_csv("work/industry_returns.csv.gz")
    benchmarks = pd.read_csv("work/benchmark_returns.csv.gz").set_index("yyyymm")
    joined = returns(factor_panel, industry_panel).join(benchmarks, validate="one_to_one")
    rows, yearly = [], []
    for sample, start, end in (("analysis", months["training_start"], months["validation_end"]),
                               ("evaluation", months["evaluation_start"], months["evaluation_end"])):
        frame = joined.loc[start:end]
        expected = pd.period_range(str(start), str(end), freq="M")
        if not np.array_equal(frame.index, expected.year*100+expected.month) or frame.drop(columns="time_series").isna().any().any():
            raise ValueError(f"Incomplete strategy or benchmark returns for {sample}")
        rows.extend(dict(sample=sample, **row) for row in evaluate(frame, config, args.draws or config["bootstrap_draws"]))
        if sample == "evaluation":
            for year, subset in frame.groupby(frame.index // 100):
                for strategy in STRATEGIES:
                    mean, se, t_stat = hac(subset[strategy].to_numpy()*1e4)
                    yearly.append(dict(year=year, strategy=strategy, months=len(subset), mean_bps=mean,
                                       hac_se=se, hac_t=t_stat))
    joined.reset_index().to_csv(OUTPUT / "original_monthly.csv", index=False)
    pd.DataFrame(rows).to_csv(OUTPUT / "original_estimates.csv", index=False)
    pd.DataFrame(yearly).to_csv(OUTPUT / "original_by_year.csv", index=False)


if __name__ == "__main__":
    main()
