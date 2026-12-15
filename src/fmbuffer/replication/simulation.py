"""Simulate factor-to-industry transmission under the appendix specification."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.linalg import eigh
from scipy.signal import lfilter

from fmbuffer.buffer.common import random_seed


WORK = Path("work/replication/simulation")
REGISTER = "reference/replication_registers/simulation_cells.csv"
RESULT = "results/replication_simulation.csv"
VARIANCE_RESULT = "results/replication_simulation_variance.csv"
VARIANCES = (0.05, 0.07, 0.08, 0.09, 0.10, 0.12, 0.30)
VARIANCE_DRAWS = 500
SHARDS = 8
PARTS_PER_THETA = 4
THETA_COUNT = 6
DRAWS_PER_PART = 25_000
METRICS = ("factor_mean_t", "factor_alpha_mimicking_t", "industry_mean_t", "factor_controls_industry_t",
           "industry_controls_factor_t", "factor_alpha_latent_t")


def momentum(returns):
    signal, payoff = returns[:-1], returns[1:]
    median = np.median(signal, axis=1, keepdims=True)
    ranks = (signal > median).astype(float) - (signal < median)
    return (ranks * payoff).sum(axis=1) / (returns.shape[1] // 2)


def intercept_t(y, predictors=None):
    if predictors is None:
        return y.mean() / y.std(ddof=1) * np.sqrt(len(y))
    design = np.column_stack([np.ones(len(y)), predictors])
    covariance = np.linalg.inv(design.T @ design)
    coefficients = covariance @ (design.T @ y)
    residuals = y - design @ coefficients
    variance = (residuals @ residuals) / (len(y) - design.shape[1])
    return coefficients[0] / np.sqrt(variance * covariance[0, 0])


def one_draw(theta, rng, industry_variance=0.3):
    stocks, months, factors, industries = 2_000, 702, 20, 20
    membership = rng.integers(industries, size=stocks)
    counts = np.bincount(membership, minlength=industries)
    if (counts == 0).any():
        raise ValueError("A simulated industry has no stocks")
    industry_loadings = rng.normal(size=(industries, factors)) * np.sqrt(theta)
    loadings = industry_loadings[membership] + rng.normal(size=(stocks, factors)) * np.sqrt(1 - theta)
    centered = loadings - loadings.mean(axis=0)
    weights = np.linalg.solve(centered.T @ centered, centered.T)
    industry_weights = np.column_stack([weights[:, membership == group].sum(axis=1) for group in range(industries)])
    mean_loadings = np.vstack([loadings[membership == group].mean(axis=0) for group in range(industries)])

    # Project stock-specific shocks onto the industry means and the orthogonal portfolio component.
    covariance = 0.3 * (weights @ weights.T - (industry_weights / counts) @ industry_weights.T)
    eigenvalues, eigenvectors = eigh(covariance)
    if eigenvalues.min() < -1e-10:
        raise ValueError("Projected stock covariance is not positive semidefinite")
    residual_root = eigenvectors * np.sqrt(np.maximum(eigenvalues, 0))

    persistence, innovation_variance = 0.8, 0.00072
    initial = rng.normal(size=factors) * np.sqrt(innovation_variance / (1 - persistence ** 2))
    innovations = rng.normal(size=(months, factors)) * np.sqrt(innovation_variance)
    premium, _ = lfilter([1], [1, -persistence], innovations, axis=0, zi=(persistence * initial)[None, :])
    latent = premium + rng.normal(size=(months, factors)) * np.sqrt(0.018)
    industry_shocks = rng.normal(size=(months, industries)) * np.sqrt(industry_variance)
    industry_shocks += rng.normal(size=(months, industries)) * np.sqrt(0.3 / counts)
    residual_portfolios = rng.normal(size=(months, factors)) @ residual_root.T
    portfolios = latent + industry_shocks @ industry_weights.T + residual_portfolios
    industry_returns = latent @ mean_loadings.T + industry_shocks
    fm, im = momentum(portfolios), momentum(industry_returns)
    return (intercept_t(fm), intercept_t(fm, portfolios[1:]), intercept_t(im), intercept_t(fm, im), intercept_t(im, fm),
            intercept_t(fm, latent[1:]))


def shard_path(shard):
    return WORK / f"moments_{shard}.csv"


def simulate(shard, count, seed):
    rows = []
    for part in range(shard, THETA_COUNT * PARTS_PER_THETA, SHARDS):
        theta = (part // PARTS_PER_THETA) / 10
        rng = np.random.default_rng(np.random.SeedSequence([seed, part]))
        values = np.array([one_draw(theta, rng) for _ in range(count)])
        rows.extend(dict(theta=theta, metric=metric, draws=count, total=total, squares=squares)
                    for metric, total, squares in zip(METRICS, values.sum(axis=0), (values ** 2).sum(axis=0)))
    WORK.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(shard_path(shard), index=False)


def compare():
    moments = pd.concat([pd.read_csv(shard_path(shard)) for shard in range(SHARDS)])
    pooled = moments.groupby(["theta", "metric"], as_index=False)[["draws", "total", "squares"]].sum()
    pooled["computed_value"] = pooled.total / pooled.draws
    variance = (pooled.squares - pooled.total * pooled.computed_value) / (pooled.draws - 1)
    pooled["monte_carlo_se"] = np.sqrt(variance / pooled.draws)
    register = pd.read_csv(REGISTER)
    result = pooled.merge(register, on=["theta", "metric"], how="left", validate="one_to_one")
    if result.published_value.notna().sum() != len(register):
        raise ValueError("Missing simulation comparisons")
    result["difference"] = result.computed_value - result.published_value
    result["within_tolerance"] = (result.difference.abs() <= result.tolerance).astype("boolean").mask(result.published_value.isna())
    result.drop(columns=["total", "squares"]).to_csv(RESULT, index=False)


def variance_path(shard):
    return WORK / f"variance_moments_{shard}.csv"


def variance_simulation(shard, count, seed):
    rows = []
    for part in range(shard, THETA_COUNT * PARTS_PER_THETA, SHARDS):
        theta = (part // PARTS_PER_THETA) / 10
        for variance in VARIANCES:
            rng = np.random.default_rng(np.random.SeedSequence([seed, part, 1]))
            estimates = np.array([one_draw(theta, rng, variance) for _ in range(count)])
            rows.extend(dict(theta=theta, industry_variance=variance, metric=metric, draws=count, total=total)
                        for metric, total in zip(METRICS[:-1], estimates[:, :-1].sum(axis=0)))
    WORK.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(variance_path(shard), index=False)


def compare_variance():
    moments = pd.concat([pd.read_csv(variance_path(shard)) for shard in range(SHARDS)])
    pooled = moments.groupby(["industry_variance", "theta", "metric"], as_index=False)[["draws", "total"]].sum()
    pooled["computed_value"] = pooled.total / pooled.draws
    register = pd.read_csv(REGISTER)
    cells = pooled.merge(register, on=["theta", "metric"], validate="many_to_one")
    if len(cells) != len(VARIANCES) * len(register):
        raise ValueError("Incomplete variance comparison")
    cells["absolute_difference"] = (cells.computed_value - cells.published_value).abs()
    summary = cells.groupby("industry_variance", as_index=False).agg(
        cells=("metric", "size"), mean_absolute_difference=("absolute_difference", "mean"),
        max_absolute_difference=("absolute_difference", "max"))
    baseline = summary.loc[summary.industry_variance == 0.30, "mean_absolute_difference"].item()
    summary["gap_reduced"] = summary.mean_absolute_difference < baseline
    summary.to_csv(VARIANCE_RESULT, index=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("mode", choices=("simulate", "compare", "variance", "compare_variance"))
    parser.add_argument("--shard", type=int, choices=range(SHARDS))
    parser.add_argument("--draws", type=int)
    args = parser.parse_args()
    if args.mode in ("simulate", "variance"):
        draw, default = (simulate, DRAWS_PER_PART) if args.mode == "simulate" else (variance_simulation, VARIANCE_DRAWS)
        count = default if args.draws is None else args.draws
        if args.shard is None or count < 2:
            parser.error("Simulation needs a shard and at least two draws")
        draw(args.shard, count, random_seed(args.root))
    elif args.mode == "compare":
        compare()
    else:
        compare_variance()


if __name__ == "__main__":
    main()
