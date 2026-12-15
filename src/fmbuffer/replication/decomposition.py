"""Measure Table 11 sensitivity to missing return terms and the bootstrap draw count."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from fmbuffer.buffer.common import random_seed


METRICS = ("autocov", "crosscov", "auto_return", "cross_return", "mean_effect", "total")
TARGET_VOLATILITY = 0.1 / np.sqrt(12)
DRAWS = 5_000
FACTORS = "work/replication/archive/scaled_factors.dta"
INDUSTRIES = "raw/public/archive_industries.dta"
OUTPUT = "results/replication_decomposition.csv"


def linear_momentum(current, lagged, omit_missing_terms=False):
    size = current.shape[1]
    current_observed = np.isfinite(current).astype(float)
    lagged_observed = np.isfinite(lagged).astype(float)
    x, y = np.nan_to_num(current), np.nan_to_num(lagged)
    counts = current_observed.T @ lagged_observed
    covariances = (x.T @ y - (x.T @ lagged_observed) * (current_observed.T @ y) / counts) / (counts - 1)
    own = np.trace(covariances)
    cross = covariances.sum() - own

    lagged_count = lagged_observed.sum(axis=1)
    lagged_mean = np.full(len(lagged), np.nan)
    np.divide(y.sum(axis=1), lagged_count, out=lagged_mean, where=lagged_count > 0)
    terms = (lagged - lagged_mean[:, None]) * current / size
    returns = terms.sum(axis=1)
    if omit_missing_terms:
        returns = np.nansum(terms, axis=1)
        returns[~np.isfinite(terms).any(axis=1)] = np.nan
    scale = TARGET_VOLATILITY / np.nanstd(returns, ddof=1)
    own_return = own * (size - 1) / size**2 * scale
    cross_return = -cross / size**2 * scale
    total = np.nanmean(returns) * scale
    return np.array([own / size, cross / (size * (size - 1)), 100 * own_return, 100 * cross_return,
                     100 * (total - own_return - cross_return), 100 * total]), np.isfinite(returns).sum()


def estimates(frame, draws, seed):
    current, lagged = frame.to_numpy() * 100, frame.shift().to_numpy() * 100
    rows = []
    for rule, omit_missing in (("missing_propagates", False), ("missing_terms_zero", True)):
        values, months = linear_momentum(current, lagged, omit_missing_terms=omit_missing)
        rows.extend(dict(rule=rule, metric=metric, value=value, effective_months=months, draws=0)
                    for metric, value in zip(METRICS, values))
    rng = np.random.default_rng(seed)
    bootstrap = []
    for _ in range(draws):
        sample = rng.integers(len(frame), size=len(frame))
        bootstrap.append(linear_momentum(current[sample], lagged[sample])[0])
    errors = np.array(bootstrap).std(axis=0, ddof=1)
    rows.extend(dict(rule="bootstrap_standard_error", metric=metric, value=value, effective_months=None, draws=draws)
                for metric, value in zip(METRICS, errors))
    return pd.DataFrame(rows)


def run(draws, seed):
    factors = pd.read_stata(FACTORS, columns=["yyyymm", "factorid", "factorret"])
    industries = pd.read_stata(INDUSTRIES, columns=["yyyymm", "industryid", "mgindustryret"])
    factor_panel = factors.loc[factors.yyyymm >= 196307].pivot(index="yyyymm", columns="factorid", values="factorret").dropna(how="all")
    industry_panel = industries.loc[industries.yyyymm >= 196307].pivot(index="yyyymm", columns="industryid", values="mgindustryret")
    output = pd.concat([estimates(factor_panel, draws, seed).assign(model="Factors"),
                        estimates(industry_panel.dropna(axis=1, how="all"), draws, seed).assign(model="Industries")])
    output.to_csv(OUTPUT, index=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True)
    parser.add_argument("--draws", type=int, default=DRAWS)
    args = parser.parse_args()
    if args.draws < 2:
        parser.error("The bootstrap needs at least two draws")
    run(args.draws, random_seed(Path(args.root)))


if __name__ == "__main__":
    main()
