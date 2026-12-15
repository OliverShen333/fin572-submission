"""Estimate the stated models for Internet Appendix Tables A3 and A6."""
import argparse

import pandas as pd
import statsmodels.api as sm

from .archive_strategies import BENCHMARK


FACTOR_INPUT = "work/replication/archive/fmfactors_clean.dta"
STRATEGY_INPUT = "work/replication/archive/factor_strategies.dta"
BENCHMARK_INPUT = "work/replication/external_factors.csv"
Q_INPUT = "work/replication/q_factors.csv"
A3_OUTPUT = "results/replication/archive/table_a3_stated.csv"
A6_OUTPUT = "results/replication/archive/table_a6_models.csv"
Q_FACTORS = ["r_mkt", "r_me", "r_ia", "r_roe"]


def estimate(frame, target, regressors):
    frame = frame.dropna(subset=[target, *regressors])
    model = sm.OLS(frame[target], sm.add_constant(frame[regressors])).fit()
    return {"alpha": model.params["const"] * 100, "t_alpha": model.tvalues["const"],
            "adj_r2_pct": model.rsquared_adj * 100, "n": int(model.nobs)}


def factor_models(factors, benchmarks):
    frame = factors.merge(benchmarks, on="yyyymm", how="inner", validate="many_to_one")
    rows = []
    for name, factor in frame.groupby("factorname"):
        for target in ("factorret", "factorret_in"):
            fit = estimate(factor, target, BENCHMARK)
            rows.extend(dict(strategy=f"{name}:{target}", metric=metric, computed_value=fit[metric])
                        for metric in ("alpha", "t_alpha"))
    return pd.DataFrame(rows)


def strategy_models(strategies, q_factors):
    frame = strategies.merge(q_factors, on="yyyymm", how="inner", validate="one_to_one")
    rows = []
    for label, target in (("as_written", "csfmom1"), ("stated", "tsmom1")):
        fit = estimate(frame, target, Q_FACTORS)
        rows.extend(dict(model=label, metric=metric, computed_value=value) for metric, value in fit.items())
    return pd.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True)
    parser.parse_args()
    factors = pd.read_stata(FACTOR_INPUT, columns=["yyyymm", "factorname", "factorret", "factorret_in"])
    factor_models(factors, pd.read_csv(BENCHMARK_INPUT)).to_csv(A3_OUTPUT, index=False)
    strategies = pd.read_stata(STRATEGY_INPUT, columns=["yyyymm", "csfmom1", "tsmom1"])
    strategy_models(strategies, pd.read_csv(Q_INPUT)).to_csv(A6_OUTPUT, index=False)


if __name__ == "__main__":
    main()
