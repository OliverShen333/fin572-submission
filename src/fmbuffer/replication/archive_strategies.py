"""The three historical strategies and their spanning regressions on the authors' archive.

Standard factor momentum, industry-neutral factor momentum and industry momentum are computed from the authors'
factor and industry returns with their published exclusions and signs. Each strategy is tested against the
five Fama-French factors, with and without momentum and with each other strategy added.
"""
import argparse
from pathlib import Path
import re

import numpy as np
import pandas as pd
import statsmodels.api as sm

from fmbuffer.buffer.common import setup
from fmbuffer.momentum.strategies import cross_sectional_momentum, scale_and_signal

STRATEGIES = ["standard_fm", "neutral_fm", "industry_momentum"]
BENCHMARK = ["mktrf", "smb", "hml", "rmw", "cma"]
EXCLUDED = re.compile(r"foreach var in (.*?) \{\n\s*drop if factorname")
FLIPPED = re.compile(r"foreach var in (.*?) \{\n\s*qui replace factorret = -factorret")


def factor_panels(program, factors):
    """Monthly returns by factor in the sign of the original studies, standard and industry-neutral."""
    excluded = EXCLUDED.search(program)[1].split()
    flipped = FLIPPED.search(program)[1].split()
    data = factors.loc[~factors.factorname.isin(excluded)].copy()
    data["month"] = pd.PeriodIndex(data.yyyymm.astype(int).astype(str), freq="M")
    data = data.loc[data.month >= pd.Period(year=1963, month=7, freq="M")]
    if data.duplicated(["month", "factorname"]).any() or data.factorname.nunique() != 43:
        raise ValueError("The factor file does not hold 43 factors once a month")
    months = pd.period_range(data.month.min(), data.month.max(), freq="M", name="month")
    flip = data.factorname.isin(flipped)
    panels = {}
    for column in ("factorret", "factorret_in"):
        data.loc[flip, column] = -data.loc[flip, column]
        panels[column] = data.pivot(index="month", columns="factorname", values=column).reindex(months).sort_index(axis=1)
    return panels


def factor_momentum(panel):
    """The authors' convention: payoffs that are missing in the month are dropped before the median of the lagged signal."""
    _, scaled = scale_and_signal(panel)
    strategy = cross_sectional_momentum(scaled, condition_on_payoff=True).dropna()
    strategy.index = strategy.index.year * 100 + strategy.index.month
    return strategy


def industry_momentum(industries):
    data = industries.loc[industries.yyyymm >= 196307].sort_values(["industryid", "yyyymm"])
    signal = data.groupby("industryid").mgindustryret.shift(1)
    cutoff = signal.groupby(data.yyyymm).transform("median")
    winners = data.loc[signal > cutoff].groupby("yyyymm").mgindustryret.mean()
    losers = data.loc[signal < cutoff].groupby("yyyymm").mgindustryret.mean()
    return (winners - losers).dropna().rename("industry_momentum")


def fit(frame, target, predictors, lags):
    x = sm.add_constant(frame[predictors]) if predictors else np.ones((len(frame), 1))
    model = sm.OLS(frame[target], x).fit()
    robust = model.get_robustcov_results(cov_type="HAC", maxlags=lags, use_t=True)
    low, high = robust.conf_int()[0]
    return {"months": int(model.nobs), "alpha_monthly_pct": 100 * model.params.iloc[0], "t_ols": model.tvalues.iloc[0],
            "t_hac6": robust.tvalues[0], "ci95_low_monthly_pct_hac6": 100 * low, "ci95_high_monthly_pct_hac6": 100 * high,
            "adj_r_squared": model.rsquared_adj}


def assemble(program, factors, industries, five, momentum):
    panels = factor_panels(program, factors)
    returns = pd.DataFrame({"standard_fm": factor_momentum(panels["factorret"]), "neutral_fm": factor_momentum(panels["factorret_in"])})
    frame = returns.join(industry_momentum(industries)).join(five).join(momentum)
    frame = frame.dropna(subset=STRATEGIES + BENCHMARK + ["umd"])
    frame.index.name = "yyyymm"
    return frame


def tables(frame, lags):
    performance, spanning = [], []
    for target in STRATEGIES:
        returns = frame[target]
        performance.append({"strategy": target, "first_month": frame.index.min(), "last_month": frame.index.max(),
                            "monthly_volatility_pct": 100 * returns.std(ddof=1),
                            "annualized_sharpe": np.sqrt(12) * returns.mean() / returns.std(ddof=1), **fit(frame, target, [], lags)})
        for label, base in (("FF5", BENCHMARK), ("FF5+UMD", BENCHMARK + ["umd"])):
            for extra in ["none", *[name for name in STRATEGIES if name != target]]:
                predictors = base if extra == "none" else base + [extra]
                spanning.append({"dependent_strategy": target, "benchmark": label, "added_strategy": extra, **fit(frame, target, predictors, lags)})
    performance = pd.DataFrame(performance).rename(columns={
        "alpha_monthly_pct": "mean_monthly_pct", "ci95_low_monthly_pct_hac6": "mean_ci95_low_monthly_pct_hac6",
        "ci95_high_monthly_pct_hac6": "mean_ci95_high_monthly_pct_hac6"}).drop(columns="adj_r_squared")
    return performance, pd.DataFrame(spanning)


def run(root):
    settings = setup(root)
    cutoff = settings["months"]["validation_end"]
    public = Path("raw/public")
    program = (public / "momentum_commands.do").read_text()
    factors = pd.read_stata(public / "archive_factors.dta")
    industries = pd.read_stata(public / "archive_industries.dta", columns=["yyyymm", "industryid", "mgindustryret"])
    benchmark = pd.read_csv("work/replication/external_factors.csv", index_col="yyyymm")
    benchmark = benchmark.loc[benchmark.index <= cutoff]
    frame = assemble(program, factors, industries, benchmark[BENCHMARK], benchmark["umd"])
    expected = pd.period_range(pd.Period(year=1964, month=8, freq="M"), pd.Period(year=2021, month=12, freq="M"))
    if list(frame.index) != list(expected.year * 100 + expected.month):
        raise ValueError("The common sample is not the 689 holding months of the original study")
    performance, spanning = tables(frame, settings["estimation"]["hac_lags"])
    out = Path("results")
    performance.to_csv(out / "archive_replication.csv", index=False)
    spanning.to_csv(out / "archive_spanning.csv", index=False)
    frame.to_csv(out / "archive_strategy_returns.csv")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    args = parser.parse_args()
    run(args.root)


if __name__ == "__main__":
    main()
