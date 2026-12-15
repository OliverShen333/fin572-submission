"""Common inputs and statistics for analysis tasks."""
from pathlib import Path
import math

import numpy as np
import pandas as pd
import statsmodels.api as sm
import tomli

from fmbuffer.momentum.strategies import scale_and_signal, simulate
from fmbuffer.oos.settings_guard import SELECTION_CAP, read_panel, verify_settings

SOURCES = ("rebuilt", "archive")
POOLS = ("pool43", "pool40", "pool37_neutral")
EXTENDED_POOLS = (*POOLS, "pool37_prior")
NORMAL_95 = 1.959963984540054
POWER_80 = NORMAL_95 + .8416212335729143


def setup(root):
    verify_settings(root)
    with (root / "config/analysis_settings.toml").open("rb") as stream:
        return tomli.load(stream)


def random_seed(root):
    """The seed of every random draw, from the `seed` key of config/analysis_settings.toml."""
    return setup(root)["estimation"]["seed"]


def data_path(source, period):
    return Path("work") / f"{source}_{period}_panel.csv.gz"


def load(source, period, months):
    if period == "training":
        return read_panel(data_path(source, period), months["sample_start"], min(months["training_end"], SELECTION_CAP))
    history = load(source, "training", months)
    return pd.concat([
        history,
        read_panel(data_path(source, "validation"), months["validation_start"], min(months["validation_end"], SELECTION_CAP)),
    ], ignore_index=True)


def wide(panel, pool):
    value = "industry_neutral_return" if pool == "pool37_neutral" else "standard_return"
    subset = panel.loc[panel[pool].astype(bool), ["yyyymm", "factor", value]]
    if subset.empty:
        raise ValueError(f"Pool has no factors: {pool}")
    raw = subset.pivot(index="yyyymm", columns="factor", values=value).sort_index()
    raw.index = pd.PeriodIndex(raw.index.astype(str), freq="M", name="month")
    return raw.reindex(pd.period_range(raw.index.min(), raw.index.max(), freq="M", name="month"))


def paths(raw, widths, delay=0):
    scale, signal = scale_and_signal(raw)
    return {width: simulate(raw, scale, signal, width, delay) for width in widths}


def month(value):
    return pd.Period(str(value), freq="M")


def window(frame, start, end, initial_cash_months=0):
    expected = pd.period_range(month(start), month(end), freq="M", name="month")
    selected = frame.reindex(expected)
    if selected[["gross_return", "one_way_turnover"]].isna().to_numpy().any():
        raise ValueError("Missing holding month")
    empty = (selected[["long_positions", "short_positions"]] <= 0).any(axis=1)
    permitted = np.zeros(len(selected), dtype=bool)
    if initial_cash_months:
        if initial_cash_months != 1:
            raise ValueError("Execution delay permits one initial cash month")
        first = selected.iloc[0]
        permitted[0] = bool(first.long_positions == 0 and first.short_positions == 0
                            and first.gross_return == 0 and first.one_way_turnover == 0
                            and first.eligible_factors == 0)
    if (empty.to_numpy() & ~permitted).any():
        raise ValueError("A holding month has an empty portfolio leg")
    return selected


def hac(values, predictors=None, lags=6):
    values = np.asarray(values, dtype=float)
    if len(values) < 2 or not np.isfinite(values).all():
        raise ValueError("HAC requires at least two finite observations")
    if predictors is None and not np.any(values):
        return 0.0, 0.0, 0.0
    design = np.ones((len(values), 1)) if predictors is None else sm.add_constant(predictors, has_constant="add")
    estimate = sm.OLS(values, design).fit(
        cov_type="HAC", cov_kwds={"maxlags": lags, "use_correction": True}, use_t=False
    )
    return float(estimate.params[0]), float(estimate.bse[0]), float(estimate.tvalues[0])


def block_indices(n, draws, block_length, seed):
    rng = np.random.default_rng(seed)
    starts = rng.integers(n, size=(draws, math.ceil(n / block_length), 1))
    return ((starts + np.arange(block_length)) % n).reshape(draws, -1)[:, :n]


def intervals(values, indices, lags=6):
    mean, se, t_stat = hac(values, lags=lags)
    draws = np.asarray(values)[indices].mean(axis=1)
    low, high = np.quantile(draws, [.025, .975])
    return dict(mean=mean, hac_se=se, hac_t=t_stat, hac_low=mean-NORMAL_95*se,
                hac_high=mean+NORMAL_95*se, bootstrap_low=low, bootstrap_high=high,
                mde_80=POWER_80*se)


def sharpe(values):
    return np.sqrt(12) * values.mean(axis=0) / values.std(axis=0, ddof=1)


def month_keys(index):
    return index.year * 100 + index.month
