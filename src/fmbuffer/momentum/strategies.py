"""Factor momentum signals, persistent sides and realized exposures."""
import numpy as np
import pandas as pd

MONTHLY_VOL_TARGET = 0.10 / np.sqrt(12)


def scale_and_signal(raw):
    """Compute the next allocation scale and the contemporaneous ranking signal."""
    known_sd = raw.expanding(min_periods=12).std(ddof=1)
    scale = MONTHLY_VOL_TARGET / known_sd.where(known_sd > 0)
    return scale, raw * scale.shift(1)


def bands(signal, scale, width):
    if width < 0 or width != 0 and width % 2 != 1:
        raise ValueError("Width must be zero or a positive odd integer")
    eligible = signal.notna() & scale.notna()
    eligible_signal = signal.where(eligible)
    median = eligible_signal.median(axis=1)
    baseline = eligible_signal.gt(median, axis=0).astype("int8") - eligible_signal.lt(median, axis=0).astype("int8")
    ranked = eligible_signal.rank(axis=1, method="average")
    count = eligible.sum(axis=1)
    midpoint = (count + 1) / 2
    half_width = (width - 1) / 2
    inside = ranked.ge(midpoint - half_width, axis=0) & ranked.le(midpoint + half_width, axis=0)
    inside = inside.where(count.gt(width), False)
    return eligible, baseline, inside


def position_history(eligible, baseline, inside):
    prior = np.zeros(eligible.shape[1], dtype=np.int8)
    prior_eligible = np.zeros_like(prior, dtype=bool)
    history = np.empty(eligible.shape, dtype=np.int8)
    for index, (valid, median, band) in enumerate(zip(eligible.to_numpy(), baseline.to_numpy(), inside.to_numpy())):
        side = np.where(valid, np.where(band & prior_eligible, prior, median), 0)
        history[index] = side
        prior, prior_eligible = side, valid
    return pd.DataFrame(history, index=eligible.index, columns=eligible.columns)


def returns_from_exposures(raw, exposures):
    missing = exposures.ne(0) & raw.isna()
    return pd.DataFrame({
        "gross_return": (exposures * raw.fillna(0)).sum(axis=1),
        "one_way_turnover": 0.5 * (exposures - exposures.shift(1, fill_value=0)).abs().sum(axis=1),
        "missing_held_factors": missing.sum(axis=1),
        "missing_absolute_exposure": exposures.abs().where(missing, 0).sum(axis=1),
    })


def exposure_from_sides(side, scale, lag=1, balance_legs=True):
    long, short = side.eq(1), side.eq(-1)
    long_count, short_count = long.sum(axis=1), short.sum(axis=1)
    if balance_legs:
        long_weights = long.div(long_count.replace(0, np.nan), axis=0).fillna(0)
        short_weights = short.div(short_count.replace(0, np.nan), axis=0).fillna(0)
    else:
        count = side.ne(0).sum(axis=1).replace(0, np.nan)
        long_weights = (2 * long).div(count, axis=0).fillna(0)
        short_weights = (2 * short).div(count, axis=0).fillna(0)
    exposure = ((long_weights - short_weights) * scale).fillna(0).shift(lag, fill_value=0)
    return exposure, long_count, short_count


def simulate(raw, scale, signal, width, delay=0):
    eligible, baseline, inside = bands(signal, scale, width)
    side = position_history(eligible, baseline, inside)
    lag = 1 + delay
    exposure, long_count, short_count = exposure_from_sides(side, scale, lag)
    monthly = returns_from_exposures(raw, exposure)
    monthly["eligible_factors"] = eligible.sum(axis=1).shift(lag, fill_value=0)
    monthly["long_positions"] = long_count.shift(lag, fill_value=0)
    monthly["short_positions"] = short_count.shift(lag, fill_value=0)
    monthly["band_rank_count"] = inside.sum(axis=1).shift(lag, fill_value=0)
    monthly["direct_flips"] = (np.sign(exposure) * np.sign(exposure.shift())).eq(-1).sum(axis=1)
    return monthly, exposure, side, inside


def time_series_momentum(scaled):
    history = scaled.shift().rolling(12, min_periods=12)
    return (scaled * np.where(history.sum() >= 0, 1, -1)).where(history.count().eq(12)).mean(axis=1)


def cross_sectional_momentum(scaled, condition_on_payoff=False):
    lagged = scaled.shift()
    if condition_on_payoff:
        lagged = lagged.where(scaled.notna())
    median = lagged.median(axis=1)
    return scaled.where(lagged.gt(median, axis=0)).mean(axis=1) - scaled.where(lagged.lt(median, axis=0)).mean(axis=1)
