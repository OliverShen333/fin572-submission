"""Direct construction of portfolio exposures from the strategy equations."""
import numpy as np
from scipy.stats import rankdata


def exposures(raw, width):
    scales = np.full(raw.shape, np.nan)
    for row in range(len(raw)):
        for column in range(raw.shape[1]):
            observed = raw[:row + 1, column]
            observed = observed[np.isfinite(observed)]
            if len(observed) >= 12:
                standard_deviation = np.std(observed, ddof=1)
                if standard_deviation > 0:
                    scales[row, column] = .1 / np.sqrt(12) / standard_deviation
    weights = np.zeros(raw.shape)
    prior = np.zeros(raw.shape[1])
    prior_eligible = np.zeros(raw.shape[1], dtype=bool)
    for close in range(1, len(raw)-1):
        signal = raw[close] * scales[close-1]
        eligible = np.isfinite(signal) & np.isfinite(scales[close])
        count = eligible.sum()
        side = np.zeros(raw.shape[1])
        if count:
            scores = signal[eligible]
            side[eligible] = np.sign(scores - np.median(scores))
            if width and count > width:
                ranks = rankdata(scores)
                band = np.abs(ranks - (count + 1)/2) <= (width - 1)/2
                inside = eligible.copy()
                inside[eligible] = band
                keep = inside & prior_eligible
                side[keep] = prior[keep]
        for sign in (1, -1):
            leg = side == sign
            if leg.any():
                weights[close+1, leg] = sign * scales[close, leg] / leg.sum()
        prior, prior_eligible = side, eligible
    return weights
