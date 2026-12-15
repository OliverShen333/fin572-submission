"""Width selection using training months."""
import numpy as np

from .common import hac


def choose(deltas, widths):
    means = deltas.mean(axis=0)
    winner = int(np.argmax(means))
    _, se, _ = hac(deltas[:, winner])
    threshold = means[winner] - se
    narrow = int(np.flatnonzero(means >= threshold)[0])
    return dict(one_se=widths[narrow], maximum_mean=widths[winner], maximum_mean_bps=float(means[winner]),
                maximum_hac_se_bps=se, one_se_threshold_bps=float(threshold))
