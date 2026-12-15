"""Sign-flip return-noise experiment for the manuscript correlation figure."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from fmbuffer.buffer.common import load, month, paths, setup, wide

# Widths of the experiment: a subset of the width grid in config/analysis_settings.toml, each with a sign-flip perturbation.
WIDTHS = (0, 1, 3, 5, 7, 9, 11, 13, 15, 19, 25)


def draw_correlations(raw, baseline, use, cost):
    strategy = paths(raw, WIDTHS)
    base = strategy[0][0]
    normal = base.gross_return-cost*base.one_way_turnover
    rows = []
    for width in WIDTHS[1:]:
        frame = strategy[width][0]
        delta = (frame.gross_return-cost*frame.one_way_turnover-normal).loc[use]
        rows.append(dict(width=width, correlation=delta.corr(baseline[width])))
    return rows


def run(root, shard, draws_per_stream=20):
    settings = setup(root)
    months = settings['months']
    panels = {source: load(source, 'validation', months) for source in ('rebuilt', 'archive')}
    rebuilt, archive = (wide(panels[source], 'pool43') for source in ('rebuilt', 'archive'))
    archive_small = wide(panels['archive'], 'pool40')
    rebuilt_small = wide(panels['rebuilt'], 'pool40')
    both = rebuilt.notna() & archive.notna()
    matched = archive.where(both)
    residual = (rebuilt-archive).where(both, 0)
    spread = residual.where(both).std(ddof=1).to_numpy()
    spread_small = (rebuilt_small-archive_small).std(ddof=1).to_numpy()
    archive_spread = archive.std(ddof=1).to_numpy()
    use = (archive.index >= month(months['training_start'])) & (archive.index <= month(months['validation_end']))
    comparator = paths(matched, WIDTHS)
    base = comparator[0][0]
    cost = settings["estimation"]["primary_cost"]/10000  # basis points per unit of one-way turnover, as a fraction
    normal = base.gross_return-cost*base.one_way_turnover
    baseline = {width: (comparator[width][0].gross_return-cost*comparator[width][0].one_way_turnover-normal).loc[use] for width in WIDTHS[1:]}
    rows = []
    # Ten independent random streams define the experiment; eight tasks partition them.
    for stream in range(shard, 10, 8):
        rng = np.random.default_rng(settings["estimation"]["seed"]*1000+stream)
        for draw in range(draws_per_stream):
            # Advance the random stream over the two Gaussian designs preceding sign flips.
            rng.normal(0., spread[None, :], size=archive.shape)
            rng.normal(0., spread_small[None, :], size=archive_small.shape)
            signs = rng.choice([-1., 1.], size=(len(archive), 1))
            perturbed = matched+signs*residual
            rows.extend(dict(stream=stream, draw=draw, **row) for row in draw_correlations(perturbed, baseline, use, cost))
            for correlation in (.999, .995, .99, .98, .95):
                rng.normal(0., archive_spread[None, :]*np.sqrt(1/correlation**2-1), size=archive.shape)
    pd.DataFrame(rows).to_csv(f'results/paper_noise_{shard}.csv', index=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--shard', type=int, required=True, choices=range(8))
    parser.add_argument('--draws-per-stream', type=int, default=20)
    args = parser.parse_args()
    run(args.root, args.shard, args.draws_per_stream)


if __name__ == '__main__':
    main()
