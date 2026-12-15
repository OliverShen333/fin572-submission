"""Compare observed width choices with randomized position rules."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from numba import njit, prange

from fmbuffer.momentum.strategies import bands, scale_and_signal
from .common import load, month, paths, setup, wide
from .grid import OUTPUT


@njit(parallel=True,cache=False)
def batch(base,dist,valid,scale,payoff,u,mode,k,prob):
    B=u.shape[0];N,F=base.shape
    gs=np.zeros((B,N));ts=np.zeros((B,N))
    for s in prange(B):
        prior_side=np.zeros(F,np.int8);prevexp=np.zeros(F);side=np.zeros(F,np.int8)
        for t in range(N-1):
            nv=0
            for j in range(F):nv+=valid[t,j]
            center=(nv+1)/2
            nl=0;ns=0
            for j in range(F):
                bs=base[t,j];d=dist[t,j]
                if mode==3 and valid[t,j]:
                    rank=1
                    for z in range(F):
                        if valid[t,z] and (u[s,t,z]<u[s,t,j] or (u[s,t,z]==u[s,t,j] and z<j)):rank+=1
                    d=rank-center;bs=1 if d>0 else (-1 if d<0 else 0)
                val=bs
                incumbent=valid[t,j] and t>0 and valid[t-1,j]
                if incumbent:
                    hold=False
                    if mode==1:hold=u[s,t,j]<prob
                    elif mode==2:hold=(prior_side[j]*bs==-1) and u[s,t,j]<prob
                    elif k>0:hold=nv>k and abs(d)<=(k-1)/2
                    if hold:val=prior_side[j]
                if not valid[t,j]:val=0
                side[j]=val
                if val==1:nl+=1
                if val==-1:ns+=1
            g=0.;turn=0.
            for j in range(F):
                e=0.
                if side[j]==1 and nl>0:e=scale[t,j]/nl
                elif side[j]==-1 and ns>0:e=-scale[t,j]/ns
                g+=e*payoff[t+1,j]
                turn+=abs(e-prevexp[j])/2
                prevexp[j]=e;prior_side[j]=side[j]
            gs[s,t+1]=g;ts[s,t+1]=turn
    return gs,ts

def run(root, draws=None):
    settings = setup(root)
    months, config = settings["months"], settings["estimation"]
    draws = draws or config["counterfactual_draws"]
    raw = wide(load("rebuilt", "validation", months), "pool43")
    selections = json.loads((OUTPUT / "selected_width.json").read_text())["rebuilt_pool43"]
    widths = sorted({selections["one_se"], selections["maximum_mean"]})
    scale, signal = scale_and_signal(raw)
    eligible, baseline, _ = bands(signal, scale, 0)
    rank = signal.where(eligible).rank(axis=1, method="average")
    distance = rank.sub((eligible.sum(axis=1) + 1) / 2, axis=0)
    args = (baseline.to_numpy(np.int8), distance.fillna(999).to_numpy(), eligible.to_numpy(),
            scale.fillna(0).to_numpy(), raw.fillna(0).to_numpy())
    rng = np.random.default_rng(config["seed"])
    uniforms = rng.random((draws, *raw.shape), dtype=np.float32)
    observed = paths(raw, sorted({0, *widths}))
    random_rank = {width: batch(*args, uniforms, 3, width, 0.) for width in observed}
    for width, (frame, _, _, _) in observed.items():
        gross, turnover = batch(*args, uniforms[:1], 0, width, 0.)
        np.testing.assert_allclose(gross[0], frame.gross_return, atol=1e-9, rtol=1e-9)
        np.testing.assert_allclose(turnover[0], frame.one_way_turnover, atol=1e-9, rtol=1e-9)
    rows, calibrations = [], []
    for period in ("training", "validation"):
        start, end = (month(months[f"{period}_{bound}"]) for bound in ("start", "end"))
        take = (raw.index >= start) & (raw.index <= end)
        base = observed[0][0].loc[take]
        cost = config["primary_cost"]
        for width in widths:
            actual = observed[width][0].loc[take]
            real_gross = 10000 * (actual.gross_return - base.gross_return).mean()
            real_net = real_gross + cost * (base.one_way_turnover - actual.one_way_turnover).mean()
            random_gross, random_turn = random_rank[width]
            base_gross, base_turn = random_rank[0]
            families = [("random_ranking", random_gross, random_turn, base_gross[:, take], base_turn[:, take])]
            for mode, label in ((1, "retain_incumbents"), (2, "block_opposite_flips")):
                target = actual.one_way_turnover.mean()
                low, high = 0., 1.
                for _ in range(24):
                    probability = (low + high) / 2
                    _, turn = batch(*args, uniforms, mode, 0, probability)
                    if turn[:, take].mean() > target:
                        low = probability
                    else:
                        high = probability
                probability = (low + high) / 2
                gross, turn = batch(*args, uniforms, mode, 0, probability)
                calibrations.append(dict(period=period, width=width, family=label, probability=probability,
                                         target_turnover=target, realized_turnover=turn[:, take].mean()))
                families.append((label, gross, turn, base.gross_return.to_numpy(), base.one_way_turnover.to_numpy()))
            for family, gross, turn, gross_base, turn_base in families:
                gross_delta = 10000*(gross[:, take] - gross_base).mean(axis=1)
                net_delta = gross_delta + cost*(turn_base - turn[:, take]).mean(axis=1)
                for metric, values, observed_value in (("gross_bps", gross_delta, real_gross), ("net_bps", net_delta, real_net)):
                    low, median, high = np.quantile(values, [.025, .5, .975])
                    rows.append(dict(period=period, width=width, family=family, metric=metric,
                                     observed=observed_value, mean=values.mean(), low=low, median=median, high=high,
                                     upper_tail=(1+(values >= observed_value).sum())/(draws+1)))
    pd.DataFrame(rows).to_csv(OUTPUT / "counterfactual.csv", index=False)
    pd.DataFrame(calibrations).to_csv(OUTPUT / "counterfactual_calibration.csv", index=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--draws", type=int)
    args = parser.parse_args()
    run(args.root, args.draws)


if __name__ == "__main__":
    main()
