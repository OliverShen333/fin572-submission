"""Selection sensitivity to factor-return perturbations."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from numba import njit

from .common import SOURCES, load, month, setup
from .diagnostics import pair
from .grid import OUTPUT


# Each factor is scaled to this annual volatility (the target of the original paper) once it has MIN_OBSERVATIONS returns.
VOLATILITY_TARGET = .1
MIN_OBSERVATIONS = 12


@njit
def simulate_grid(raw, widths):
    T,F=raw.shape; K=len(widths); sc=np.full((T,F),np.nan)
    for j in range(F):
        n=0; mean=0.; m2=0.
        for t in range(T):
            if np.isfinite(raw[t,j]):
                n+=1; dx=raw[t,j]-mean;mean+=dx/n;m2+=dx*(raw[t,j]-mean)
            if n>=MIN_OBSERVATIONS and m2>0:sc[t,j]=VOLATILITY_TARGET/np.sqrt(12.)/np.sqrt(m2/(n-1))
    w=np.zeros((K,T,F)); side=np.zeros((K,F));prev=np.zeros(F,np.bool_)
    for t in range(1,T-1):
        z=raw[t]*sc[t-1];ok=np.isfinite(z)&np.isfinite(sc[t]);inds=np.where(ok)[0];n=len(inds)
        ranks=np.zeros(F);baseline=np.zeros(F)
        for j in inds:
            less=0;eq=0
            for h in inds:
                if z[h]<z[j]:less+=1
                elif z[h]==z[j]:eq+=1
            ranks[j]=less+(eq+1)/2.
        if n:
            med=np.median(z[inds])
            for j in inds:baseline[j]=np.sign(z[j]-med)
        for ik in range(K):
            k=widths[ik];requested=baseline.copy()
            if k and n>k:
                center=(n+1)/2.
                for j in inds:
                    if ranks[j]>=center-(k-1)/2. and ranks[j]<=center+(k-1)/2. and prev[j]:requested[j]=side[ik,j]
            side[ik]=requested;nl=np.sum(requested>0);ns=np.sum(requested<0)
            if nl and ns:
                for j in range(F):
                    if np.isfinite(sc[t,j]):
                        if requested[j]>0:w[ik,t+1,j]=sc[t,j]/nl
                        elif requested[j]<0:w[ik,t+1,j]=-sc[t,j]/ns
        prev=ok
    contrib=np.zeros((K,T,F));eligible=np.zeros(T,np.int64)
    for t in range(T):
        if t>=2:
            for j in range(F):
                if np.isfinite(raw[t-1,j]*sc[t-2,j]) and np.isfinite(sc[t-1,j]):eligible[t]+=1
        for ik in range(K):
            for j in range(F):
                payoff=raw[t,j] if np.isfinite(raw[t,j]) else 0.
                prior_weight=w[ik,t-1,j] if t else 0.
                contrib[ik,t,j]=1e4*w[ik,t,j]*payoff-5*abs(w[ik,t,j]-prior_weight)
    return contrib.sum(axis=2).T,contrib[0],eligible


def metrics(net, dates, widths, months):
    start = month(months["training_start"])
    training = (dates >= start) & (dates <= month(months["training_end"]))
    validation = (dates >= month(months["validation_start"])) & (dates <= month(months["validation_end"]))
    delta = net - net[:, [0]]
    means = delta[training].mean(axis=0)
    winner = int(np.argmax(means))
    years = np.unique(dates[training].year)
    choices = []
    for year in years[11:]:
        before = training & (dates.year < year)
        choices.append(widths[int(np.argmax(delta[before].mean(axis=0)))])
    changes = np.diff(choices)
    return dict(width=widths[winner], validation_bps=delta[validation, winner].mean(),
                changes=int(np.count_nonzero(changes)),
                average_change=np.abs(changes).mean() if len(changes) else 0,
                **{f"width_{width}_bps": means[i] for i, width in enumerate(widths)})


def perturb(raw, gaps, rng, method, block_length):
    noise = np.zeros_like(raw)
    for column, gap in enumerate(gaps):
        if len(gap) < 2:
            continue
        if method == "independent":
            noise[:, column] = rng.normal(0, gap.std(ddof=1), len(raw))
        else:
            starts = rng.integers(len(gap), size=((len(raw) + block_length - 1)//block_length, 1))
            indices = ((starts + np.arange(block_length)) % len(gap)).ravel()[:len(raw)]
            noise[:, column] = gap[indices] - (gap.mean() if method == "centered_blocks" else 0)
    return raw + noise


def run(root, draws=None):
    settings = setup(root)
    months, config = settings["months"], settings["estimation"]
    widths = np.asarray(config["widths"])
    panels = {source: load(source, "validation", months) for source in SOURCES}
    rebuilt, archive = pair(panels, "pool43")
    months_index = rebuilt.index
    difference = (rebuilt - archive).loc[month(months["training_start"]):month(months["training_end"])]
    gaps = [difference[name].dropna().to_numpy() for name in difference]
    rows = []
    observed = []
    for source, panel in zip(SOURCES, (rebuilt, archive)):
        net, _, _ = simulate_grid(panel.to_numpy(), widths)
        observed.append(dict(source=source, **metrics(net, months_index, widths, months)))
    for draw in range(draws or config["counterfactual_draws"]):
        for index, method in enumerate(("independent", "blocks", "centered_blocks")):
            seed = config["seed"] * 10000 + 10 * draw + index
            for source, panel in zip(SOURCES, (rebuilt, archive)):
                changed = perturb(panel.to_numpy(), gaps, np.random.default_rng(seed), method, config["block_length"])
                net, _, _ = simulate_grid(changed, widths)
                rows.append(dict(source=source, method=method, draw=draw, **metrics(net, months_index, widths, months)))
    pd.DataFrame(observed).to_csv(OUTPUT / "noise_observed.csv", index=False)
    pd.DataFrame(rows).to_csv(OUTPUT / "noise_selection.csv", index=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--draws", type=int)
    args = parser.parse_args()
    run(args.root, args.draws)


if __name__ == "__main__":
    main()
