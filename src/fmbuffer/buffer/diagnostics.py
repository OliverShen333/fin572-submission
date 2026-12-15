"""Matched availability, source gaps and rank-band behavior."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from .common import EXTENDED_POOLS, POOLS, SOURCES, load, month, paths, setup, wide
from .grid import OUTPUT, score
from .selection import choose
from fmbuffer.momentum.strategies import (bands, exposure_from_sides, position_history,
                                          returns_from_exposures, scale_and_signal)


def pair(panels, pool):
    rebuilt, archive = (wide(panels[source], pool) for source in SOURCES)
    if not rebuilt.index.equals(archive.index) or not rebuilt.columns.equals(archive.columns):
        raise ValueError(f"Sources have different dimensions for {pool}")
    return rebuilt, archive


def matched(panels, months, config):
    widths = config["widths"]
    rows = []
    for pool in EXTENDED_POOLS:
        rebuilt, archive = pair(panels, pool)
        available = rebuilt.notna() & archive.notna()
        for source, raw in zip(SOURCES, (rebuilt, archive)):
            for alignment, sample in (("available", raw), ("matched", raw.where(available))):
                strategy = paths(sample, widths)
                selections = {}
                for period in ("training", "validation"):
                    result, _, deltas = score(strategy, f"{source}_{pool}", widths,
                                              months[f"{period}_start"], months[f"{period}_end"], config["primary_cost"])
                    if period == "training":
                        selections = choose(deltas, widths)
                    rows.extend({**row, "period": period, "availability": alignment,
                                 "selected_one_se": row["width"] == selections["one_se"],
                                 "selected_maximum_mean": row["width"] == selections["maximum_mean"]} for row in result)
    return rows


def source_gap(panels, months, config):
    rows = []
    for pool in POOLS:
        rebuilt, archive = pair(panels, pool)
        strategy = {source: paths(raw, config["widths"]) for source, raw in zip(SOURCES, (rebuilt, archive))}
        for period in ("training", "validation"):
            start, end = (month(months[f"{period}_{word}"]) for word in ("start", "end"))
            diff = rebuilt.loc[start:end] - archive.loc[start:end]
            for factor in diff:
                rows.append(dict(pool=pool, period=period, factor=factor, paired_months=diff[factor].count(),
                                 mean_gap_bps=1e4*diff[factor].mean(), abs_gap_bps=1e4*diff[factor].abs().mean(),
                                 correlation=rebuilt[factor].loc[start:end].corr(archive[factor].loc[start:end])))
        combined = []
        for source in SOURCES:
            grid, _, _ = score(strategy[source], source, config["widths"], months["validation_start"],
                               months["validation_end"], config["primary_cost"])
            combined.append(pd.DataFrame(grid).set_index("width"))
        gaps = combined[0][["gross_delta_bps", "net_delta_bps", "turnover"]] - combined[1][["gross_delta_bps", "net_delta_bps", "turnover"]]
        gaps.assign(pool=pool).reset_index().to_csv(OUTPUT / f"{pool}_strategy_gap.csv", index=False)
    pd.DataFrame(correlation_and_mechanism(panels, months, config)).to_csv(OUTPUT / "correlation_and_snr.csv", index=False)
    return rows



def correlated(left, right):
    if left.std() > 0 and right.std() > 0:
        return left.corr(right)
    return np.nan


def increments(frame, baseline, cost):
    gross = 1e4 * (frame.gross_return - baseline.gross_return)
    saved = cost * (baseline.one_way_turnover - frame.one_way_turnover)
    return gross, gross + saved, saved


def correlation_and_mechanism(panels, months, config):
    relationships, decomposition = [], []
    periods = {
        "analysis": (months["training_start"], months["validation_end"]),
        "training": (months["training_start"], months["training_end"]),
        "validation": (months["validation_start"], months["validation_end"]),
    }
    widths = config["widths"]
    cost = config["primary_cost"]
    for pool in POOLS:
        native = pair(panels, pool)
        availability = native[0].notna() & native[1].notna()
        matched = [source.where(availability) for source in native]
        for alignment, samples in (("available", native), ("matched", matched)):
            rebuilt, archive = samples
            current = paths(rebuilt, widths)
            comparison = paths(archive, widths)
            for period, (first, last) in periods.items():
                scope = slice(month(first), month(last))
                for width in widths:
                    r, a = current[width][0].loc[scope], comparison[width][0].loc[scope]
                    gross_r, net_r, saved_r = increments(r, current[0][0].loc[scope], cost)
                    gross_a, net_a, saved_a = increments(a, comparison[0][0].loc[scope], cost)
                    relationships.append(dict(pool=pool, availability=alignment, period=period, width=width,
                                              months=len(r), gross_level_correlation=correlated(r.gross_return, a.gross_return),
                                              gross_delta_correlation=correlated(gross_r, gross_a),
                                              net_delta_correlation=correlated(net_r, net_a),
                                              saved_cost_correlation=correlated(saved_r, saved_a),
                                              archive_gross_sd_bps=1e4*a.gross_return.std(),
                                              gross_source_gap_sd_bps=1e4*(r.gross_return-a.gross_return).std(),
                                              net_delta_gap_bps=(net_r-net_a).mean(),
                                              net_delta_gap_sd_bps=(net_r-net_a).std()))
        rebuilt, archive = matched
        rebuilt_scale, _ = scale_and_signal(rebuilt)
        archive_scale, _ = scale_and_signal(archive)
        simulations = {}
        for width in widths:
            rebuilt_side = current[width][2]
            archive_side = comparison[width][2]
            signal_scale_side = position_history(*bands(archive * rebuilt_scale.shift(), archive_scale, width))
            signal_payoff_side = position_history(*bands(rebuilt * archive_scale.shift(), archive_scale, width))
            return_unit = pd.DataFrame(1., index=rebuilt.index, columns=rebuilt.columns)
            unscaled_rebuilt = position_history(*bands(rebuilt, return_unit, width))
            unscaled_archive = position_history(*bands(archive, return_unit, width))
            definitions = {
                "payoff": (rebuilt, archive_side, archive_scale, True),
                "payoff_and_weight_scale": (rebuilt, archive_side, rebuilt_scale, True),
                "side": (archive, rebuilt_side, archive_scale, True),
                "signal_scale": (archive, signal_scale_side, archive_scale, True),
                "signal_return": (archive, signal_payoff_side, archive_scale, True),
                "rebuilt_unbalanced": (rebuilt, rebuilt_side, rebuilt_scale, False),
                "archive_unbalanced": (archive, archive_side, archive_scale, False),
                "rebuilt_unscaled": (rebuilt, unscaled_rebuilt, return_unit, True),
                "archive_unscaled": (archive, unscaled_archive, return_unit, True),
            }
            simulations[width] = {key: returns_from_exposures(raw, exposure_from_sides(
                sides, scale, balance_legs=balanced)[0]) for key, (raw, sides, scale, balanced) in definitions.items()}
        for period, (first, last) in periods.items():
            scope = slice(month(first), month(last))
            for width in widths[1:]:
                archive_frame = comparison[width][0].loc[scope]
                archive_base = comparison[0][0].loc[scope]
                rebuilt_frame = current[width][0].loc[scope]
                rebuilt_base = current[0][0].loc[scope]
                archive_gross, archive_net, _ = increments(archive_frame, archive_base, cost)
                _, matched_net, _ = increments(rebuilt_frame, rebuilt_base, cost)
                matched_mse = ((matched_net - archive_net)**2).mean()
                cases = {label: (simulations[width][label].loc[scope], simulations[0][label].loc[scope],
                                 archive_gross, archive_net)
                         for label in ("payoff", "payoff_and_weight_scale", "side", "signal_scale", "signal_return")}
                cases["paired_availability"] = (rebuilt_frame, rebuilt_base, archive_gross, archive_net)
                cases["median_side"] = (archive_frame, simulations[0]["side"].loc[scope], archive_gross, archive_net)
                cases["buffer_side"] = (simulations[width]["side"].loc[scope], archive_base, archive_gross, archive_net)
                for variant in ("unscaled", "unbalanced"):
                    gross, net, _ = increments(simulations[width][f"archive_{variant}"].loc[scope],
                                               simulations[0][f"archive_{variant}"].loc[scope], cost)
                    cases[variant] = (simulations[width][f"rebuilt_{variant}"].loc[scope],
                                      simulations[0][f"rebuilt_{variant}"].loc[scope], gross, net)
                for label, (frame, baseline, gross, net) in cases.items():
                    changed_gross, changed_net, _ = increments(frame, baseline, cost)
                    mse = ((changed_net-net)**2).mean()
                    decomposition.append(dict(pool=pool, period=period, width=width, component=label,
                                              net_delta_correlation=correlated(changed_net, net),
                                              net_delta_rmse_bps=np.sqrt(mse),
                                              net_delta_gap_bps=(changed_net-net).mean(),
                                              gross_delta_gap_bps=(changed_gross-gross).mean(),
                                              error_share=mse/matched_mse if matched_mse else np.nan))
    pd.DataFrame(decomposition).to_csv(OUTPUT / "mechanism_decomposition.csv", index=False)
    return relationships


def spells(bits):
    changes = np.diff(np.r_[False, bits, False].astype(np.int8))
    return np.flatnonzero(changes < 0) - np.flatnonzero(changes > 0)


def band_profile(panels, months, config):
    rows = []
    for source in SOURCES:
        raw = wide(panels[source], "pool43")
        baseline, *buffered = paths(raw, [0, 5, 9, 13]).values()
        use = (raw.index >= month(months["training_start"])) & (raw.index <= month(months["validation_end"]))
        prior_base = baseline[2].shift(1, fill_value=0)
        for width, (_, _, side, band) in zip((5, 9, 13), buffered):
            held = side.shift(1, fill_value=0)
            in_band = band.shift(1, fill_value=False)
            for factor in raw:
                active_band = in_band.loc[use, factor]
                spell_lengths = spells(active_band.to_numpy())
                rows.append(dict(source=source, width=width, factor=factor,
                                 band_months=active_band.sum(), band_spells=len(spell_lengths),
                                 mean_band_spell=spell_lengths.mean() if len(spell_lengths) else 0,
                                 different_side_months=held.loc[use, factor].ne(prior_base.loc[use, factor]).sum(),
                                 opposite_side_months=(held.loc[use, factor]*prior_base.loc[use, factor]).eq(-1).sum()))
    return rows


COMMANDS = {"matched_pools": matched, "source_gap": source_gap, "band_profile": band_profile}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("method", choices=COMMANDS)
    args = parser.parse_args()
    settings = setup(args.root)
    months = settings["months"]
    panels = {source: load(source, "validation", months) for source in SOURCES}
    rows = COMMANDS[args.method](panels, months, settings["estimation"])
    pd.DataFrame(rows).to_csv(OUTPUT / f"{args.method}.csv", index=False)


if __name__ == "__main__":
    main()
