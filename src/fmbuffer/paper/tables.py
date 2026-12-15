"""Generate table bodies from the result artifacts of the tasks."""
import argparse
import csv
import json
from pathlib import Path
import re

import numpy as np
import pandas as pd
import tomli


def number(value, decimals=2):
    text = f"{float(value):.{decimals}f}"
    if float(text) == 0:
        text = text.lstrip("-")
    return text.replace("-", "$-$")


def archive_comparison_values():
    """Counts of the replication comparison, keyed by the slug of the claim, with derived totals."""
    rows = pd.read_csv("results/replication_manuscript_archive.csv")
    values = {"archive_comparison_" + re.sub(r"[^a-z0-9]+", "_", claim.lower()).strip("_"): float(value)
              for claim, value in zip(rows.claim, rows.computed_value)}
    prefix, suffix = "archive_comparison_", "_historical_{}"
    for name, tables in (("core_a3_a6", ("core_tables", "a3", "a6")),):
        values[prefix + name + "_within"] = sum(values[prefix + t + suffix.format("within_tolerance")] for t in tables)
        values[prefix + name + "_cells"] = sum(values[prefix + t + suffix.format("comparison_count")] for t in tables)
    values[prefix + "4_historical_outside_tolerance"] = (values[prefix + "4_historical_comparison_count"]
                                                         - values[prefix + "4_historical_within_tolerance"])
    return values


def interval(low, high, decimals=2):
    return f"[{number(low, decimals)}, {number(high, decimals)}]"


def row_text(cells, collapse=False):
    text = " & ".join(cells)
    while collapse and "&  &" in text:
        text = text.replace("&  &", "& &")
    return text + r" \\"


def table(columns, header, rows, collapse=False):
    """Rows are cell lists or raw lines (a string is written unchanged); a header may span several raw lines."""
    lines = header.split("\n") if isinstance(header, str) else list(header)
    if not lines[-1].endswith(r"\\"):
        lines[-1] += r" \\"
    return "\n".join([r"\begin{tabular}{" + columns + "}", r"\toprule", *lines, r"\midrule",
                      *[row if isinstance(row, str) else row_text(row, collapse) for row in rows], r"\bottomrule", r"\end{tabular}"]) + "\n"


def grouped(groups):
    """Concatenate row groups with a line space between them."""
    rows = []
    for index, group in enumerate(groups):
        if index:
            rows.append(r"\addlinespace")
        rows.extend(group)
    return rows


def stack(*parts):
    return r"\shortstack{" + r"\\".join(parts) + "}"


def one(frame, **filters):
    for key, value in filters.items():
        frame = frame.loc[frame[key].eq(value)]
    if len(frame) != 1:
        raise ValueError(f"Expected one table row for {filters}, found {len(frame)}")
    return frame.iloc[0]


def grid_body(frame, scenario, selected, prefix=False):
    rows = []
    for row in frame.loc[frame.scenario.eq(scenario)].sort_values("width").itertuples():
        values = [str(row.width), number(row.turnover_reduction_pct, 1), number(row.gross_delta_bps),
                  number(row.net_delta_bps-row.gross_delta_bps), number(row.net_delta_bps),
                  interval(row.gross_ci_low_bps, row.gross_ci_high_bps) if row.width else "--",
                  interval(row.net_ci_low_bps, row.net_ci_high_bps) if row.width else "--"]
        if row.width == selected:
            values = [r"\bfseries " + value for value in values]
        rows.append(values)
    if not rows:
        raise ValueError(f"Missing grid: {scenario}")
    return table("rrrrrcc", r"$k$ & Turnover red.\ (\%) & Gross diff. & Saved cost & Net diff. & Gross 95\% HAC & Net 95\% HAC", rows)


def selected_body(grids, selections, source):
    """Training and validation statistics at the width selected on the training period."""
    scenario = f"{source}_pool43"
    width = selections[scenario]["maximum_mean"]
    rows = []
    for period in ("training", "validation"):
        row = one(grids[period], scenario=scenario, width=width)
        rows.append([period.title(), str(int(row.months)), number(row.turnover_reduction_pct, 1),
                     number(row.gross_delta_bps), number(row.net_delta_bps-row.gross_delta_bps), number(row.net_delta_bps),
                     interval(row.gross_ci_low_bps, row.gross_ci_high_bps), interval(row.net_ci_low_bps, row.net_ci_high_bps)])
    header = r"Period & Months & Turnover red.\ (\%) & Gross diff. & Saved cost & Net diff. & Gross 95\% HAC & Net 95\% HAC"
    return table("lrrrrrcc", header, rows)


def original_body(estimates):
    rows = []
    for strategy, label in (("standard", "Standard factor momentum"), ("neutral", "Industry-neutral momentum"),
                            ("industry", "MG20 industry momentum"), ("standard_minus_neutral", "Standard minus neutral")):
        analysis = one(estimates, sample="analysis", strategy=strategy, model="mean")
        evaluation = one(estimates, sample="evaluation", strategy=strategy, model="mean")
        alpha = None if strategy == "standard_minus_neutral" else one(estimates, sample="evaluation", strategy=strategy, model="ff5")
        rows.append([label, number(analysis.estimate), number(evaluation.estimate), number(evaluation.hac_t),
                     number(alpha.estimate) if alpha is not None else "", number(alpha.hac_t) if alpha is not None else "", number(evaluation.mde_80, 1)])
    rows.extend([r"\midrule", r"\multicolumn{7}{l}{\textit{Alpha on the five factors and the other strategy, out of sample}} \\"])
    for left, right, label in (("industry", "standard", "MG20, with standard"), ("standard", "industry", "Standard, with MG20"),
                               ("industry", "neutral", "MG20, with neutral"), ("neutral", "industry", "Neutral, with MG20")):
        alpha = one(estimates, sample="evaluation", strategy=left, model=f"ff5_with_{right}")
        rows.append([label, "", "", "", number(alpha.estimate), number(alpha.hac_t), number(alpha.mde_80, 1)])
    return table("L{4.8cm}rrrrrr", " & " + " & ".join(stack(*part) if isinstance(part, tuple) else part for part in
                 [("Mean", "replic."), ("Mean", "OOS"), "$t$", ("FF5 alpha", "OOS"), "$t$", "MDE"]), rows, collapse=True).rstrip("\n")


def produce(root):
    grids = {period: pd.read_csv(f"results/buffer/{period}_grid.csv") for period in ("training", "validation")}
    selections = json.loads(Path("results/buffer/selected_width.json").read_text())
    bodies = {}
    for source in ("rebuilt", "archive"):
        for period in grids:
            marked = selections[f"{source}_pool43"]["maximum_mean"] if (source, period) == ("rebuilt", "training") else None
            bodies[f"t_grid_{source}_{period}"] = grid_body(grids[period], f"{source}_pool43", marked)
    bodies["t_train"] = bodies["t_grid_rebuilt_training"]
    bodies["t_valid_reb"] = selected_body(grids, selections, "rebuilt")
    bodies["t_oos_strategies"] = original_body(pd.read_csv("results/oos/original_estimates.csv"))
    settings = [("pool43", "43 factors (main)"), ("pool40", "40 factors"), ("pool37_neutral", "37 industry-neutral factors"),
                ("cost_5", "Cost 5 bp"), ("cost_30", "Cost 30 bp")]
    groups = []
    for source, title in (("rebuilt", "Rebuilt series"), ("archive", "Authors' archive")):
        rows = [r"\multicolumn{10}{l}{\textit{" + title + r"}} \\"]
        for setting, label in settings:
            scenario = f"{source}_{setting}"
            width = selections[scenario]["maximum_mean"]
            tr = one(grids["training"], scenario=scenario, width=width)
            va = one(grids["validation"], scenario=scenario, width=width)
            rows.append([label, str(width), number(tr.turnover_reduction_pct, 1), number(tr.gross_delta_bps), number(tr.net_delta_bps),
                         number(va.turnover_reduction_pct, 1), number(va.gross_delta_bps), number(va.net_delta_bps),
                         interval(va.gross_ci_low_bps, va.gross_ci_high_bps), interval(va.net_ci_low_bps, va.net_ci_high_bps)])
        groups.append(rows)
    header = "\n".join([r" & & \multicolumn{3}{c}{Training} & \multicolumn{3}{c}{Validation} & \multicolumn{2}{c}{Validation 95\% HAC} \\",
                        r"\cmidrule(lr){3-5}\cmidrule(lr){6-8}\cmidrule(lr){9-10}",
                        r"Setting & $k$ & Turn.\ red.\ (\%) & Gross & Net & Turn.\ red.\ (\%) & Gross & Net & Gross & Net \\"])
    bodies["t_robust"] = table("lrrrrrrrcc", header, grouped(groups))
    matched = pd.read_csv("results/buffer/matched_pools.csv")
    groups = []
    for pool, label in (("pool43", "P43"), ("pool40", "P40"), ("pool37_neutral", "P37I")):
        rows = []
        for source in ("rebuilt", "archive"):
            scenario = f"{source}_{pool}"
            selected_rows = matched.loc[matched.scenario.eq(scenario) & matched.period.eq("validation") & matched.selected_maximum_mean]
            aligned = one(selected_rows, availability="matched")
            native = one(selected_rows, availability="available")
            rows.append([label if source == "rebuilt" else "", source.title(), str(int(aligned.width)), number(aligned.turnover_reduction_pct, 1),
                         number(aligned.gross_delta_bps), number(aligned.net_delta_bps), number(native.net_delta_bps) + (f" ($k={int(native.width)}$)" if native.width != aligned.width else "")])
        groups.append(rows)
    bodies["t_matched"] = table("llrrrrr", r"Pool & Series & $k$ & Turnover red.\ (\%) & Gross diff. & Net diff. & Net diff., unmatched", grouped(groups))
    groups = []
    for pool, label in (("pool43", "P43"), ("pool40", "P40"), ("pool37_neutral", "P37I")):
        rows = []
        for availability in ("available", "matched"):
            for period in ("training", "validation"):
                frame = matched.loc[matched.scenario.isin([f"rebuilt_{pool}", f"archive_{pool}"]) & matched.availability.eq(availability) & matched.period.eq(period)]
                r = frame.loc[frame.scenario.eq(f"rebuilt_{pool}")].set_index("width")
                a = frame.loc[frame.scenario.eq(f"archive_{pool}")].set_index("width")
                gross = (r.gross_delta_bps-a.gross_delta_bps).abs().mean()
                net = (r.net_delta_bps-a.net_delta_bps).abs().mean()
                saved = ((r.net_delta_bps-r.gross_delta_bps)-(a.net_delta_bps-a.gross_delta_bps)).abs().mean()
                rows.append([label if not rows else "", "All months" if availability == "available" else "Matched", period.title(), number(gross), number(saved), number(net)])
        groups.append(rows)
    bodies["t_srcgap"] = table("lllrrr", "Pool & Sample & Period & Gross diff. & Saved cost & Net diff.", grouped(groups))
    choices = pd.read_csv("results/buffer/walk_forward_choices.csv")
    groups = []
    for source in ("rebuilt", "archive"):
        rows = []
        for cost in (5, 10, 30):
            for window in ("expanding", "rolling"):
                frame = choices.loc[choices.source.eq(source) & choices.pool.eq("pool43") & choices.window.eq(window)]
                chosen = frame.loc[frame.cost_bps.eq(cost)].set_index("year").width
                base = frame.loc[frame.cost_bps.eq(10)].set_index("year").width
                scenario = source+"_"+("pool43" if cost == 10 else f"cost_{cost}")
                rows.append([source.title()+", "+window, str(cost), str(selections[scenario]["maximum_mean"]) if window == "expanding" else "",
                             str(int(chosen.eq(base).sum())), number((chosen-base).abs().mean())])
        groups.append(rows)
    bodies["t_costsel"] = table("lrrrr", " & ".join(["Series, window", "Cost", stack("Width chosen", "on training"),
                                                  stack("Years same as", f"at 10 bp (of {len(base)})"), stack("Mean abs. gap", "from 10 bp")]), grouped(groups))
    smooth = pd.read_csv("results/buffer/smoothed_choice.csv")
    rows = []
    for source in ("rebuilt", "archive"):
        for rule in ("plain", "smooth"):
            row = one(smooth, source=source, pool="pool43", period="validation", cost_bps=10, rule=rule, include_baseline=True)
            selected_row = one(grids["validation"], scenario=f"{source}_pool43", width=row.width)
            rows.append([source.title(), rule.title(), str(int(row.width)), number(row.net_difference_bps), interval(selected_row.net_ci_low_bps, selected_row.net_ci_high_bps)])
    bodies["t_smooth"] = table("llrrc", r"Series & Rule & $k$ & Validation net diff. & Validation net 95\% HAC", rows)
    noise = pd.read_csv("results/buffer/noise_selection.csv")
    observed = pd.read_csv("results/buffer/noise_observed.csv")
    columns = [f"width_{width}_bps" for width in (3, 5, 7, 9, 11, 13)]
    noise["band_mean"] = noise[columns].mean(axis=1)
    observed["band_mean"] = observed[columns].mean(axis=1)
    groups = []
    for source, target in (("archive", "rebuilt"), ("rebuilt", "archive")):
        rows = []
        frame = noise.loc[noise.source.eq(source) & noise.method.eq("blocks")]
        actual = one(observed, source=target)
        with (root/'config/analysis_settings.toml').open('rb') as stream:
            months = tomli.load(stream)['months']
        transitions = months['training_end']//100-months['training_start']//100-11
        for column, label in (("width_5_bps", "Net gain, $k=5$"), ("width_9_bps", "Net gain, $k=9$"), ("band_mean", "Mean net gain, $k=3$ to 13"), ("changes", f"Changes of $k$ (of {transitions})")):
            values = frame[column]
            value = actual[column]
            lower, upper = values.quantile([.025, .975])
            percentile = (values.lt(value).sum()+.5*values.eq(value).sum())/len(values)
            probability = min(1, 2*min((1+values.le(value).sum())/(len(values)+1), (1+values.ge(value).sum())/(len(values)+1)))
            experiment = r"\shortstack[l]{" + source.title() + " plus noise:\\\\" + target + " observed}" if not rows else ""
            places = 0 if column == "changes" else 2
            rows.append([experiment, label, number(value, places), number(values.median(), places), interval(lower, upper, places), number(100*percentile, 1), number(probability, 3)])
        groups.append(rows)
    bodies["t_noise"] = table("llrrcrr", " & ".join(["Experiment", "Statistic", "Observed", stack("Median", "of draws"), stack("2.5th to 97.5th", "percentile"), "Percentile", stack("Two-sided", "prob.")]), grouped(groups))
    agreement = pd.read_csv("results/factor_agreement.csv")
    panels = {}
    for source in ("rebuilt", "archive"):
        panels[source] = pd.concat([pd.read_csv(f"work/{source}_{period}_panel.csv.gz") for period in ("training", "validation")], ignore_index=True)
    counts = {source: frame.groupby("factor").standard_return.count() for source, frame in panels.items()}
    rows = []
    for row in agreement.sort_values("factor").itertuples():
        rows.append([r"\texttt{"+row.factor.replace("_", r"\_")+"}", str(counts["rebuilt"].get(row.factor, 0)), str(counts["archive"].get(row.factor, 0)),
                     number(row.std_corr_full, 3), number(row.std_gap_bps, 1), "yes" if row.std_pass else "no", number(row.in_corr_full, 3), "yes" if row.in_pass else "no", "yes" if row.std_pass else "no"])
    header = "\n".join([r"Factor & Months rebuilt & Months archive & \multicolumn{3}{c}{Standard return} & \multicolumn{2}{c}{Industry-neutral} & P40 \\",
                        r"\cmidrule(lr){4-6}\cmidrule(lr){7-8}", r" & & & Corr. & Gap (bp) & Agrees & Corr. & Agrees & \\"])
    bodies["t_pool"] = table("lrrrrrrrc", header, rows, collapse=True)
    rows = []
    for source, frame in panels.items():
        for pool, label, field in (("pool43", "P43", "standard_return"), ("pool40", "P40", "standard_return"), ("pool37_neutral", "P37I", "industry_neutral_return")):
            subset = frame.loc[frame[pool]]
            names = sorted(subset.factor.unique())
            counts_by_month = subset.groupby("yyyymm")[field].count()
            rows.append([source.title(), label, str(len(names)), f"{counts_by_month.min()}--{counts_by_month.max()}"])
    bodies["t_cover"] = table("llrr", "Series & Pool & Factors in pool & Factors with a return in a month (min--max)", rows)
    all_factors = set(panels['rebuilt'].loc[panels['rebuilt'].pool43, 'factor'])
    agreed_factors = set(panels['rebuilt'].loc[panels['rebuilt'].pool40, 'factor'])
    policies = pd.read_csv("results/buffer/sharpe_choice.csv")
    groups = []
    for source in ("rebuilt", "archive"):
        rows = []
        for rule, label in (("net_mean", "Largest net difference"), ("sharpe", "Largest Sharpe difference")):
            row = one(policies, source=source, pool="pool43", cost_bps=10, period="validation", rule=rule)
            grid = one(grids["validation"], scenario=f"{source}_pool43", width=row.width)
            rows.append([source.title() if not rows else "", label, str(int(row.width)), number(grid.gross_delta_bps), number(row.net_difference_bps), number(row.sharpe_difference, 3), interval(row.sharpe_bootstrap_low, row.sharpe_bootstrap_high, 3)])
        groups.append(rows)
    bodies["t_sharpe"] = table("llrrrrc", r"Series & Rule & $k$ & Gross diff. & Net diff. & Sharpe diff. & Sharpe diff.\ 95\% bootstrap", grouped(groups))
    for period, frame in grids.items():
        for kind, metric, decimals in (("net", "net_delta_bps", 2), ("gross", "gross_delta_bps", 2), ("turn", "turnover_reduction_pct", 1)):
            rows = []
            scenarios = [f"{source}_{pool}" for pool in ("pool43", "pool40", "pool37_neutral") for source in ("rebuilt", "archive")]
            for width in sorted(frame.width.unique()):
                rows.append([str(width)] + [number(one(frame, scenario=scenario, width=width)[metric], decimals) for scenario in scenarios])
            names = {"pool43": "P43", "pool40": "P40", "pool37_neutral": "P37I"}
            labels = [("Reb " if scenario.startswith("rebuilt") else "Arc ") + names[scenario.split("_", 1)[1]] for scenario in scenarios]
            bodies[f"t_pools_{period}_{kind}"] = table("rrrrrrr", "$k$ & " + " & ".join(labels), rows)
    selected = selections["rebuilt_pool43"]["maximum_mean"]
    stats = pd.read_csv("results/oos/evaluation_statistics.csv")
    primary = stats.loc[stats.scenario.eq("primary") & stats.width.eq(selected)]
    rows = []
    for metric, label in (("net_bps", "Net difference"), ("gross_bps", "Gross difference"), ("cost_saved_bps", "Saved cost"), ("turnover_change_bps", "Turnover change")):
        row = one(primary, metric=metric)
        divisor = 10000 if metric == "turnover_change_bps" else 1
        decimals = 3 if divisor > 1 else 2
        rows.append([label, number(row["mean"]/divisor, decimals), interval(row.hac_low/divisor, row.hac_high/divisor, decimals),
                     interval(row.bootstrap_low/divisor, row.bootstrap_high/divisor, decimals), "--" if divisor > 1 else number(row.mde_80)])
    bodies["t_oos_main"] = table("lrcccr", r"Measure & Mean & 95\% HAC interval & 95\% bootstrap interval & \shortstack{Min.\ detectable\\effect}", rows)
    levels = pd.read_csv("results/oos/evaluation_levels.csv")
    rows = []
    for width, label in ((0, "Normal strategy"), (selected, "Buffer")):
        row = one(levels, scenario="primary", width=width)
        rows.append([label+f' ($k={width}$)', number(row.gross_bps), number(row.net_bps), number(row.gross_sharpe, 3), number(row.net_sharpe, 3), number(row.turnover, 3)])
    bodies["t_oos_levels"] = table("lrrrrr", "Strategy & Gross mean & Net mean & Gross Sharpe & Net Sharpe & One-way turnover", rows)
    original = pd.read_csv("results/oos/original_estimates.csv")
    groups = []
    for strategy, label in (("standard", "Cross-sectional"), ("time_series", "Time-series")):
        rows = []
        for sample, period in (("analysis", "Replication sample"), ("evaluation", "Out of sample")):
            mean = one(original, strategy=strategy, sample=sample, model="mean")
            alpha = one(original, strategy=strategy, sample=sample, model="ff6")
            sharpe = one(original, strategy=strategy, sample=sample, model="sharpe")
            rows.append([label if not rows else "", period, str(int(mean.months)), number(mean.estimate), number(mean.hac_t), number(sharpe.estimate, 3), number(alpha.estimate), number(alpha.hac_t)])
        groups.append(rows)
    bodies["t_oos_orig"] = table("llrrrrrr", r"Strategy & Period & Months & Mean & HAC $t$ & Sharpe & FF6 alpha & \shortstack{Alpha\\HAC $t$}", grouped(groups))
    rows = []
    for scenario, width, label in (("primary", selected, f"Selected width: {len(all_factors)} factors"), ("descriptive_widths", 5, "Narrower band"), ("descriptive_widths", 13, "Wider band"),
                                    ("descriptive_pool", selected, f"{len(agreed_factors)}-factor pool P40"), ("descriptive_lower_cost", selected, "Cost 5 basis points"),
                                    ("descriptive_higher_cost", selected, "Cost 30 basis points"), ("descriptive_daily_signals", selected, f"{len(all_factors)-2} factors (no French inputs)")):
        net = one(stats, scenario=scenario, width=width, metric="net_bps")
        gross = one(stats, scenario=scenario, width=width, metric="gross_bps")
        saved = one(stats, scenario=scenario, width=width, metric="cost_saved_bps")
        rows.append([label+f", $k={width}$", number(net["mean"]), number(gross["mean"]), number(saved["mean"]), interval(net.hac_low, net.hac_high)])
    bodies["t_oos_extra"] = table("lrrrc", r"Check & Net diff. & Gross diff. & Saved cost & Net 95\% HAC interval", rows)
    years = pd.read_csv("results/oos/evaluation_by_year.csv")
    monthly_evaluation = pd.read_csv('results/oos/evaluation_monthly.csv')
    rows=[]
    for row in years.itertuples():
        scope = monthly_evaluation.loc[monthly_evaluation.scenario.eq('primary') & (monthly_evaluation.yyyymm//100).eq(row.year)]
        means = scope.groupby('width').one_way_turnover.mean()
        rows.append([str(int(row.year)), str(int(row.months)), number(row.net_difference_bps), number(row.gross_difference_bps), number(row.saved_bps),number(100*(means[selected]/means[0]-1),1)])
    bodies["t_oos_year"] = table("rrrrrr", r"Year & Months & Net difference & Gross difference & Saved cost & Turnover change (\%)", rows)
    with (root/'config/analysis_settings.toml').open('rb') as stream:
        evaluation_months = tomli.load(stream)['months']
    evaluation_years = f"{evaluation_months['evaluation_start']//100}--{evaluation_months['evaluation_end']//100}"
    descriptive = pd.read_csv("results/oos/descriptive_grid_statistics.csv")
    rows = []
    for width in sorted(grids["validation"].width.unique()):
        va = one(grids["validation"], scenario="rebuilt_pool43", width=width)
        net = one(descriptive, scenario="pool43", cost_bps=10, width=width, metric="net_bps")
        gross = one(descriptive, scenario="pool43", cost_bps=10, width=width, metric="gross_bps")
        saved = one(descriptive, scenario="pool43", cost_bps=10, width=width, metric="cost_saved_bps")
        low_cost = one(descriptive, scenario="pool43", cost_bps=5, width=width, metric="net_bps")
        high_cost = one(descriptive, scenario="pool43", cost_bps=30, width=width, metric="net_bps")
        cells_ = [str(width), number(va.gross_delta_bps), number(va.net_delta_bps), number(gross["mean"]), number(saved["mean"]), number(net["mean"]),
                  interval(net.hac_low, net.hac_high) if width else "--", number(low_cost["mean"]), number(high_cost["mean"])]
        if width == selected:
            cells_ = [(r"\bfseries\boldmath " if "[" in value else r"\bfseries ") + value for value in cells_]
        rows.append(cells_)
    header = "\n".join([r" & \multicolumn{2}{c}{Validation} & \multicolumn{6}{c}{Out of sample, " + evaluation_years + r"} \\", r"\cmidrule(lr){2-3}\cmidrule(lr){4-9}",
                        r"$k$ & Gross & Net & Gross & Saved cost & Net & Net 95\% HAC & Net, 5 bp & Net, 30 bp \\"])
    bodies["t_oosgrid"] = table("rrrrrrcrr", header, rows)
    from .statistics import (mechanism_table, monthly_paths, noise_summary, profile_statistics,
                             policy_tables, profile_table, risk_tables, signal_table, subperiod_tables)
    monthly = monthly_paths()
    bodies.update(subperiod_tables(monthly))
    bodies.update(risk_tables(monthly))
    profile, spells, scatter = profile_statistics(root)
    profile.to_csv('results/paper_profile.csv', index=False)
    spells.to_csv('results/paper_spells.csv', index=False)
    scatter.to_csv('results/paper_scatter.csv', index=False)
    noise = noise_summary()
    noise.to_csv('results/paper_noise.csv', index=False)
    bodies['t_profile'] = profile_table(profile)
    bodies['t_mech'] = mechanism_table()
    bodies['t_snr'] = signal_table(monthly, noise)
    bodies.update(policy_tables(root, monthly, selections, grids))
    from .documentary import render
    bodies.update(render(root))
    return bodies


def run(root):
    from fmbuffer.compare.run import cells, table_schema
    bodies = produce(root)
    destination = Path("paper_build/tables")
    destination.mkdir(parents=True, exist_ok=True)
    ledger = []
    for name, body in bodies.items():
        (destination / f"{name}.tex").write_text(body)
        for index, value in enumerate(cells(body)):
            ledger.append(dict(object=name, position=index, value=value, schema=table_schema(body)))
    with Path("results/paper_cells.csv").open("w") as stream:
        writer = csv.DictWriter(stream, ["object", "position", "value", "schema"])
        writer.writeheader()
        writer.writerows(ledger)
    claims = []
    for row in pd.read_csv('results/archive_replication.csv').to_dict('records'):
        claims.append(dict(claim='archive_'+row['strategy']+'_mean_pct', value=row['mean_monthly_pct']))
    evaluation = pd.read_csv('results/oos/evaluation_monthly.csv')
    for (year, width), group in evaluation.loc[evaluation.scenario.eq('primary')].assign(year=lambda x: x.yyyymm//100).groupby(['year', 'width']):
        claims.append(dict(claim=f'evaluation_{year}_{width}_gross_mean', value=10000*group.gross_return.mean()))
    from .statistics import PERIODS, differences, monthly_paths
    from fmbuffer.buffer.common import NORMAL_95, block_indices, hac
    monthly = monthly_paths()
    for source in ('rebuilt','archive'):
        subperiod_saved=[]
        for period,first,last in PERIODS:
            for width,row in differences(monthly,source+'_pool43',first,last).iterrows():
                for metric in ('gross','saved','net'):
                    claims.append(dict(claim=f"subperiod_{source}_{first//100}_{width}_{metric}",value=row[metric]))
                if width==9:subperiod_saved.append(row['saved'])
        for metric,value in [('min',min(subperiod_saved)),('max',max(subperiod_saved))]:
            claims.append(dict(claim=f'subperiod_{source}_saved_{metric}',value=value))
    with (root/'config/analysis_settings.toml').open('rb') as stream:
        settings=tomli.load(stream)
    config=settings['estimation']
    scope=monthly.loc[monthly.scenario.eq('rebuilt_pool43') & monthly.yyyymm.between(settings['months']['validation_start'],settings['months']['validation_end'])]
    chosen=json.loads(Path('results/buffer/selected_width.json').read_text())['rebuilt_pool43']['maximum_mean']
    base=scope.loc[scope.width.eq(0)].set_index('yyyymm');buffered=scope.loc[scope.width.eq(chosen)].set_index('yyyymm')
    adaptive=pd.read_csv('results/buffer/walk_forward_monthly.csv')
    adaptive=adaptive.loc[adaptive.source.eq('rebuilt')&adaptive.pool.eq('pool43')&adaptive.cost_bps.eq(10)&adaptive.window.eq('rolling')&adaptive.switching.eq('additive')].set_index('yyyymm')
    if not adaptive.index.equals(base.index):raise ValueError('Adaptive comparison month keys differ')
    delta=adaptive.net_difference_bps-10000*(buffered.net_return-base.net_return)
    mean,se,_=hac(delta)
    for metric,value in [('mean',mean),('low',mean-NORMAL_95*se),('high',mean+NORMAL_95*se)]:
        claims.append(dict(claim='rolling_minus_selected_'+metric,value=value))
    samples=block_indices(len(base),config['bootstrap_draws'],config['block_length'],config['seed'])
    for metric,values in [('gross',10000*(buffered.gross_return-base.gross_return)),('net',10000*(buffered.net_return-base.net_return))]:
        for side,value in zip(('low','high'),np.quantile(values.to_numpy()[samples].mean(axis=1),[.025,.975])):
            claims.append(dict(claim=f'validation_{metric}_bootstrap_{side}',value=value))
    saving=base.one_way_turnover-buffered.one_way_turnover
    reduction=100*saving.to_numpy()[samples].mean(axis=1)/base.one_way_turnover.to_numpy()[samples].mean(axis=1)
    for side,value in zip(('low','high'),np.quantile(reduction,[.025,.975])):
        claims.append(dict(claim='validation_turnover_bootstrap_'+side,value=value))
    levels=pd.read_csv('results/oos/evaluation_levels.csv').query("scenario == 'primary'").set_index('width')
    claims.append(dict(claim='evaluation_turnover_reduction_pct',value=100*(1-levels.loc[chosen,'turnover']/levels.loc[0,'turnover'])))
    profile = pd.read_csv('results/paper_profile.csv')
    for (source,width),group in profile.groupby(['source','width']):
        for metric,value in [('band_mean',group.share_in_band_pct.mean()),('band_min',group.share_in_band_pct.min()),
                             ('band_max',group.share_in_band_pct.max()),('spell_mean',group.mean_spell.mean())]:
            claims.append(dict(claim=f'profile_{source}_{width}_{metric}',value=value))
    claims.append(dict(claim='band_uniform_pct',value=900/profile.factor.nunique()))
    scatter=pd.read_csv('results/paper_scatter.csv').query('width == 9')
    claims.extend([dict(claim='profile_disagreement_min', value=scatter.disagreement_pct.min()),
                   dict(claim='profile_disagreement_max', value=scatter.disagreement_pct.max())])
    from scipy.stats import spearmanr
    for field in ('archive_band_pct','return_noise_pct'):
        correlation,probability=spearmanr(scatter[field],scatter.disagreement_pct)
        claims.extend([dict(claim='profile_'+field+'_correlation',value=correlation),dict(claim='profile_'+field+'_probability',value=probability)])
    for row in pd.read_csv('results/factor_agreement.csv').to_dict('records'):
        for metric,value in row.items():
            if isinstance(value,(int,float)) and not isinstance(value,bool) and pd.notna(value):
                claims.append(dict(claim=f"factor_{row['factor']}_{metric}",value=value))
    for period in ("training", "validation"):
        for row in pd.read_csv(f"results/buffer/{period}_grid.csv").to_dict("records"):
            prefix = f"grid_{row['scenario']}_{period}_{row['width']}"
            for metric, value in row.items():
                if isinstance(value, (int, float)) and pd.notna(value):
                    claims.append(dict(claim=f"{prefix}_{metric}", value=value))
            claims.append(dict(claim=f"{prefix}_saved_bps", value=row["net_delta_bps"]-row["gross_delta_bps"]))
    for row in pd.read_csv("results/oos/evaluation_levels.csv").to_dict("records"):
        for metric, value in row.items():
            if isinstance(value, (int, float)) and pd.notna(value):
                claims.append(dict(claim=f"levels_{row['scenario']}_{row['width']}_{metric}", value=value))
    for row in pd.read_csv("results/oos/evaluation_by_year.csv").to_dict("records"):
        for metric, value in row.items():
            if isinstance(value, (int, float)) and pd.notna(value):
                claims.append(dict(claim=f"year_{int(row['year'])}_{metric}", value=value))
    selection = json.loads(Path("results/buffer/selected_width.json").read_text())
    for source in ("rebuilt", "archive"):
        scenario = f"{source}_pool43"
        width = selection[scenario]["maximum_mean"]
        for period in ("training", "validation"):
            row = one(pd.read_csv(f"results/buffer/{period}_grid.csv"), scenario=scenario, width=width)
            for metric in ("width", "months", "gross_delta_bps", "net_delta_bps", "turnover_reduction_pct", "gross_ci_low_bps", "gross_ci_high_bps", "net_ci_low_bps", "net_ci_high_bps"):
                claims.append(dict(claim=f"{source}_{period}_{metric}", value=row[metric]))
            claims.append(dict(claim=f"{source}_{period}_saved_bps", value=row.net_delta_bps-row.gross_delta_bps))
    frame = pd.read_csv("results/oos/evaluation_statistics.csv")
    frame = frame.loc[frame.scenario.eq("primary") & frame.width.eq(selection["rebuilt_pool43"]["maximum_mean"])]
    for row in frame.to_dict("records"):
        for metric in ("mean", "hac_se", "hac_t", "hac_low", "hac_high", "bootstrap_low", "bootstrap_high", "mde_80"):
            claims.append(dict(claim=f"evaluation_{row['metric']}_{metric}", value=row[metric]))
    original = pd.read_csv("results/oos/original_estimates.csv")
    for row in original.to_dict("records"):
        for metric in ("estimate", "hac_t", "hac_low", "hac_high", "mde_80", "months"):
            value = row.get(metric)
            if pd.notna(value):
                claims.append(dict(claim=f"{row['strategy']}_{row['sample']}_{row['model']}_{metric}", value=value))
    curve = pd.read_csv("results/replication_cells_archive.csv", dtype={"row": str})
    curve = curve.loc[curve.table.eq("Fig_2") & curve.variant.eq("chart")].set_index("row")
    for components in ("7", "10"):
        claims.append(dict(claim=f"figure2_rolling_t_{components}", value=curve.loc[components, "computed_value"]))
    for name, value in archive_comparison_values().items():
        claims.append(dict(claim=name, value=value))
    agreement = pd.read_csv("results/factor_agreement.csv")
    claims.extend([dict(claim="factor_count", value=len(agreement)),
                   dict(claim="factor_standard_pass_count", value=int(agreement.std_pass.sum())),
                   dict(claim="factor_industry_neutral_pass_count", value=int(agreement.in_pass.sum())),
                   dict(claim="profile_factor_count", value=profile.factor.nunique())])
    pd.DataFrame(claims).to_csv("results/paper_claims.csv", index=False)
    Path("paper_build/objects.json").write_text(json.dumps(dict(tables=sorted(bodies)), indent=2) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    run(parser.parse_args().root)


if __name__ == "__main__":
    main()
