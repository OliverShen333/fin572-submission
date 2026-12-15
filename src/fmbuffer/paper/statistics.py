"""Manuscript aggregates of continuously simulated portfolio paths."""
import numpy as np
import pandas as pd

from fmbuffer.buffer.common import hac
from .tables import grouped, interval, number, stack, table

PERIODS = (("1964--1969", 196408, 196912), ("1970s", 197001, 197912),
           ("1980s", 198001, 198912), ("1990s", 199001, 199912),
           ("2000s", 200001, 200912), ("2010s", 201001, 201912),
           ("2020--2021", 202001, 202112))


def monthly_paths():
    frame = pd.concat([pd.read_csv(f"results/buffer/{period}_monthly.csv") for period in ("training", "validation")])
    if frame.duplicated(["scenario", "yyyymm", "width"]).any():
        raise ValueError("Repeated manuscript strategy month")
    return frame


def differences(frame, scenario, start, end):
    scope = frame.loc[frame.scenario.eq(scenario) & frame.yyyymm.between(start, end)]
    base = scope.loc[scope.width.eq(0)].set_index("yyyymm")
    rows = []
    for width, group in scope.groupby("width", sort=True):
        group = group.set_index("yyyymm").sort_index()
        if not group.index.equals(base.index.sort_values()) or group.empty:
            raise ValueError("Unpaired manuscript period")
        gross = 10000*(group.gross_return-base.gross_return)
        net = 10000*(group.net_return-base.net_return)
        rows.append(dict(width=int(width), gross=gross.mean(), net=net.mean(), saved=(net-gross).mean()))
    return pd.DataFrame(rows).set_index("width")


def subperiod_tables(frame):
    bodies = {}
    widths = sorted(frame.width.unique())
    for source in ("rebuilt", "archive"):
        summaries = {period: differences(frame, f"{source}_pool43", first, last) for period, first, last in PERIODS}
        lines = [r"\begin{tabular}{l" + "r"*len(widths) + "}", r"\toprule", "Period & " + " & ".join(map(str, widths)) + r" \\"]
        for metric, title in (("gross", "A. Gross difference"), ("saved", "B. Saved cost"), ("net", "C. Net difference")):
            lines.extend([r"\midrule", r"\multicolumn{"+str(len(widths)+1)+r"}{l}{\textit{Panel "+title+r"}} \\"])
            for period, first, last in PERIODS:
                lines.append(period+" & "+" & ".join(number(summaries[period].loc[width, metric], 1) for width in widths)+r" \\")
        bodies[f"t_sub_P43_{source}"] = "\n".join([*lines, r"\bottomrule", r"\end{tabular}"])+"\n"
    return bodies


def risk_statistics(net, baseline, benchmark):
    if not net.index.equals(baseline.index) or not benchmark.index.equals(net.index) or benchmark.isna().any().any():
        raise ValueError("Risk regression months differ")
    if (1+net).le(0).any():
        raise ValueError("Nonpositive compounded wealth")
    wealth = np.r_[1., np.cumprod(1+net.to_numpy())]
    alpha, se, statistic = hac((net-baseline).to_numpy(), benchmark.to_numpy())
    return dict(volatility=100*np.sqrt(12)*net.std(ddof=1), sharpe=np.sqrt(12)*net.mean()/net.std(ddof=1),
                drawdown=100*np.max(1-wealth/np.maximum.accumulate(wealth)), alpha=10000*alpha, statistic=statistic)


def risk_tables(frame):
    benchmark = pd.read_csv("work/replication/external_factors.csv").set_index("yyyymm")[["mktrf", "smb", "hml", "rmw", "cma", "umd"]]
    groups = []
    for period, first, last in (("Validation", 200001, 202112), *PERIODS):
        rows = []
        scope = frame.loc[frame.scenario.eq("rebuilt_pool43") & frame.yyyymm.between(first, last)]
        base = scope.loc[scope.width.eq(0)].set_index("yyyymm").net_return.sort_index()
        for index, width in enumerate((0, 5, 9, 13)):
            net = scope.loc[scope.width.eq(width)].set_index("yyyymm").net_return.sort_index()
            result = risk_statistics(net, base, benchmark.reindex(net.index))
            rows.append([period if index == 0 else "", str(width), number(result['volatility'], 1), number(result['sharpe']),
                         number(result['drawdown'], 1), number(result['alpha'], 1), number(result['statistic']) if width else "--"])
        groups.append(rows)
    return {"t_risk_full_rebuilt": table("lrrrrrr", r"Period & $k$ & Volatility (\%) & Net Sharpe & Max.\ drawdown (\%) & Alpha (bp) & HAC $t$", grouped(groups))}


def profile_statistics(root):
    from fmbuffer.buffer.common import load, month, paths, setup, wide
    from fmbuffer.buffer.diagnostics import spells
    from fmbuffer.momentum.strategies import bands, scale_and_signal
    settings = setup(root)
    months = settings['months']
    raw = {source: wide(load(source, 'validation', months), 'pool43') for source in ('rebuilt', 'archive')}
    simulations, eligibility = {}, {}
    rows, spell_rows = [], []
    use = (raw['rebuilt'].index >= month(months['training_start'])) & (raw['rebuilt'].index <= month(months['validation_end']))
    for source, data in raw.items():
        simulations[source] = paths(data, [0, 5, 9, 13])
        scale, signal = scale_and_signal(data)
        eligibility[source] = bands(signal, scale, 0)[0].shift(1, fill_value=False).loc[use]
        baseline = simulations[source][0][2].shift(1, fill_value=0).loc[use]
        for width in (5, 9, 13):
            held = simulations[source][width][2].shift(1, fill_value=0).loc[use]
            band = simulations[source][width][3].shift(1, fill_value=False).loc[use]
            for factor in data:
                valid = eligibility[source][factor]
                active = band[factor]
                lengths = spells(active.to_numpy())
                rows.append(dict(source=source, width=width, factor=factor, eligible_months=int(valid.sum()),
                                 share_in_band_pct=100*active.sum()/max(1, valid.sum()), mean_spell=lengths.mean() if len(lengths) else 0,
                                 persistence_events=int((valid & held[factor].ne(baseline[factor])).sum()),
                                 flips_blocked=int((valid & held[factor].mul(baseline[factor]).eq(-1)).sum())))
                spell_rows.extend(dict(source=source, width=width, factor=factor, length=int(length)) for length in lengths)
    profile = pd.DataFrame(rows)
    scatter = []
    both = eligibility['rebuilt'] & eligibility['archive']
    for width in (5, 9, 13):
        sides = {source: simulations[source][width][2].shift(1, fill_value=0).loc[use] for source in raw}
        for factor in raw['rebuilt']:
            valid = both[factor]
            scatter.append(dict(width=width, factor=factor,
                                disagreement_pct=100*sides['rebuilt'][factor].loc[valid].ne(sides['archive'][factor].loc[valid]).mean(),
                                archive_band_pct=float(profile.loc[profile.source.eq('archive') & profile.width.eq(width) & profile.factor.eq(factor), 'share_in_band_pct'].iloc[0]),
                                return_noise_pct=100*(1-raw['rebuilt'][factor].corr(raw['archive'][factor]))))
    return profile, pd.DataFrame(spell_rows), pd.DataFrame(scatter)


def profile_table(profile):
    groups = []
    for width in (5, 9, 13):
        rows = []
        for source in ('rebuilt', 'archive'):
            data = profile.loc[profile.source.eq(source) & profile.width.eq(width)]
            share = data.share_in_band_pct
            rows.append([str(width) if source == 'rebuilt' else '', source.title(),
                         f'{number(share.mean(),1)} ({number(share.min(),1)}--{number(share.max(),1)})',
                         number(data.mean_spell.mean()), f'{data.persistence_events.sum():,}'.replace(',', '{,}'),
                         f'{data.flips_blocked.sum():,}'.replace(',', '{,}')])
        groups.append(rows)
    return table('llrrrr', r'$k$ & Series & Months in band (\%): mean (min--max) & Mean spell (months) & Persistence events & Flips blocked', grouped(groups))


def mechanism_table():
    frame = pd.read_csv('results/buffer/mechanism_decomposition.csv')
    rows = []
    for component, label in (('paired_availability', 'Rebuilt against archive, matched months'), ('payoff', 'Payoffs only'),
                             ('signal_scale', 'Volatility scales in the ranking only'), ('side', 'All sides only'),
                             ('median_side', 'Normal-strategy sides only'), ('buffer_side', 'Buffer sides only')):
        values = []
        for width in (5, 9, 13, 25):
            scope = frame.loc[frame.pool.eq('pool43') & frame.period.eq('analysis') & frame.component.eq(component) & frame.width.eq(width)]
            if len(scope) != 1:
                raise ValueError('Ambiguous mechanism cell')
            row = scope.iloc[0]
            values.extend([number(row.net_delta_correlation, 3), number(100*row.error_share, 1)])
        rows.append([label, *values])
    header = r'Swap, with archive sides and payoffs otherwise & '+ ' & '.join(r'\multicolumn{2}{c}{$k='+str(width)+'$}' for width in (5,9,13,25))+r' \\'+'\n & '+' & '.join(r'Corr. & Share (\%)' for _ in range(4))
    return table('lrrrrrrrr', header, rows)


def noise_summary():
    frames = [pd.read_csv(f'results/paper_noise_{shard}.csv') for shard in range(8)]
    frame = pd.concat(frames, ignore_index=True)
    if frame.duplicated(['stream', 'draw', 'width']).any():
        raise ValueError('Repeated noise experiment draw')
    grouped = frame.groupby('width').correlation
    result = grouped.agg(['mean', 'count'])
    result['low'] = grouped.quantile(.05)
    result['high'] = grouped.quantile(.95)
    return result.reset_index()


def signal_table(frame, noise):
    summaries = []
    for source in ('rebuilt', 'archive'):
        scope = frame.loc[frame.scenario.eq(source+'_pool43')]
        levels = scope.pivot(index='yyyymm', columns='width', values='net_return').sort_index()*10000
        summaries.append((levels, levels.sub(levels[0], axis=0)))
    rows = []
    for width in (1, 3, 5, 7, 9, 13, 19, 25):
        (levels_r, delta_r), (levels_a, delta_a) = summaries
        simulated = noise.loc[noise.width.eq(width), 'mean'].iloc[0]
        rows.append([str(width), number(levels_r[width].corr(levels_a[width]), 3),
                     number(delta_r[width].corr(delta_a[width]), 3), number(simulated, 3),
                     number(delta_a[width].std(ddof=1), 1), number((delta_r[width]-delta_a[width]).std(ddof=1), 1)])
    return table('rrrrrr', r'$k$ & Level corr. & Difference corr. & Simulated corr. & Spread of difference & Spread of gap', rows)


def policy_tables(root, frame, selections, grids):
    from fmbuffer.buffer.common import load, month, setup, wide
    from fmbuffer.buffer.policies import SMOOTHING, annual_indices, pick, portfolio_arrays, walk_forward
    settings=setup(root);months=settings['months'];config=settings['estimation'];widths=config['widths']
    validation=pd.read_csv('results/buffer/walk_forward.csv')
    choices=pd.read_csv('results/buffer/walk_forward_choices.csv')
    smoothed=pd.read_csv('results/buffer/smoothed_choice.csv')
    body_rows=[];training_rows=[];smooth_rows=[];validation_constants=[];training_constants=[]
    for source in ('rebuilt','archive'):
        selected=selections[source+'_pool43']['maximum_mean']
        data=wide(load(source,'validation',months),'pool43')
        gross,turn,weights=portfolio_arrays(data,config)
        training_months=dict(months,validation_start=197501,validation_end=months['training_end'])
        statistics,training_choices,_=walk_forward(data.index,gross,turn,weights,training_months,dict(config,costs=[10]),1)
        training=pd.DataFrame(statistics);training_choice=pd.DataFrame(training_choices)
        for window,label in (('expanding','Expanding'),('rolling','Rolling, 120 months')):
            scope=validation.loc[validation.source.eq(source)&validation.pool.eq('pool43')&validation.cost_bps.eq(10)&validation.switching.eq('additive')&validation.window.eq(window)]
            schedule=choices.loc[choices.source.eq(source)&choices.pool.eq('pool43')&choices.cost_bps.eq(10)&choices.window.eq(window)].sort_values('year').width
            net=scope.loc[scope.metric.eq('net_bps')].iloc[0];gross_stat=scope.loc[scope.metric.eq('gross_bps')].iloc[0]
            body_rows.append(['Validation' if not body_rows else '',source.title(),label,f'{schedule.min()}--{schedule.max()}',
                              f'{int(schedule.diff().iloc[1:].ne(0).sum())} of {len(schedule)-1}',number(gross_stat['mean']),number(net['mean']),interval(net.hac_low,net.hac_high)])
        row=grids['validation'].loc[grids['validation'].scenario.eq(source+'_pool43')&grids['validation'].width.eq(selected)].iloc[0]
        validation_constants.append(['',source.title(),f'specified $k={selected}$ (selected width)',str(selected),'0',number(row.gross_delta_bps),number(row.net_delta_bps),interval(row.net_ci_low_bps,row.net_ci_high_bps)])
        scope=training.loc[training.cost_bps.eq(10)&training.switching.eq('additive')&training.window.eq('expanding')]
        schedule=training_choice.loc[training_choice.window.eq('expanding')].sort_values('year').width
        net=scope.loc[scope.metric.eq('net_bps')].iloc[0];gross_stat=scope.loc[scope.metric.eq('gross_bps')].iloc[0]
        training_rows.append(['Training, 1975--1999' if not training_rows else '',source.title(),'Expanding, 10-year burn-in',f'{schedule.min()}--{schedule.max()}',
                              f'{int(schedule.diff().iloc[1:].ne(0).sum())} of {len(schedule)-1}',number(gross_stat['mean']),number(net['mean']),interval(net.hac_low,net.hac_high)])
        scope=frame.loc[frame.scenario.eq(source+'_pool43')&frame.yyyymm.between(197501,months['training_end'])]
        base=scope.loc[scope.width.eq(0)].set_index('yyyymm');chosen=scope.loc[scope.width.eq(selected)].set_index('yyyymm')
        gd=10000*(chosen.gross_return-base.gross_return);nd=10000*(chosen.net_return-base.net_return)
        from fmbuffer.buffer.common import NORMAL_95
        mean,se,_=hac(nd)
        training_constants.append(['',source.title(),f'specified $k={selected}$',str(selected),'0',number(gd.mean()),number(mean),interval(mean-NORMAL_95*se,mean+NORMAL_95*se)])
        net_values=gross-10*turn
        for rule,label in (('plain','Plain maximum'),('smooth','Neighbor-smoothed')):
            counts=[]
            for start,end in ((197501,months['training_end']),(months['validation_start'],months['validation_end'])):
                mask=(data.index>=month(start))&(data.index<=month(end));schedule=[]
                for year,history,apply in annual_indices(data.index,month(months['training_start']),mask,None):
                    means=(net_values[history]-net_values[history,0][:,None]).mean(axis=0)
                    schedule.append(widths[pick(means,SMOOTHING[rule],True)])
                counts.append(f'{int(np.count_nonzero(np.diff(schedule)))} of {len(schedule)-1}')
            row=smoothed.loc[smoothed.source.eq(source)&smoothed.pool.eq('pool43')&smoothed.period.eq('validation')&smoothed.cost_bps.eq(10)&smoothed.rule.eq(rule)&smoothed.include_baseline].iloc[0]
            stat=grids['validation'].loc[grids['validation'].scenario.eq(source+'_pool43')&grids['validation'].width.eq(row.width)].iloc[0]
            smooth_rows.append([source.title() if rule=='plain' else '',label,str(int(row.width)),number(row.net_difference_bps),interval(stat.net_ci_low_bps,stat.net_ci_high_bps),*counts])
    return dict(t_wf=table('llllrrcc',r'Period & Series & Choice of $k$ & Range of $k$ & Changes & Gross diff. & Net diff. & Net 95\% HAC',grouped([body_rows+validation_constants,training_rows+training_constants])),
                t_smooth=table('llrrcrr',' & '.join(['Series','Rule','$k$',stack('Validation','net diff.'),stack('Validation net','95\\% HAC'),stack('Changes,','training'),stack('Changes,','validation')]),grouped([smooth_rows[:2],smooth_rows[2:]])))
