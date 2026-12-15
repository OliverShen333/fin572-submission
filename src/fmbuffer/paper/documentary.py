"""Render manuscript descriptions with computed comparison and factor cells."""
import re

import pandas as pd

from .tables import archive_comparison_values, number, one

RESULT = re.compile(r'\\PaperResult\{([^}]+)\}')


def render(root):
    values = {}
    for row in pd.read_csv('results/factor_agreement.csv').to_dict('records'):
        for metric in ('std_corr_full','in_corr_full'):
            values[f"factor_{row['factor']}_{metric}"] = number(row[metric],3)
    summary=pd.read_csv('results/replication_summary_archive.csv')
    for row in summary.to_dict('records'):
        values[f"count_{row['table']}_matches"] = str(int(row['class_p_within_tolerance']))
        values[f"count_{row['table']}_cells"] = str(int(row['cells']))
    values.update({name: str(int(value)) for name, value in archive_comparison_values().items() if value.is_integer()})
    values['core_comparisons'] = str(int(one(summary,table='core_tables').class_p_within_tolerance))
    curve=pd.read_csv('results/replication_cells_archive.csv',dtype={'row':str})
    curve=curve.loc[curve.table.eq('Fig_2')&curve.variant.eq('chart')].set_index('row')
    for components in ('7','10'):
        values[f'figure2_rolling_t_{components}']=f"{float(curve.loc[components,'computed_value']):.2f}"
    means=pd.read_csv('results/archive_replication.csv')
    spanning=pd.read_csv('results/archive_spanning.csv')
    for index,strategy in enumerate(('standard_fm','neutral_fm','industry_momentum')):
        row=one(means,strategy=strategy)
        values[f'archive_row_{index}_estimate']=number(row.mean_monthly_pct,3)
        values[f'archive_row_{index}_statistic']=number(row.t_hac6)
    specifications=(('standard_fm','none'),('neutral_fm','none'),('industry_momentum','none'),
                    ('industry_momentum','standard_fm'),('industry_momentum','neutral_fm'),
                    ('standard_fm','industry_momentum'),('neutral_fm','industry_momentum'))
    for index,(strategy,added) in enumerate(specifications,3):
        row=one(spanning,dependent_strategy=strategy,benchmark='FF5',added_strategy=added)
        values[f'archive_row_{index}_estimate']=number(row.alpha_monthly_pct,3)
        values[f'archive_row_{index}_statistic']=number(row.t_hac6)
    bodies={}
    for path in sorted((root/'paper/templates').glob('*.tex')):
        def substitute(match):
            if match.group(1) not in values:raise ValueError('Missing documentary table result: '+match.group(1))
            return values[match.group(1)]
        bodies[path.stem]=RESULT.sub(substitute,path.read_text()).rstrip('\n')
    return bodies
