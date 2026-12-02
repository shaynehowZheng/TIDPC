"""Reviewed compound context and reproducible random-disease percentiles."""
import json
from pathlib import Path

import numpy as np
import pandas as pd

REVIEW_PATH = Path(__file__).resolve().parents[1] / 'paper/compound_context_review.json'
S6_NOTE = ('Context references were retrieved retrospectively for all compounds in Table S2. '
           'Categories describe evidence in the cited sources, not an exhaustive regulatory audit. '
           'Reported_Indications distinguishes approved indications from clinical and preclinical '
           'research uses. Assigned contexts are unchanged. Clinical-stage denotes documented '
           'human investigation, not necessarily active development or proven benefit.')
PERCENTILE_NOTE = ('Random percentiles are 100*count(random AUC <= assigned AUC)/N_Valid for the '
                   'assigned-disease AUC relative to random assignments within each compound and method. '
                   'Absolute AUC differences <=1e-12 are ties and count in full. All ties yield 100, including when all AUCs equal 1. '
                   'Below_50 uses a strict <50 cutoff. These compound-level summaries appear only '
                   'on True Disease rows. They are descriptive percentiles, not P values. '
                   'Assigned disease context and supporting references are in Table S2.')


def add_context_review(frame):
    spec = json.loads(REVIEW_PATH.read_text(encoding='utf-8'))
    lookup = pd.DataFrame(spec['records'], columns=spec['columns']).set_index('Compound')
    result = frame.copy()
    for col in lookup.columns:
        result[col] = result['Compound'].map(lookup[col])
    result['Context_Review_Status'] = result['Context_Review_Status'].fillna('Not reviewed')
    result['Context_Review_Date'] = result['Compound'].map(spec.get('review_dates', {name: spec['review_date'] for name in lookup.index}))
    return result


def random_percentiles(tasks):
    rows = []
    for drug, group in tasks.groupby('Drug_ID', sort=True):
        assigned = group.loc[group.Condition.eq('True Disease')]
        if len(assigned) != 1:
            raise ValueError(f'Expected exactly one assigned context for {drug}')
        a = assigned.iloc[0]
        random = group.loc[group.Condition.eq('Random Disease')]
        record = {'Drug_ID': drug, 'Compound': a.Compound}
        if 'Dataset' in tasks:
            record['Dataset'] = a.Dataset
        elif 'Source' in tasks:
            record['Dataset'] = str(a.Source).replace('Public PISA ', '').capitalize()
        for method in ('DWPR', 'TIDPC'):
            values = pd.to_numeric(random[f'{method}_ROC_AUC'], errors='coerce').to_numpy(float)
            values = values[np.isfinite(values)]
            score = float(a[f'{method}_ROC_AUC'])
            if not len(values) or not np.isfinite(score):
                raise ValueError(f'Missing AUCs: {drug} {method}')
            tied = np.isclose(values, score, rtol=0, atol=1e-12)
            lower = (values < score) & ~tied
            pct = 100 * (lower.sum() + tied.sum()) / len(values)
            record.update({f'{method}_N_Random_Valid': int(len(values)),
                           f'{method}_N_Random_Lower': int(lower.sum()),
                           f'{method}_N_Random_Tied': int(tied.sum()),
                           f'{method}_Random_Percentile': float(pct),
                           f'{method}_Below_50': bool(pct < 50)})
        rows.append(record)
    return pd.DataFrame(rows)


def add_random_percentiles(tasks):
    summary = random_percentiles(tasks).set_index('Drug_ID')
    result = tasks.copy()
    for col in summary.columns:
        if not (col.endswith('_Random_Percentile') or col.endswith('_Below_50')):
            continue
        result[col] = result['Drug_ID'].map(summary[col]).where(result.Condition.eq('True Disease'))
    return result
