"""生成基准数值结果，不导入绘图库或触发绘图副作用。"""
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, roc_curve
from .evaluation_legacy import _true_target_df, _melt_rank_percentile, _compute_hit_mrr

SPECS = [
    ('FC_Rank', 'Abs_FC', 'Thermal effect magnitude'),
    ('P_Rank', 'P_Val', 'Thermal statistical evidence (-log10 p)'),
    ('HitPPI_Rank', 'HitPPI_PageRank', 'Hit-PPI PageRank'),
    ('Degree_Rank', 'Degree_Normalized', 'Subnetwork degree'),
    ('TIDPC_Rank', 'TIDPC_Score', 'Thermal\u2013Interactome\u2013Disease Prior Consensus (TIDPC)'),
]

def auc(frame, score):
    y = frame.Is_True_Target.astype(int)
    values = pd.to_numeric(frame[score], errors='coerce')
    keep = np.isfinite(values)
    return float(roc_auc_score(y[keep], values[keep])) if y[keep].nunique() == 2 else float('nan')

def export_benchmark(candidates, directory, source):
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    frame = candidates.copy()
    specs = list(SPECS)
    if 'Thermal_Evidence_Basis' in frame:
        bases = set(frame.Thermal_Evidence_Basis.dropna())
        if len(bases) != 1:
            raise ValueError('Benchmark cannot mix thermal evidence definitions')
        if bases == {'adjusted'}:
            specs = [(rank, 'log10_adjp', 'Thermal adjusted P-value') if rank == 'P_Rank'
                     else (rank, score, label) for rank, score, label in specs]
    frame['True_Target'] = np.where(frame.Is_True_Target.eq(1), frame.Gene, '')
    frame.to_csv(directory/'Benchmark_Candidates_With_Consensus_Metrics.csv', index=False)
    targets = _true_target_df(frame)
    _melt_rank_percentile(targets, specs).to_csv(directory/'Benchmark_True_Target_Rank_Long.csv', index=False)
    _compute_hit_mrr(targets, specs).to_csv(directory/'Benchmark_Hit_MRR_Summary.csv', index=False)
    records, pooled, curves = [], [], []
    for drug, group in frame.groupby('Drug_ID', sort=False):
        if group.Is_True_Target.nunique() != 2:
            continue
        for rank, score, label in specs:
            records.append({'Drug_ID': drug, 'Compound': group.Compound.iloc[0], 'Source': source,
                            'Method': label, 'Rank_Column': rank, 'Score_Column': '-TIDPC_Rank' if rank=='TIDPC_Rank' else score,
                            'N_Positive': int(group.Is_True_Target.sum()), 'N_Negative': int((group.Is_True_Target == 0).sum()),
                            'ROC_AUC': auc(group.assign(_tidpc=-group[rank]), '_tidpc') if rank=='TIDPC_Rank' else auc(group, score)})
    for rank, score, label in specs:
        scored = frame.assign(_score=-frame[rank])
        value = auc(scored, '_score')
        pooled.append({'Group': source+' - benchmark metrics', 'Method': label, 'Rank_Column': rank,
                       'Score_Column': '-'+rank, 'Raw_Score_Column': score, 'Uses_Rank_Derived_Score': True,
                       'Cross_Compound_ROC_Basis': 'within_compound_rank',
                       'N_Positive': int(frame.Is_True_Target.sum()), 'N_Negative': int((frame.Is_True_Target == 0).sum()),
                       'ROC_AUC': value})
        if np.isfinite(value):
            fpr, tpr, _ = roc_curve(frame.Is_True_Target, -frame[rank])
            curves.extend({'Method': label, 'FPR': x, 'TPR': y} for x,y in zip(fpr,tpr))
    (directory/'Compound_ROC').mkdir(exist_ok=True)
    pd.DataFrame(records).to_csv(directory/'Compound_ROC/Compound_ROC_AUC_Summary.csv', index=False)
    pd.DataFrame(pooled).to_csv(directory/'Benchmark_AUC_Summary.csv', index=False)
    pd.DataFrame(curves).to_csv(directory/'Benchmark_ROC_Curve_Data.csv', index=False)
