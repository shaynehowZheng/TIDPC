# Migrated from the publication runner; numerical behavior is regression-tested.
import numpy as np
import pandas as pd

def incremental_evidence_scores(frame):
    """Score one fixed compound pool; input PageRank columns are already log-scaled.

    Direct disease evidence is the native positive association score (zero for
    missing edges), min-max normalized without a PageRank/log transformation.
    Labels are neither required nor consulted. Constant components remain neutral.
    """
    required = ['P_Val', 'HitPPI_PageRank', 'DiseaseWeighted_PageRank',
                'Disease_Association_Score']
    missing = set(required) - set(frame.columns)
    if missing:
        raise ValueError(f'Missing evidence components: {sorted(missing)}')
    if 'Drug_ID' in frame and frame.Drug_ID.nunique() != 1:
        raise ValueError('Normalize one compound at a time')
    out = frame.copy()
    for name in required:
        values = pd.to_numeric(out[name], errors='coerce')
        if not np.isfinite(values).all() or (values < 0).any():
            raise ValueError(f'Invalid component: {name}')
    thermal = _minmax_normalize_higher_better(out.P_Val)
    ppi = _minmax_normalize_higher_better(out.HitPPI_PageRank)
    disease = _minmax_normalize_higher_better(out.Disease_Association_Score)
    network = _minmax_normalize_higher_better(out.DiseaseWeighted_PageRank)
    out['Thermal_Normalized'] = thermal
    out['PPI_Normalized'] = ppi
    out['Direct_Disease_Normalized'] = disease
    out['Thermal_Only_Score'] = thermal
    out['Thermal_PPI_Score'] = (thermal + ppi) / 2
    out['Thermal_Disease_Score'] = (thermal + disease) / 2
    out['TIDPC_Recomputed_Score'] = (thermal + network) / 2
    return out

def _minmax_normalize_higher_better(values):
    """Min-max normalize a numeric vector to [0, 1] within one compound.

    Higher raw values remain better. Missing/non-finite values are assigned 0.
    If all valid values are identical, every valid value receives 0.5 so the
    metric is neutral rather than artificially favoring or penalizing all nodes."""
    s = pd.to_numeric(values, errors='coerce').replace([np.inf, -np.inf], np.nan)
    out = pd.Series(0.0, index=s.index, dtype=float)
    valid = s.notna()
    if not valid.any():
        return out
    vmin = float(s.loc[valid].min())
    vmax = float(s.loc[valid].max())
    if np.isfinite(vmin) and np.isfinite(vmax) and vmax > vmin:
        out.loc[valid] = (s.loc[valid] - vmin) / (vmax - vmin)
    else:
        out.loc[valid] = 0.5
    return out.clip(lower=0.0, upper=1.0)

def add_tidpc_consensus_rank_for_drug(df_res, mode='borda_rank', thermal_basis='raw'):
    """Add the publication-facing TIDPC consensus rank.

    Supported modes:
      - borda_rank: original Borda/rank-sum consensus, TIDPC_RankSum =
        P_Rank + DWPR_Rank. Lower RankSum is better.
      - normalized_mean: normalize the selected thermal evidence and DiseaseWeighted_PageRank to [0, 1]
        within the compound, average the normalized scores, and rank by the
        average score. Higher normalized mean is better.

    Ranks use competition ranking (method="min"): if three proteins occupy
    positions 6/7/8, all receive rank 6."""
    if df_res is None or df_res.empty:
        return pd.DataFrame() if df_res is None else df_res
    df_res = df_res.copy()
    if thermal_basis not in {'raw', 'adjusted'}:
        raise ValueError('thermal_basis must be raw or adjusted')
    thermal_column = 'log10_adjp' if thermal_basis == 'adjusted' else 'P_Val'
    if thermal_basis == 'adjusted':
        if thermal_column not in df_res:
            raise ValueError('Adjusted-P ranking requires log10_adjp')
        values = pd.to_numeric(df_res[thermal_column], errors='coerce')
        if not np.isfinite(values).all() or (values < 0).any():
            raise ValueError('log10_adjp must be finite and nonnegative')
        if 'Drug_ID' in df_res and df_res.Drug_ID.nunique() != 1:
            raise ValueError('Rank one compound at a time')
        df_res['P_Rank'] = values.rank(ascending=False, method='min')
    df_res['Thermal_Evidence_Basis'] = thermal_basis
    mode = str(mode or 'borda_rank').strip().lower()
    if mode in {'rank_sum', 'borda', 'borda-rank'}:
        mode = 'borda_rank'
    if mode in {'normalized_average', 'normalized-mean', 'norm_mean', 'mean_normalized'}:
        mode = 'normalized_mean'
    if mode not in {'borda_rank', 'normalized_mean'}:
        raise ValueError(f"Unsupported TIDPC consensus mode: {mode}")

    rank_cols = [c for c in ['P_Rank', 'DWPR_Rank'] if c in df_res.columns]
    score_cols = [c for c in [thermal_column, 'DiseaseWeighted_PageRank'] if c in df_res.columns]

    if len(rank_cols) >= 2:
        # Keep the Borda rank-sum column for audit, even when using normalized_mean.
        df_res['TIDPC_RankSum'] = df_res[rank_cols].apply(pd.to_numeric, errors='coerce').sum(axis=1)

    if len(score_cols) >= 2:
        df_res['TIDPC_P_Norm'] = _minmax_normalize_higher_better(df_res[thermal_column])
        df_res['TIDPC_DWPR_Norm'] = _minmax_normalize_higher_better(df_res['DiseaseWeighted_PageRank'])
        df_res['TIDPC_NormalizedMean'] = df_res[['TIDPC_P_Norm', 'TIDPC_DWPR_Norm']].mean(axis=1)

    if mode == 'normalized_mean' and 'TIDPC_NormalizedMean' in df_res.columns:
        df_res['TIDPC_Rank'] = df_res['TIDPC_NormalizedMean'].rank(ascending=False, method='min')
        df_res['TIDPC_Score'] = pd.to_numeric(df_res['TIDPC_NormalizedMean'], errors='coerce')
        df_res['TIDPC_Component_Ranks'] = f'minmax({thermal_column}) + minmax(DiseaseWeighted_PageRank)'
        df_res['TIDPC_Method'] = 'normalized_mean'
    elif len(rank_cols) >= 2 and 'TIDPC_RankSum' in df_res.columns:
        df_res['TIDPC_Rank'] = df_res['TIDPC_RankSum'].rank(ascending=True, method='min')
        df_res['TIDPC_Score'] = -pd.to_numeric(df_res['TIDPC_Rank'], errors='coerce')
        df_res['TIDPC_Component_Ranks'] = ' + '.join(rank_cols)
        df_res['TIDPC_Method'] = 'borda_rank'

    # Rank change relative to thermal evidence: positive means improvement, negative means decline. P_Rank=20 and TIDPC_Rank=5 gives +15.
    if {'P_Rank', 'TIDPC_Rank'}.issubset(df_res.columns):
        df_res['TIDPC_Rank_Change_From_P'] = (
            pd.to_numeric(df_res['P_Rank'], errors='coerce')
            - pd.to_numeric(df_res['TIDPC_Rank'], errors='coerce')
        )
    return df_res
