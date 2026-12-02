import numpy as np
import pandas as pd
import math
import re

TIDPC_LABEL = '热稳定性、互作网络与疾病先验共识 (TIDPC)'

FC_LABEL = 'Thermal effect magnitude'

P_LABEL = 'Thermal statistical evidence (-log10 p)'

HITPPI_LABEL = 'Hit-PPI PageRank'

DEGREE_LABEL = 'Subnetwork degree'

DWPR_LABEL = 'Disease-weighted PageRank (DWPR)'

BENCHMARK_SHORT_METHOD_LABELS = {
    FC_LABEL: 'Effect',
    P_LABEL: 'p-value',
    HITPPI_LABEL: 'Hit-PPI',
    DEGREE_LABEL: 'Degree',
    DWPR_LABEL: 'DWPR',
    TIDPC_LABEL: 'TIDPC',
}

def _short_benchmark_method_label(label):
    return BENCHMARK_SHORT_METHOD_LABELS.get(str(label), str(label))

def _true_target_df(candidate_df):
    if candidate_df is None or candidate_df.empty or 'Is_True_Target' not in candidate_df.columns:
        return pd.DataFrame()
    target_flag = pd.to_numeric(candidate_df['Is_True_Target'], errors='coerce').fillna(0).astype(int)
    out = candidate_df.loc[target_flag.eq(1)].copy()
    if 'Is_True_Target' in out.columns:
        out['Is_True_Target'] = 1
    if out.empty:
        return out
    out['Total_Candidates'] = pd.to_numeric(out.get('Total_Candidates', np.nan), errors='coerce')
    if 'True_Target' not in out.columns:
        out['True_Target'] = out['Gene'] if 'Gene' in out.columns else ''
    if 'Benchmark_ID' not in out.columns:
        drug_col = 'Drug_ID' if 'Drug_ID' in out.columns else None
        if drug_col and 'True_Target' in out.columns:
            out['Benchmark_ID'] = out[drug_col].astype(str) + '::' + out['True_Target'].astype(str)
        else:
            out['Benchmark_ID'] = out.index.astype(str)
    return out

def _rank_percentile(rank, total):
    rank = pd.to_numeric(rank, errors='coerce')
    total = pd.to_numeric(total, errors='coerce')
    pct = pd.Series(np.nan, index=rank.index, dtype=float)
    valid_single = rank.notna() & total.notna() & (total <= 1) & (rank > 0)
    pct.loc[valid_single] = 0.0
    valid_multi = rank.notna() & total.notna() & (total > 1) & (rank > 0)
    pct.loc[valid_multi] = (rank.loc[valid_multi] - 1.0) / (total.loc[valid_multi] - 1.0) * 100.0
    return pct.clip(lower=0.0, upper=100.0)

def _melt_rank_percentile(true_df, method_specs):
    if true_df is None or true_df.empty:
        return pd.DataFrame()
    rows = []
    for rank_col, _score_col, label in method_specs:
        if rank_col not in true_df.columns:
            continue
        tmp = true_df[['Benchmark_ID', 'Drug_ID', 'Compound', 'Source', 'True_Target', 'Total_Candidates', rank_col]].copy()
        tmp = tmp.rename(columns={rank_col: 'Rank'})
        tmp['Method'] = label
        tmp['Rank'] = pd.to_numeric(tmp['Rank'], errors='coerce')
        tmp['Total_Candidates'] = pd.to_numeric(tmp['Total_Candidates'], errors='coerce')
        tmp['Rank_Percentile'] = _rank_percentile(tmp['Rank'], tmp['Total_Candidates'])
        rows.append(tmp)
    if not rows:
        return pd.DataFrame()
    out = pd.concat(rows, ignore_index=True)
    out = out.replace([np.inf, -np.inf], np.nan).dropna(subset=['Rank', 'Rank_Percentile'])
    return out

def _compute_hit_mrr(true_df, method_specs):
    rows = []
    for rank_col, _score_col, label in method_specs:
        if rank_col not in true_df.columns:
            continue
        rank = pd.to_numeric(true_df[rank_col], errors='coerce')
        total = pd.to_numeric(true_df['Total_Candidates'], errors='coerce')
        pct = _rank_percentile(rank, total)
        valid = rank.notna() & total.notna() & (rank > 0) & (total > 0)
        if not valid.any():
            continue

        tmp = true_df.loc[valid, ['Drug_ID', 'True_Target']].copy()
        tmp['_Rank'] = rank.loc[valid].astype(float).values
        tmp['_Top10'] = tmp['_Rank'] <= 10.0
        # 化合物级前 10 名指标的分母为至少有一个已命中注释靶点或脱靶点、且本方法排名有效的化合物集合。
        compound_hit = tmp.groupby('Drug_ID')['_Top10'].agg(['any', 'all', 'count']).reset_index()
        n_compounds = int(compound_hit.shape[0])
        n_top10_any = int(compound_hit['any'].sum()) if n_compounds else 0
        n_top10_all = int(compound_hit['all'].sum()) if n_compounds else 0

        rows.append({
            'Method': label,
            'N_Target_Pairs': int(valid.sum()),
            'N_Compounds': n_compounds,
            'Hit@5%': float((pct[valid] <= 5.0).mean()),
            'Hit@10%': float((pct[valid] <= 10.0).mean()),
            'MRR': float((1.0 / rank[valid]).mean()),
            'Top10_Hit_AtLeastOne_Target_Count': n_top10_any,
            'Top10_Hit_All_Targets_Count': n_top10_all,
            'Top10_Hit_AtLeastOne_Target': float(n_top10_any / n_compounds) if n_compounds else np.nan,
            'Top10_Hit_All_Targets': float(n_top10_all / n_compounds) if n_compounds else np.nan,
            'Median_Rank_Percentile': float(pct[valid].median()),
        })
    return pd.DataFrame(rows)

def compute_compound_level_topk_recovery(
    candidate_df,
    method_specs,
    benchmark_group,
    known_target_df=None,
    k_values=(5, 10, 15, 20),
):
    """计算化合物级召回率，不重新定义排序方法。"""
    columns = [
        'Benchmark_Group', 'Method', 'K', 'Valid_Compound_Count',
        'At_Least_One_Hit_Compound_Count', 'At_Least_One_Hit_Percent',
        'All_Targets_Hit_Compound_Count', 'All_Targets_Hit_Percent',
    ]
    if candidate_df is None or candidate_df.empty or not method_specs:
        return pd.DataFrame(columns=columns)

    if known_target_df is None:
        known = _true_target_df(candidate_df)
    else:
        known = known_target_df.copy()
        if 'Is_True_Target' in known.columns:
            known_flag = pd.to_numeric(known['Is_True_Target'], errors='coerce').fillna(0).astype(int)
            known = known.loc[known_flag.eq(1)].copy()

    target_col = 'True_Target' if 'True_Target' in known.columns else ('Gene' if 'Gene' in known.columns else None)
    if known.empty or target_col is None or 'Drug_ID' not in known.columns:
        return pd.DataFrame(columns=columns)

    if 'Source' not in known.columns:
        known['Source'] = ''
    known['True_Target'] = known[target_col]
    known['Drug_ID'] = known['Drug_ID'].astype(str)
    known['Source'] = known['Source'].fillna('').astype(str)
    known['True_Target'] = known['True_Target'].fillna('').astype(str)
    known = known.loc[known['Drug_ID'].str.len().gt(0) & known['True_Target'].str.len().gt(0)].copy()
    pair_keys = ['Source', 'Drug_ID', 'True_Target']
    known = known.drop_duplicates(subset=pair_keys)
    if known.empty:
        return pd.DataFrame(columns=columns)

    ranked = candidate_df.copy()
    if 'Is_True_Target' not in ranked.columns or 'Drug_ID' not in ranked.columns:
        return pd.DataFrame(columns=columns)
    ranked_flag = pd.to_numeric(ranked['Is_True_Target'], errors='coerce').fillna(0).astype(int)
    ranked = ranked.loc[ranked_flag.eq(1)].copy()
    ranked_target_col = 'True_Target' if 'True_Target' in ranked.columns else ('Gene' if 'Gene' in ranked.columns else None)
    if ranked_target_col is None:
        return pd.DataFrame(columns=columns)
    if 'Source' not in ranked.columns:
        ranked['Source'] = ''
    ranked['True_Target'] = ranked[ranked_target_col]
    ranked['Drug_ID'] = ranked['Drug_ID'].astype(str)
    ranked['Source'] = ranked['Source'].fillna('').astype(str)
    ranked['True_Target'] = ranked['True_Target'].fillna('').astype(str)

    rank_cols = [rank_col for rank_col, _score_col, _label in method_specs if rank_col in ranked.columns]
    if not rank_cols:
        return pd.DataFrame(columns=columns)
    for rank_col in rank_cols:
        ranked[rank_col] = pd.to_numeric(ranked[rank_col], errors='coerce').replace([np.inf, -np.inf], np.nan)
    # 每个化合物与靶点组合保留一行；重复导出不一致时取有效最优排名，重复记录不增加分母。
    ranked_pairs = ranked[pair_keys + rank_cols].groupby(pair_keys, as_index=False, dropna=False)[rank_cols].min()
    pairs = known[pair_keys].merge(ranked_pairs, on=pair_keys, how='left', validate='one_to_one')

    compound_keys = ['Source', 'Drug_ID']
    valid_compound_count = int(pairs[compound_keys].drop_duplicates().shape[0])
    if valid_compound_count == 0:
        return pd.DataFrame(columns=columns)

    rows = []
    for rank_col, _score_col, label in method_specs:
        if rank_col not in pairs.columns:
            continue
        rank = pd.to_numeric(pairs[rank_col], errors='coerce').replace([np.inf, -np.inf], np.nan)
        for k in k_values:
            pair_hits = pairs[compound_keys].copy()
            pair_hits['_Hit'] = rank.le(float(k))
            compound_hits = pair_hits.groupby(compound_keys, sort=False, dropna=False)['_Hit'].agg(['any', 'all'])
            at_least_one_count = int(compound_hits['any'].sum())
            all_targets_count = int(compound_hits['all'].sum())
            rows.append({
                'Benchmark_Group': benchmark_group,
                'Method': _short_benchmark_method_label(label),
                'K': int(k),
                'Valid_Compound_Count': valid_compound_count,
                'At_Least_One_Hit_Compound_Count': at_least_one_count,
                'At_Least_One_Hit_Percent': 100.0 * at_least_one_count / valid_compound_count,
                'All_Targets_Hit_Compound_Count': all_targets_count,
                'All_Targets_Hit_Percent': 100.0 * all_targets_count / valid_compound_count,
            })
    return pd.DataFrame(rows, columns=columns)
