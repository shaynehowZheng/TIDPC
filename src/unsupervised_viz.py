import os
import re
import math
import pandas as pd
import numpy as np

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
import seaborn as sns
try:
    import networkx as nx
except Exception:  # pragma: no cover - optional layout dependency
    nx = None
from scipy.stats import mannwhitneyu, wilcoxon
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from sklearn.metrics import roc_curve, roc_auc_score

SOURCE_INHOUSE = "In-house iTSA"
SOURCE_PUBLIC_LYSATE = "Public PISA lysate"
SOURCE_PUBLIC_CELL = "Public PISA cell"
SOURCE_PUBLIC = SOURCE_PUBLIC_LYSATE
PUBLIC_PISA_SOURCES = {SOURCE_PUBLIC_LYSATE, SOURCE_PUBLIC_CELL}

# -----------------------------------------------------------------------------
# Publication plotting style
# -----------------------------------------------------------------------------
PUB_FONT_FAMILY = ['Arial', 'Liberation Sans', 'DejaVu Sans', 'sans-serif']
PUB_BASE_FONT_SIZE = 12
PUB_LABEL_SIZE = 12
PUB_TICK_SIZE = 12
PUB_LEGEND_SIZE = 12
PUB_TITLE_SIZE = 14
PUB_SUPTITLE_SIZE = 16
PUB_DPI = 300


def set_pub_theme(style='ticks', font_scale=1.0):
    scale = max(float(font_scale), 1.0)
    rc = {
        'font.family': 'sans-serif',
        'font.sans-serif': PUB_FONT_FAMILY,
        'font.size': PUB_BASE_FONT_SIZE * scale,
        'axes.titlesize': PUB_TITLE_SIZE * scale,
        'axes.labelsize': PUB_LABEL_SIZE * scale,
        'xtick.labelsize': PUB_TICK_SIZE * scale,
        'ytick.labelsize': PUB_TICK_SIZE * scale,
        'legend.fontsize': PUB_LEGEND_SIZE * scale,
        'legend.title_fontsize': PUB_LEGEND_SIZE * scale,
        'figure.titlesize': PUB_SUPTITLE_SIZE * scale,
        'axes.linewidth': 1.0,
        'lines.linewidth': 1.6,
        'patch.linewidth': 0.8,
        'savefig.dpi': PUB_DPI,
        'savefig.facecolor': 'white',
        'figure.facecolor': 'white',
        'axes.facecolor': 'white',
        'pdf.fonttype': 42,
        'ps.fonttype': 42,
        'svg.fonttype': 'none',
    }
    sns.set_theme(style=style, context='paper', rc=rc)
    matplotlib.rcParams.update(rc)


set_pub_theme()

# Publication-facing benchmark labels.
TIDPC_LABEL = 'Thermal–Interactome–Disease Prior Consensus (TIDPC)'

# Single uniform fill for every protein node in the subnetwork figure. Node
# meaning is carried by border (engaged known target), radius (PageRank) and
# layout (topology community), not by fill.
PROTEIN_NODE_FACECOLOR = '#FFFFFF'

FC_LABEL = 'Thermal effect magnitude'
P_LABEL = 'Thermal statistical evidence (-log10 p)'
ADJ_P_LABEL = 'Thermal adjusted P-value'
HITPPI_LABEL = 'Hit-PPI PageRank'
# Degree in the same disease-containing graph DWPR runs on.  Sharing the graph
# with DWPR is the point: the only difference between the two baselines is the
# algorithm, so "which graph" is not a confounder.
DEGREE_LABEL = 'Subnetwork degree'

# Above this many compounds the per-compound strip / slope layout becomes
# unreadable (116 rows is a two-metre figure), so the panels switch to a
# scatter against the identity line plus an ECDF of the paired change.
RANDOM_DISEASE_COMPACT_THRESHOLD = 20
DWPR_LABEL = 'Disease-weighted PageRank (DWPR)'

RANKSUM_METHOD_LABELS = {
    TIDPC_LABEL,
}
RANKSUM_RANK_COLS = {'TIDPC_Rank'}

METHOD_PALETTE = {
    FC_LABEL: '#4E79A7',
    P_LABEL: '#F28E2B',
    ADJ_P_LABEL: '#F28E2B',
    HITPPI_LABEL: '#59A14F',
    DEGREE_LABEL: '#8CD17D',
    DWPR_LABEL: '#76B7B2',
    TIDPC_LABEL: '#B6992D',
}

RANK_PERCENTILE_CMAP = mcolors.LinearSegmentedColormap.from_list(
    'blue_cream_red',
    [
        '#4575B4',
        '#91BFDB',
        '#E0F3F8',
        '#FFFFBF',
        '#FEE090',
        '#FC8D59',
        '#D73027',
    ],
)
RANK_PERCENTILE_CMAP.set_bad('#F2F2F2')

# Compact method labels used only on crowded benchmark axes.
# Full publication labels remain unchanged in tables, legends and statistics.
BENCHMARK_SHORT_METHOD_LABELS = {
    FC_LABEL: 'Effect',
    P_LABEL: 'p-value',
    ADJ_P_LABEL: 'adj. P',
    HITPPI_LABEL: 'Hit-PPI',
    DEGREE_LABEL: 'Degree',
    DWPR_LABEL: 'DWPR',
    TIDPC_LABEL: 'TIDPC',
}


def _short_benchmark_method_label(label):
    return BENCHMARK_SHORT_METHOD_LABELS.get(str(label), str(label))

# Main publication benchmark: two thermal-only metrics, a PPI-only topology
# baseline, and the full thermal + interactome + disease-prior consensus.
SINGLE_FEATURE_SPECS_BASE = [
    ('FC_Rank', 'Abs_FC', FC_LABEL),
    ('P_Rank', 'P_Val', P_LABEL),
    # Two topology baselines that answer different questions:
    #   Hit-PPI PageRank -> disease-agnostic centrality on the protein-only
    #     interaction network, i.e. the network-pharmacology default.
    #   Subnetwork degree -> plain connectivity on the *same* disease-containing
    #     graph DWPR runs on, so degree vs DWPR isolates the algorithm.
    ('HitPPI_Rank', 'HitPPI_PageRank', HITPPI_LABEL),
    ('Degree_Rank', 'Degree_Normalized', DEGREE_LABEL),
]


def _safe_plot_name(x):
    s = re.sub(r"[^A-Za-z0-9_.-]+", "_", str(x).strip())
    return re.sub(r"_+", "_", s).strip("_") or "NA"


def _is_public_pisa_source(source):
    return str(source).strip() in PUBLIC_PISA_SOURCES or str(source).strip().lower().startswith("public pisa")


def _ensure_dir(path):
    os.makedirs(path, exist_ok=True)


def _is_public_only(df):
    if df is None or df.empty or 'Source' not in df.columns:
        return False
    sources = {str(x).strip() for x in df['Source'].dropna().unique()}
    return len(sources) == 1 and all(_is_public_pisa_source(x) for x in sources)


def _is_inhouse_only(df):
    if df is None or df.empty or 'Source' not in df.columns:
        return False
    sources = {str(x).strip() for x in df['Source'].dropna().unique()}
    return len(sources) == 1 and SOURCE_INHOUSE in sources


def _has_any_real_pvalue(df):
    if df is None or df.empty:
        return False
    if 'Has_PValue' not in df.columns:
        # 旧表兼容：没有该列时，认为 p-value 可能是真的。
        return 'P_Val' in df.columns
    s = df['Has_PValue']
    if s.dtype == object:
        s = s.astype(str).str.lower().isin(['true', '1', 'yes', 'y'])
    else:
        s = s.fillna(False).astype(bool)
    return bool(s.any())


def _include_p_value_for_group(df, group_name):
    """Return whether real p-value evidence is available for this group."""
    return _has_any_real_pvalue(df)


def _single_feature_specs(df, group_name):
    """Return benchmark single-feature metrics.

    The publication-facing benchmark uses three base metrics:
      1. Thermal effect magnitude
      2. Thermal statistical evidence: -log10(p)
      3. Subnetwork degree: normalized degree in the same disease-containing
         graph DWPR runs on, so the topology baseline and DWPR differ only by
         algorithm rather than by which graph they were computed on.
    """
    specs = []
    for rank_col, score_col, label in SINGLE_FEATURE_SPECS_BASE:
        if rank_col == 'P_Rank' and 'Thermal_Evidence_Basis' in df:
            bases = set(df.Thermal_Evidence_Basis.dropna())
            if len(bases) > 1:
                raise ValueError('Mixed thermal evidence bases in benchmark')
            if bases == {'adjusted'}:
                score_col = 'log10_adjp'
                label = ADJ_P_LABEL
        if rank_col in df.columns and score_col in df.columns:
            specs.append((rank_col, score_col, label))
    return specs

def _omics_rank_col_for_group(df, group_name):
    """Return the omics representative rank column for RankSum metrics.

    Publication benchmark policy: Omics representative is uniformly p-value
    evidence for In-house, Public, and Both/mixed benchmark panels.  P_Val is
    represented as -log10(p), so larger values indicate stronger evidence.
    """
    if 'P_Rank' in df.columns:
        return 'P_Rank'
    if 'FC_Rank' in df.columns:
        return 'FC_Rank'
    return None

def _ablation_specs(include_p_value=True):
    """Disease-prior ablation metrics kept outside the main benchmark.

    Subnetwork degree measures plain connectivity on the disease-containing
    graph. DWPR runs weighted PageRank on that same graph, so the pair isolates
    the algorithm. TIDPC further integrates thermal statistical evidence.
    """
    return [
        ('Degree_Rank', 'Degree_Normalized', DEGREE_LABEL, ['Degree_Rank']),
        ('DWPR_Rank', 'DiseaseWeighted_PageRank', DWPR_LABEL, ['DWPR_Rank']),
        ('TIDPC_Rank', 'TIDPC_Score', TIDPC_LABEL, ['P_Rank', 'DWPR_Rank']),
    ]


def _raw_score_columns_for_rank_cols(rank_cols):
    """Map representative rank columns back to their raw score columns."""
    rank_to_score = {
        'FC_Rank': 'Abs_FC',
        'P_Rank': 'P_Val',
        'HitPPI_Rank': 'HitPPI_PageRank',
        'Degree_Rank': 'Degree_Normalized',
        'DWPR_Rank': 'DiseaseWeighted_PageRank',
    }
    return [rank_to_score[c] for c in rank_cols if c in rank_to_score]


def _add_ablation_columns(candidate_df, group_name):
    """根据当前绘图组重新计算 ablation rank 和 raw-score columns。

    Rank comparison, heatmap, Hit@k and MRR still use within-compound ranks.
    ROC/AUC uses raw score columns for the single-feature controls.  TIDPC uses
    a rank-derived score because it is defined as a rank-sum model.
    """
    df = candidate_df.copy()
    include_p = _include_p_value_for_group(df, group_name)
    for rank_col, score_col, label, base_cols in _ablation_specs(include_p):
        cols = [c for c in base_cols if c in df.columns]
        if not cols:
            continue
        sum_col = rank_col.replace('_Rank', '_RankSum')
        df[sum_col] = df[cols].apply(pd.to_numeric, errors='coerce').sum(axis=1)
        if 'Drug_ID' in df.columns:
            df[rank_col] = df.groupby('Drug_ID')[sum_col].rank(ascending=True, method='min')
        else:
            df[rank_col] = df[sum_col].rank(ascending=True, method='min')

        if label == TIDPC_LABEL:
            # TIDPC is intentionally evaluated by a rank-derived score.
            df[score_col] = -pd.to_numeric(df[rank_col], errors='coerce')
        else:
            raw_cols = [c for c in _raw_score_columns_for_rank_cols(cols) if c in df.columns]
            if raw_cols:
                df[score_col] = df[raw_cols].apply(pd.to_numeric, errors='coerce').sum(axis=1)
            else:
                # Defensive fallback for legacy tables without raw score columns.
                df[score_col] = -pd.to_numeric(df[rank_col], errors='coerce')
    return df



def _add_tidpc_consensus_columns(candidate_df, group_name=None):
    """Add fallback publication-facing TIDPC columns for legacy candidate tables.

    Batch ranking normally writes TIDPC columns directly and records the active
    consensus mode in TIDPC_Method. This fallback keeps the historical Borda
    rank-sum behavior when an older candidate table lacks TIDPC columns.
    """
    if candidate_df is None or candidate_df.empty:
        return pd.DataFrame() if candidate_df is None else candidate_df
    df = candidate_df.copy()
    cols = [c for c in ['P_Rank', 'DWPR_Rank'] if c in df.columns]
    if len(cols) >= 2:
        df['TIDPC_RankSum'] = df[cols].apply(pd.to_numeric, errors='coerce').sum(axis=1)
        if 'Drug_ID' in df.columns:
            df['TIDPC_Rank'] = df.groupby('Drug_ID')['TIDPC_RankSum'].rank(ascending=True, method='min')
        else:
            df['TIDPC_Rank'] = df['TIDPC_RankSum'].rank(ascending=True, method='min')
        df['TIDPC_Score'] = -pd.to_numeric(df['TIDPC_Rank'], errors='coerce')
        df['TIDPC_Component_Ranks'] = ' + '.join(cols)
        df['TIDPC_Method'] = 'borda_rank_fallback'
    if {'P_Rank', 'TIDPC_Rank'}.issubset(df.columns):
        df['TIDPC_Rank_Change_From_P'] = (
            pd.to_numeric(df['P_Rank'], errors='coerce')
            - pd.to_numeric(df['TIDPC_Rank'], errors='coerce')
        )
    return df

def _benchmark_specs(df, group_name):
    """Main publication benchmark metrics.

    1. Thermal effect magnitude
    2. Thermal statistical evidence
    3. Subnetwork degree (plain connectivity on the DWPR graph)
    4. TIDPC (thermal evidence + PPI context + disease-gene prior)
    """
    specs = _single_feature_specs(df, group_name)
    if 'TIDPC_Rank' in df.columns and 'TIDPC_Score' in df.columns:
        specs.append(('TIDPC_Rank', 'TIDPC_Score', TIDPC_LABEL))
    return specs

def _metric_palette(labels):
    return {label: METHOD_PALETTE.get(label, '#6C757D') for label in labels}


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


def _plot_rank_comparison(true_df, method_specs, output_dir, prefix, title_suffix):
    melt = _melt_rank_percentile(true_df, method_specs)
    if melt.empty:
        return
    method_order = [label for _rank, _score, label in method_specs if label in set(melt['Method'])]
    short_method_labels = [_short_benchmark_method_label(label) for label in method_order]
    palette = _metric_palette(method_order)
    width = max(16, 2.2 * len(method_order))
    fig, axes = plt.subplots(1, 2, figsize=(width, 7.5))
    set_pub_theme(style='ticks', font_scale=1.0)

    sns.boxplot(data=melt, x='Method', y='Rank', order=method_order, hue='Method', palette=palette,
                width=0.55, fliersize=0, linewidth=1.4, legend=False, ax=axes[0])
    sns.stripplot(data=melt, x='Method', y='Rank', order=method_order, color='#1D3557',
                  size=5.5, alpha=0.65, jitter=True, ax=axes[0])
    axes[0].invert_yaxis()
    axes[0].set_title('Known-target rank', fontweight='bold')
    axes[0].set_xlabel('')
    axes[0].set_ylabel('Rank (lower is better)', fontweight='bold')
    axes[0].set_xticks(range(len(short_method_labels)))
    axes[0].set_xticklabels(
        short_method_labels,
        rotation=0,
        ha='center',
        fontsize=PUB_TITLE_SIZE,
        fontweight='bold',
    )
    axes[0].tick_params(axis='x', labelsize=PUB_TITLE_SIZE, pad=8)

    sns.boxplot(data=melt, x='Method', y='Rank_Percentile', order=method_order, hue='Method', palette=palette,
                width=0.55, fliersize=0, linewidth=1.4, legend=False, ax=axes[1])
    sns.stripplot(data=melt, x='Method', y='Rank_Percentile', order=method_order, color='#1D3557',
                  size=5.5, alpha=0.65, jitter=True, ax=axes[1])
    axes[1].invert_yaxis()
    axes[1].set_title('Known-target rank percentile', fontweight='bold')
    axes[1].set_xlabel('')
    axes[1].set_ylabel('Rank percentile (%)', fontweight='bold')
    axes[1].set_xticks(range(len(short_method_labels)))
    axes[1].set_xticklabels(
        short_method_labels,
        rotation=0,
        ha='center',
        fontsize=PUB_TITLE_SIZE,
        fontweight='bold',
    )
    axes[1].tick_params(axis='x', labelsize=PUB_TITLE_SIZE, pad=8)

    sns.despine(trim=True, offset=5)
    plt.tight_layout()
    save_path = os.path.join(output_dir, f'{prefix}_True_Target_Rank_Comparison.png')
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()
    melt.to_csv(os.path.join(output_dir, f'{prefix}_True_Target_Rank_Long.csv'), index=False)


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
        # Compound-level Top-10 metrics.  The denominator is the set of
        # compounds that have at least one engaged known target/off-target in
        # the benchmark and a valid rank for this method.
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


def _plot_hit_mrr(true_df, method_specs, output_dir, prefix, title_suffix):
    stats = _compute_hit_mrr(true_df, method_specs)
    if stats.empty:
        return
    stats.to_csv(os.path.join(output_dir, f'{prefix}_Hit_MRR_Summary.csv'), index=False)
    method_order = [label for _r, _s, label in method_specs if label in set(stats['Method'])]
    value_cols = ['Hit@5%', 'Hit@10%', 'MRR', 'Top10_Hit_AtLeastOne_Target', 'Top10_Hit_All_Targets']
    plot_df = stats.melt(id_vars=['Method', 'N_Target_Pairs', 'N_Compounds'], value_vars=value_cols,
                         var_name='Metric', value_name='Value')
    metric_label_map = {
        'Hit@5%': 'Hit@5% (target-pair)',
        'Hit@10%': 'Hit@10% (target-pair)',
        'MRR': 'MRR (target-pair)',
        'Top10_Hit_AtLeastOne_Target': 'Top 10: ≥1 target',
        'Top10_Hit_All_Targets': 'Top 10: all targets',
    }
    plot_df['Metric_Label'] = plot_df['Metric'].map(metric_label_map).fillna(plot_df['Metric'])
    fig, ax = plt.subplots(figsize=(max(15, 2.05 * len(method_order)), 7.0))
    set_pub_theme(style='ticks', font_scale=1.0)
    metric_palette = {
        'Hit@5% (target-pair)': '#4E79A7',
        'Hit@10% (target-pair)': '#59A14F',
        'MRR (target-pair)': '#E15759',
        'Top 10: ≥1 target': '#F28E2B',
        'Top 10: all targets': '#9C755F',
    }
    sns.barplot(data=plot_df, x='Method', y='Value', hue='Metric_Label', order=method_order,
                palette=metric_palette, ax=ax, edgecolor='black', linewidth=0.8)
    ax.set_ylim(0, max(1.0, float(plot_df['Value'].max()) * 1.15 if len(plot_df) else 1.0))
    ax.set_title(
        f'{title_suffix}: Hit-rate, MRR and compound-level Top-10 recovery\n'
        'Hit@5/10 and MRR are target-pair level; Top-10 recovery is compound level',
        fontweight='bold'
    )
    ax.set_xlabel('')
    ax.set_ylabel('Value', fontweight='bold')
    ax.tick_params(axis='x', rotation=25)
    ax.legend(title='Metric', frameon=True, fontsize=PUB_LEGEND_SIZE)
    sns.despine(trim=True, offset=5)
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, f'{prefix}_Hit_MRR.png'), dpi=300, bbox_inches='tight')
    plt.close()


def compute_compound_level_topk_recovery(
    candidate_df,
    method_specs,
    benchmark_group,
    known_target_df=None,
    k_values=(5, 10, 15, 20),
):
    """Compute compound-level recovery without redefining any ranking method."""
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
    # One row per compound-target pair. If duplicate exports disagree, retain the
    # finite/best candidate rank; duplicates can never increase the denominator.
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


def plot_compound_level_topk_recovery(recovery_df, method_specs, output_dir):
    """Plot the two compound-level Top-K recovery curves and save PNG/PDF."""
    if recovery_df is None or recovery_df.empty:
        return
    available_methods = set(recovery_df['Method'])
    method_order = [
        _short_benchmark_method_label(label)
        for _rank_col, _score_col, label in method_specs
        if _short_benchmark_method_label(label) in available_methods
    ]
    color_by_method = {
        _short_benchmark_method_label(label): METHOD_PALETTE.get(label, '#6C757D')
        for _rank_col, _score_col, label in method_specs
    }
    plot_specs = [
        (
            'At_Least_One_Hit_Percent',
            'Compound-level recovery of at least one known target',
            'Compounds with \N{GREATER-THAN OR EQUAL TO}1 known target recovered (%)',
            'Benchmark_Compound_TopK_AtLeastOneTarget',
        ),
        (
            'All_Targets_Hit_Percent',
            'Compound-level recovery of all known targets',
            'Compounds with all known targets recovered (%)',
            'Benchmark_Compound_TopK_AllTargets',
        ),
    ]
    k_values = [5, 10, 15, 20]
    # Methods can share identical recovery curves (e.g. Effect and Degree above
    # Top 10); distinct linestyles/markers keep overlapping lines separable
    # without perturbing the plotted values.

    for value_col, title, ylabel, filename in plot_specs:
        set_pub_theme(style='ticks', font_scale=1.0)
        fig, ax = plt.subplots(figsize=(10.5, 7.0))
        for position, method in enumerate(method_order):
            sub = recovery_df.loc[recovery_df['Method'].eq(method)].sort_values('K')
            if sub.empty:
                continue
            ax.plot(
                sub['K'], sub[value_col],
                color=color_by_method.get(method, '#6C757D'),
                markersize=6.5,
                linewidth=1.8, label=method, clip_on=False,
            )
        ax.set_title(title, fontweight='bold')
        ax.set_xlabel('Top-K threshold', fontweight='bold')
        ax.set_ylabel(ylabel, fontweight='bold')
        ax.set_xticks(k_values)
        ax.set_xticklabels([str(k) for k in k_values])
        # Pad both axes so markers sitting exactly on 100% (or on the last K)
        # are drawn in full instead of being halved by the axes boundary.
        ax.set_xlim(4.2, 20.8)
        ax.set_ylim(-3, 103)
        ax.set_yticks(np.arange(0, 101, 20))
        ax.legend(title='Method', frameon=True, loc='center left', bbox_to_anchor=(1.02, 0.5))
        sns.despine(trim=True, offset=5)
        fig.tight_layout()
        for extension in ('png', 'pdf'):
            fig.savefig(os.path.join(output_dir, f'{filename}.{extension}'), dpi=300, bbox_inches='tight')
        plt.close(fig)


def _plot_rank_heatmap(true_df, method_specs, output_dir, prefix, title_suffix, max_rows=160):
    melt = _melt_rank_percentile(true_df, method_specs)
    if melt.empty:
        return
    method_order = [label for _rank, _score, label in method_specs if label in set(melt['Method'])]
    short_method_labels = [_short_benchmark_method_label(label) for label in method_order]
    heat = melt.pivot_table(index='Benchmark_ID', columns='Method', values='Rank_Percentile', aggfunc='mean')
    heat = heat[[c for c in method_order if c in heat.columns]]

    # 为绘图构建简洁纵轴标签：仅保留药物名称和靶点名称。
    pair_meta = (
        melt[['Benchmark_ID', 'Compound', 'Drug_ID', 'True_Target']]
        .drop_duplicates(subset=['Benchmark_ID'])
        .set_index('Benchmark_ID')
    )
    pair_label_map = {}
    for benchmark_id, row in pair_meta.iterrows():
        compound = row.get('Compound', '')
        drug_id = row.get('Drug_ID', '')
        target = row.get('True_Target', '')
        compound = '' if pd.isna(compound) else str(compound).strip()
        drug_id = '' if pd.isna(drug_id) else str(drug_id).strip()
        target = '' if pd.isna(target) else str(target).strip()
        drug_name = compound or drug_id or str(benchmark_id).split('::', 1)[0]
        target_name = target or (str(benchmark_id).split('::', 1)[1] if '::' in str(benchmark_id) else '')
        pair_label_map[str(benchmark_id)] = f'{drug_name} — {target_name}'.strip(' —')

    # 按 TIDPC 排序；如不存在则按所有指标均值排序。
    sort_col = TIDPC_LABEL if TIDPC_LABEL in heat.columns else None
    if sort_col:
        heat = heat.sort_values(sort_col, ascending=True)
    else:
        heat = heat.assign(_mean=heat.mean(axis=1)).sort_values('_mean').drop(columns=['_mean'])
    full_heat = heat.copy()
    full_heat.to_csv(os.path.join(output_dir, f'{prefix}_True_Target_RankPercentile_Heatmap_Matrix.csv'))
    # 图上显示的是 100 - Rank_Percentile；额外导出一份便于复现图面数值，
    # 上面的原始矩阵保持不变，下游读取不受影响。
    (100.0 - full_heat).to_csv(
        os.path.join(output_dir, f'{prefix}_True_Target_RankPercentile_Heatmap_Matrix_TopPercent.csv')
    )

    if heat.shape[0] > max_rows:
        heat = heat.iloc[:max_rows, :]
        truncated_note = f' (top {max_rows} rows by rank percentile; full matrix saved)'
    else:
        truncated_note = ''

    # 仅修改绘图显示标签，不改变保存的完整矩阵索引。
    # 显示值取 100 - Rank_Percentile（"top %"），使红色对应排名靠前、蓝色对应
    # 排名靠后；行顺序仍由上面基于原始 Rank_Percentile 的升序排序决定，因此
    # 最佳的药物—靶点对依旧位于最上方。保存的矩阵保持原始 Rank_Percentile。
    plot_heat = 100.0 - heat
    plot_heat.index = [pair_label_map.get(str(idx), str(idx)) for idx in plot_heat.index]

    fig_h = min(42, max(6, 0.28 * plot_heat.shape[0] + 2.5))
    # 上一版的宽度为旧版基准的 2 倍；本版在此基础上缩小 1/4，
    # 即使用 1.5 倍旧版基准宽度，使每个方法列缩窄 25%。
    old_fig_w = max(9, 1.4 * max(1, plot_heat.shape[1]) + 4)
    fig_w = 1.5 * old_fig_w

    # X 轴方法标签在上一版 24 pt 的基础上再增加 1 pt。
    # 主标题、Y 轴标题以及 colorbar 的说明文字与刻度标签统一使用该字号。
    heatmap_heading_size = PUB_TICK_SIZE * 2.0 + 1.0

    plt.figure(figsize=(fig_w, fig_h))
    set_pub_theme(style='white', font_scale=1.0)
    ax = sns.heatmap(
        plot_heat,
        cmap=RANK_PERCENTILE_CMAP,
        vmin=0,
        vmax=100,
        linewidths=0.15,
        linecolor='white',
        cbar_kws={'label': 'Target ranking priority (top %)'},
    )
    ax.set_title(
        'Drug–target ranking priority',
        fontweight='bold',
        fontsize=heatmap_heading_size,
        pad=12,
    )
    ax.set_xlabel('')
    ax.set_ylabel(
        'Drug — target',
        fontweight='bold',
        fontsize=heatmap_heading_size,
    )
    ax.set_xticks(np.arange(len(short_method_labels)) + 0.5)
    ax.set_xticklabels(
        short_method_labels,
        rotation=0,
        ha='center',
        fontsize=heatmap_heading_size,
        fontweight='bold',
    )
    ax.tick_params(axis='x', labelsize=heatmap_heading_size, pad=10)
    ax.set_yticklabels(ax.get_yticklabels(), rotation=0, fontsize=PUB_TICK_SIZE)

    colorbar = ax.collections[0].colorbar
    if colorbar is not None:
        colorbar.set_label(
            'Target ranking priority (top %)',
            fontsize=heatmap_heading_size,
            fontweight='bold',
            labelpad=14,
        )
        colorbar.ax.tick_params(labelsize=heatmap_heading_size)
        colorbar.ax.title.set_fontsize(heatmap_heading_size)
        colorbar.ax.title.set_fontweight('bold')
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, f'{prefix}_True_Target_RankPercentile_Heatmap.png'), dpi=300, bbox_inches='tight')
    plt.close()


def _plot_roc(candidate_df, method_specs, output_dir, prefix, title_suffix):
    """Plot cross-compound ROC curves.

    Cross-compound ROC/AUC uses within-compound ranks for every benchmark
    method, including single-feature metrics. This avoids comparing raw score
    magnitudes across compounds, where score calibration can differ for FC and
    PageRank.

    For every method m:
        ROC score = - Rank_m

    Therefore a lower within-compound rank gives a higher ROC score. Raw score
    columns are still recorded in Benchmark_AUC_Summary.csv for traceability,
    but they are not used to compute the pooled ROC curves.
    """
    if candidate_df is None or candidate_df.empty or 'Is_True_Target' not in candidate_df.columns:
        return
    df = candidate_df.copy()
    df['Is_True_Target'] = pd.to_numeric(df['Is_True_Target'], errors='coerce').fillna(0).astype(int)
    y_true = df['Is_True_Target'].values
    n_pos = int((y_true == 1).sum())
    n_neg = int((y_true == 0).sum())
    if n_pos == 0 or n_neg == 0:
        print(f'[Warning] {title_suffix}: positive={n_pos}, negative={n_neg}; 跳过 ROC。')
        return

    curves, rows = [], []
    for rank_col, score_col, label in method_specs:
        # Cross-compound ROC is intentionally rank-based for all methods.
        if rank_col not in df.columns:
            continue
        rank_values = pd.to_numeric(df[rank_col], errors='coerce').replace([np.inf, -np.inf], np.nan)
        if not rank_values.notna().any():
            continue
        fallback = float(rank_values.max()) + 1.0 if pd.notna(rank_values.max()) else 1.0
        score_series = -rank_values.fillna(fallback)
        score_used = f'-{rank_col}'

        score = score_series.astype(float).values
        if len(set(score.tolist())) <= 1:
            continue
        try:
            fpr, tpr, _ = roc_curve(y_true, score)
            roc_auc = roc_auc_score(y_true, score)
        except Exception as e:
            print(f'[Warning] {title_suffix} / {label}: ROC AUC 计算失败: {e}')
            continue
        curves.append({'label': label, 'fpr': fpr, 'tpr': tpr, 'roc_auc': roc_auc})
        rows.append({'Group': title_suffix, 'Method': label,
                     'Rank_Column': rank_col, 'Score_Column': score_used,
                     'Raw_Score_Column': score_col if score_col in df.columns else '',
                     'Uses_Rank_Derived_Score': True,
                     'Cross_Compound_ROC_Basis': 'within_compound_rank',
                     'N_Positive': n_pos, 'N_Negative': n_neg, 'ROC_AUC': roc_auc})
    if not curves:
        return
    pd.DataFrame(rows).to_csv(os.path.join(output_dir, f'{prefix}_AUC_Summary.csv'), index=False)
    palette = _metric_palette([c['label'] for c in curves])

    set_pub_theme(style='ticks', font_scale=1.0)
    plt.figure(figsize=(8.2, 7.2))
    for curve in curves:
        plt.plot(curve['fpr'], curve['tpr'], linewidth=1.9, drawstyle='steps-post', color=palette.get(curve['label']),
                 label=f"{curve['label']} (AUC={curve['roc_auc']:.3f})")
    plt.plot([0, 1], [0, 1], linestyle='--', color='#999999', linewidth=1.2)
    plt.xlabel('False Positive Rate', fontweight='bold')
    plt.ylabel('True Positive Rate', fontweight='bold')
    plt.title('Rank-based ROC', fontweight='bold')
    plt.legend(loc='lower right', fontsize=PUB_LEGEND_SIZE, frameon=True)
    sns.despine(trim=True)
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, f'{prefix}_ROC_Curves.png'), dpi=300, bbox_inches='tight')
    plt.close()

def _prepare_group_specs(candidate_df, group_name):
    # Batch ranking already provides TIDPC columns. Reuse them directly to avoid
    # copying and re-ranking the full candidate table for every benchmark group.
    required = {'TIDPC_Rank', 'TIDPC_Score', 'TIDPC_RankSum'}
    if required.issubset(set(candidate_df.columns)):
        df = candidate_df
        if (
            'TIDPC_Rank_Change_From_P' not in df.columns
            and {'P_Rank', 'TIDPC_Rank'}.issubset(df.columns)
        ):
            df = df.copy()
            df['TIDPC_Rank_Change_From_P'] = (
                pd.to_numeric(df['P_Rank'], errors='coerce')
                - pd.to_numeric(df['TIDPC_Rank'], errors='coerce')
            )
    else:
        df = _add_tidpc_consensus_columns(candidate_df, group_name)
    specs = _benchmark_specs(df, group_name)
    return df, specs


def _drop_obsolete_functional_benchmark_columns(df):
    """Remove legacy/non-publication benchmark columns from benchmark exports."""
    if df is None or df.empty:
        return df
    patterns = [
        r'FMSS',
        r'nSD',
        r'VIP',
        r'KG_Score',
        r'KG_Rank',
        r'PageRank_iTSAOnly',
        r'PR_iTSAOnly',
        r'TFC_',
        r'ToFC_',
        r'TTFC_',
        r'OTF_',
        r'OF_',
        r'TF_',
        r'Function',
        r'Functional',
        r'Ablation_Function',
        r'Ablation_Omics_Function',
        r'Ablation_Function_Topology',
        r'TTC_',
        r'Ablation_TTC',
    ]
    regex = re.compile('|'.join(patterns), flags=re.I)
    drop_cols = [c for c in df.columns if regex.search(str(c))]
    return df.drop(columns=drop_cols, errors='ignore')


def _write_benchmark_tables(candidate_df, method_specs, output_dir, prefix):
    candidate_df = _drop_obsolete_functional_benchmark_columns(candidate_df)
    true_df = _true_target_df(candidate_df)
    if true_df.empty:
        return pd.DataFrame()
    cols = [
        'Drug_ID', 'Compound', 'Source', 'Gene', 'True_Target', 'Benchmark_ID',
        'Total_Candidates', 'Is_True_Target', 'TIDPC_Rank_Change_From_P'
    ]
    method_cols = []
    for rank_col, score_col, _label in method_specs:
        method_cols.extend([c for c in [rank_col, score_col] if c in true_df.columns])
    out_cols = [c for c in cols + method_cols if c in true_df.columns]
    true_df[out_cols].to_csv(os.path.join(output_dir, f'{prefix}_True_Target_Benchmark_Table.csv'), index=False)
    return true_df


def _plot_single_compound_rocs(candidate_df, method_specs, output_dir, group_title, draw_plots=False):
    """Compute compound-level ROC AUC summaries; optionally render one PNG per compound."""
    if candidate_df is None or candidate_df.empty or 'Drug_ID' not in candidate_df.columns:
        return
    roc_dir = os.path.join(output_dir, 'Compound_ROC')
    _ensure_dir(roc_dir)
    summary_rows = []
    skip_rows = []

    for drug_id, sub in candidate_df.groupby('Drug_ID', sort=False):
        df = sub.copy()
        df['Is_True_Target'] = pd.to_numeric(df.get('Is_True_Target', 0), errors='coerce').fillna(0).astype(int)
        n_pos = int((df['Is_True_Target'] == 1).sum())
        n_neg = int((df['Is_True_Target'] == 0).sum())
        compound = str(df['Compound'].iloc[0]) if 'Compound' in df.columns and len(df) else str(drug_id)
        source = str(df['Source'].iloc[0]) if 'Source' in df.columns and len(df) else ''
        if n_pos == 0:
            continue
        if n_neg == 0:
            skip_rows.append({'Drug_ID': drug_id, 'Compound': compound, 'Source': source,
                              'N_Positive': n_pos, 'N_Negative': n_neg, 'Reason': 'ROC undefined: no negative candidates'})
            continue

        y_true = df['Is_True_Target'].values
        curves = []
        for rank_col, score_col, label in method_specs:
            use_rank_score = (str(label) in RANKSUM_METHOD_LABELS) or (rank_col in RANKSUM_RANK_COLS)
            if use_rank_score:
                if rank_col not in df.columns:
                    continue
                rank_values = pd.to_numeric(df[rank_col], errors='coerce').replace([np.inf, -np.inf], np.nan)
                if not rank_values.notna().any():
                    continue
                fallback = float(rank_values.max()) + 1.0 if pd.notna(rank_values.max()) else 1.0
                score_series = -rank_values.fillna(fallback)
                score_used = f'-{rank_col}'
            else:
                if score_col not in df.columns:
                    continue
                score_series = pd.to_numeric(df[score_col], errors='coerce').replace([np.inf, -np.inf], np.nan).fillna(0.0)
                score_used = score_col
            score = score_series.astype(float).values
            if len(set(score.tolist())) <= 1:
                continue
            try:
                fpr, tpr, _ = roc_curve(y_true, score)
                roc_auc = roc_auc_score(y_true, score)
            except Exception as exc:
                skip_rows.append({'Drug_ID': drug_id, 'Compound': compound, 'Source': source,
                                  'N_Positive': n_pos, 'N_Negative': n_neg,
                                  'Reason': f'{label}: ROC failed: {exc}'})
                continue
            curves.append({'label': label, 'fpr': fpr, 'tpr': tpr, 'roc_auc': roc_auc})
            summary_rows.append({'Drug_ID': drug_id, 'Compound': compound, 'Source': source,
                                 'Method': label, 'Rank_Column': rank_col, 'Score_Column': score_used,
                                 'N_Positive': n_pos, 'N_Negative': n_neg, 'ROC_AUC': roc_auc})

        if not curves:
            skip_rows.append({'Drug_ID': drug_id, 'Compound': compound, 'Source': source,
                              'N_Positive': n_pos, 'N_Negative': n_neg, 'Reason': 'No usable score variation for ROC'})
            continue

        if draw_plots:
            palette = _metric_palette([c['label'] for c in curves])
            set_pub_theme(style='ticks', font_scale=1.0)
            plt.figure(figsize=(8.2, 7.2))
            for curve in curves:
                plt.plot(curve['fpr'], curve['tpr'], linewidth=1.8, drawstyle='steps-post',
                         color=palette.get(curve['label']),
                         label=f"{curve['label']} (AUC={curve['roc_auc']:.3f})")
            plt.plot([0, 1], [0, 1], linestyle='--', color='#999999', linewidth=1.1)
            plt.xlabel('False Positive Rate', fontweight='bold')
            plt.ylabel('True Positive Rate', fontweight='bold')
            plt.title(f'{compound}: compound-level ROC\n{group_title}; positives={n_pos}, negatives={n_neg}', fontweight='bold')
            plt.legend(loc='lower right', fontsize=PUB_LEGEND_SIZE, frameon=True)
            sns.despine(trim=True)
            plt.tight_layout()
            plt.savefig(os.path.join(roc_dir, f'{_safe_plot_name(drug_id)}_ROC_Curves.png'), dpi=300, bbox_inches='tight')
            plt.close()

    if summary_rows:
        pd.DataFrame(summary_rows).to_csv(os.path.join(roc_dir, 'Compound_ROC_AUC_Summary.csv'), index=False)
    if skip_rows:
        pd.DataFrame(skip_rows).to_csv(os.path.join(roc_dir, 'Compound_ROC_Skipped.csv'), index=False)


def _plot_group_outputs(candidate_df, output_dir, group_name, group_title, plot_compound_rocs=False, export_candidate_tables=False, known_target_df=None):
    if candidate_df is None or candidate_df.empty:
        return []
    _ensure_dir(output_dir)
    candidate_df, benchmark_specs = _prepare_group_specs(candidate_df, group_name)
    all_summary_paths = []

    true_df = _write_benchmark_tables(candidate_df, benchmark_specs, output_dir, 'Benchmark')
    if not true_df.empty and benchmark_specs:
        title_suffix = f'{group_title} - benchmark metrics'
        _plot_rank_comparison(true_df, benchmark_specs, output_dir, 'Benchmark', title_suffix)
        _plot_hit_mrr(true_df, benchmark_specs, output_dir, 'Benchmark', title_suffix)
        _plot_rank_heatmap(true_df, benchmark_specs, output_dir, 'Benchmark', title_suffix)
        _plot_roc(candidate_df, benchmark_specs, output_dir, 'Benchmark', title_suffix)
        _plot_single_compound_rocs(candidate_df, benchmark_specs, output_dir, group_title, draw_plots=plot_compound_rocs)
        if export_candidate_tables:
            _drop_obsolete_functional_benchmark_columns(candidate_df).to_csv(os.path.join(output_dir, 'Benchmark_Candidates_With_Consensus_Metrics.csv'), index=False)

    topk_specs = list(benchmark_specs)
    if 'DWPR_Rank' in candidate_df.columns and 'DiseaseWeighted_PageRank' in candidate_df.columns:
        dwpr_spec = ('DWPR_Rank', 'DiseaseWeighted_PageRank', DWPR_LABEL)
        tidpc_index = next((i for i, spec in enumerate(topk_specs) if spec[2] == TIDPC_LABEL), len(topk_specs))
        topk_specs.insert(tidpc_index, dwpr_spec)
    recovery_df = compute_compound_level_topk_recovery(
        candidate_df,
        topk_specs,
        group_name,
        known_target_df=known_target_df,
    )
    if not recovery_df.empty:
        # CSV 保留 DWPR 以便评估算法性能；主 benchmark 图仍只画 4 个方法，
        # 与热图/ROC/rank comparison 保持一致。
        recovery_df.to_csv(os.path.join(output_dir, 'Benchmark_Compound_TopK_Recovery.csv'), index=False)
        plot_compound_level_topk_recovery(recovery_df, benchmark_specs, output_dir)

    # Supplementary disease-prior ablation: plain subnetwork degree vs
    # disease-weighted PageRank on the same graph vs the full TIDPC consensus.
    # DWPR is therefore retained as a mechanistic component without cluttering
    # the main benchmark.
    ablation_specs = []
    for rank_col, score_col, label in [
        ('Degree_Rank', 'Degree_Normalized', DEGREE_LABEL),
        ('DWPR_Rank', 'DiseaseWeighted_PageRank', DWPR_LABEL),
        ('TIDPC_Rank', 'TIDPC_Score', TIDPC_LABEL),
    ]:
        if rank_col in candidate_df.columns and score_col in candidate_df.columns:
            ablation_specs.append((rank_col, score_col, label))
    if ablation_specs:
        ab_dir = os.path.join(output_dir, 'Ablation_Disease_Prior')
        _ensure_dir(ab_dir)
        ab_true = _write_benchmark_tables(candidate_df, ablation_specs, ab_dir, 'Ablation')
        if not ab_true.empty:
            ab_title = f'{group_title} - disease-prior ablation'
            _plot_rank_comparison(ab_true, ablation_specs, ab_dir, 'Ablation', ab_title)
            _plot_hit_mrr(ab_true, ablation_specs, ab_dir, 'Ablation', ab_title)
            _plot_rank_heatmap(ab_true, ablation_specs, ab_dir, 'Ablation', ab_title)
            _plot_roc(candidate_df, ablation_specs, ab_dir, 'Ablation', ab_title)

    return all_summary_paths


def generate_candidate_count_outputs(candidate_df, output_dir):
    """Export candidate-protein count tables and plots for every compound.

    Candidate proteins are the proteins that passed the compound-engagement
    filter and therefore entered the downstream ranking table.  Counts are kept
    separate by Source so Public PISA lysate and Public PISA cell are never
    collapsed unless the user explicitly combines the saved CSVs downstream.
    """
    if candidate_df is None or candidate_df.empty:
        return pd.DataFrame()
    _ensure_dir(output_dir)
    out_dir = os.path.join(output_dir, 'Candidate_Counts')
    _ensure_dir(out_dir)

    needed_cols = [c for c in ['Source', 'Drug_ID', 'Compound', 'Gene', 'Is_True_Target'] if c in candidate_df.columns]
    df = candidate_df[needed_cols].copy()
    if 'Gene' not in df.columns:
        return pd.DataFrame()
    if 'Drug_ID' not in df.columns:
        df['Drug_ID'] = df.index.astype(str)
    if 'Compound' not in df.columns:
        df['Compound'] = df['Drug_ID'].astype(str)
    if 'Source' not in df.columns:
        df['Source'] = 'Unknown'
    if 'Is_True_Target' not in df.columns:
        df['Is_True_Target'] = 0

    df['Is_True_Target'] = pd.to_numeric(df['Is_True_Target'], errors='coerce').fillna(0).astype(int)
    count_df = (
        df.groupby(['Source', 'Drug_ID', 'Compound'], dropna=False)
          .agg(
              N_Candidate_Proteins=('Gene', 'nunique'),
              N_Candidate_Rows=('Gene', 'size'),
              N_Engaged_Known_Targets=('Is_True_Target', 'sum'),
          )
          .reset_index()
    )
    count_df['Has_Engaged_Known_Target'] = count_df['N_Engaged_Known_Targets'] > 0
    count_df = count_df.sort_values(['Source', 'N_Candidate_Proteins', 'Compound'], ascending=[True, False, True])
    count_df.to_csv(os.path.join(out_dir, 'Candidate_Protein_Count_By_Compound.csv'), index=False)

    source_summary = (
        count_df.groupby('Source', dropna=False)
        .agg(
            N_Compounds=('Drug_ID', 'nunique'),
            Median_Candidate_Proteins=('N_Candidate_Proteins', 'median'),
            Mean_Candidate_Proteins=('N_Candidate_Proteins', 'mean'),
            Min_Candidate_Proteins=('N_Candidate_Proteins', 'min'),
            Max_Candidate_Proteins=('N_Candidate_Proteins', 'max'),
            Total_Candidate_Proteins=('N_Candidate_Proteins', 'sum'),
            Compounds_With_Engaged_Known_Target=('Has_Engaged_Known_Target', 'sum'),
        )
        .reset_index()
        .sort_values('Source')
    )
    source_summary.to_csv(os.path.join(out_dir, 'Candidate_Protein_Count_Summary_By_Source.csv'), index=False)

    # One combined horizontal bar chart.  The CSV remains the complete source of
    # truth; for very large panels the figure height is capped to keep export
    # time and PDF/PNG size manageable.
    try:
        plot_df = count_df.copy()
        plot_df['Label'] = plot_df['Compound'].astype(str) + ' [' + plot_df['Source'].astype(str) + ']'
        plot_df = plot_df.sort_values(['Source', 'N_Candidate_Proteins', 'Compound'], ascending=[True, True, True])
        max_rows = 180
        if plot_df.shape[0] > max_rows:
            plot_df = plot_df.sort_values('N_Candidate_Proteins', ascending=False).head(max_rows)
            note = f'Top {max_rows} compounds by candidate-protein count; full table saved as CSV.'
        else:
            note = 'All compounds shown; full table saved as CSV.'
        fig_h = min(52, max(7, 0.28 * plot_df.shape[0] + 2.8))
        plt.figure(figsize=(13.5, fig_h))
        set_pub_theme(style='ticks', font_scale=1.0)
        ax = sns.barplot(data=plot_df, y='Label', x='N_Candidate_Proteins', hue='Source', dodge=False)
        ax.set_title('Candidate proteins passing engagement filters by compound', fontweight='bold')
        ax.set_xlabel('Number of candidate proteins', fontweight='bold')
        ax.set_ylabel('Compound')
        ax.legend(title='Source', frameon=True, loc='best')
        ax.text(0.0, 1.01, note, transform=ax.transAxes, fontsize=PUB_LABEL_SIZE, va='bottom')
        sns.despine(trim=True, offset=4)
        plt.tight_layout()
        plt.savefig(os.path.join(out_dir, 'Candidate_Protein_Count_By_Compound.png'), dpi=300, bbox_inches='tight')
        plt.close()
    except Exception as exc:
        pd.DataFrame([{'Plot': 'Candidate_Protein_Count_By_Compound.png', 'Error': str(exc)}]).to_csv(
            os.path.join(out_dir, 'Candidate_Count_Plot_Errors.csv'), index=False
        )

    # Compact source-level distribution plot; this makes lysate/cell separation
    # visible even when the compound-level plot is large.
    try:
        plt.figure(figsize=(max(8, 2.4 * count_df['Source'].nunique()), 6.5))
        set_pub_theme(style='ticks', font_scale=1.0)
        source_order = [s for s in [SOURCE_INHOUSE, SOURCE_PUBLIC_LYSATE, SOURCE_PUBLIC_CELL] if s in set(count_df['Source'])]
        source_order += [s for s in sorted(set(count_df['Source'])) if s not in source_order]
        ax = sns.boxplot(data=count_df, x='Source', y='N_Candidate_Proteins', order=source_order, fliersize=0, linewidth=1.2)
        sns.stripplot(data=count_df, x='Source', y='N_Candidate_Proteins', order=source_order, color='#1D3557', size=4, alpha=0.55, jitter=True, ax=ax)
        ax.set_title('Candidate-protein count distribution by data source', fontweight='bold')
        ax.set_xlabel('Data source', fontweight='bold')
        ax.set_ylabel('Number of candidate proteins', fontweight='bold')
        ax.tick_params(axis='x', rotation=20)
        sns.despine(trim=True, offset=4)
        plt.tight_layout()
        plt.savefig(os.path.join(out_dir, 'Candidate_Protein_Count_Distribution_By_Source.png'), dpi=300, bbox_inches='tight')
        plt.close()
    except Exception as exc:
        err_path = os.path.join(out_dir, 'Candidate_Count_Plot_Errors.csv')
        old = pd.read_csv(err_path) if os.path.exists(err_path) else pd.DataFrame()
        pd.concat([old, pd.DataFrame([{'Plot': 'Candidate_Protein_Count_Distribution_By_Source.png', 'Error': str(exc)}])], ignore_index=True).to_csv(err_path, index=False)

    for source, sub in count_df.groupby('Source', sort=False):
        sub.to_csv(os.path.join(out_dir, f'Candidate_Protein_Count_By_Compound_{_safe_plot_name(source)}.csv'), index=False)
    return count_df


def generate_benchmark_outputs(candidate_df, output_dir, plot_compound_rocs=False, export_candidate_tables=False, known_target_df=None):
    """生成 Both / In-house only / Public only 三组 benchmark、ROC AUC、Hit@k/MRR、热图。

    所有阳性标签均来自 candidate_df['Is_True_Target']==1，代表所有出现在 compound
    engagement 中的 known targets；不会按化合物压缩成单个最佳靶点。
    """
    if candidate_df is None or candidate_df.empty:
        return
    _ensure_dir(output_dir)
    needs_mutation = ('Total_Candidates' not in candidate_df.columns) or ('True_Target' not in candidate_df.columns)
    if needs_mutation:
        candidate_df = candidate_df.copy()
    if 'Total_Candidates' not in candidate_df.columns:
        if 'Drug_ID' in candidate_df.columns:
            candidate_df['Total_Candidates'] = candidate_df.groupby('Drug_ID')['Gene'].transform('count')
        else:
            candidate_df['Total_Candidates'] = len(candidate_df)
    if 'True_Target' not in candidate_df.columns:
        candidate_df['True_Target'] = np.where(pd.to_numeric(candidate_df.get('Is_True_Target', 0), errors='coerce').fillna(0).astype(int).eq(1),
                                               candidate_df.get('Gene', ''), '')
    # All sources plus strict source-specific benchmark groups.
    # Public PISA lysate and Public PISA cell are intentionally summarized in
    # separate directories and separate rows in Benchmark_Group_Index.csv.
    group_records = [('All_Sources', candidate_df, known_target_df, 'All sources')]
    if 'Source' in candidate_df.columns:
        for src, sub in candidate_df.groupby('Source', sort=True):
            src_name = str(src)
            known_sub = known_target_df
            if known_target_df is not None and 'Source' in known_target_df.columns:
                known_sub = known_target_df.loc[known_target_df['Source'].astype(str).eq(src_name)]
            if src_name == SOURCE_INHOUSE:
                group_records.append(('InHouse_iTSA', sub, known_sub, 'In-house iTSA'))
            elif src_name == SOURCE_PUBLIC_LYSATE:
                group_records.append(('Public_PISA_lysate', sub, known_sub, 'Public PISA lysate'))
            elif src_name == SOURCE_PUBLIC_CELL:
                group_records.append(('Public_PISA_cell', sub, known_sub, 'Public PISA cell'))
            else:
                group_records.append((_safe_plot_name(src_name), sub, known_sub, src_name))

    group_index_rows = []
    for group_key, group_df, group_known_targets, title in group_records:
        group_dir = os.path.join(output_dir, f'Benchmark_{group_key}')
        _plot_group_outputs(
            group_df, group_dir, group_key, title,
            plot_compound_rocs=plot_compound_rocs,
            export_candidate_tables=export_candidate_tables,
            known_target_df=group_known_targets,
        )
        n_pos = int(pd.to_numeric(group_df.get('Is_True_Target', 0), errors='coerce').fillna(0).astype(int).sum()) if not group_df.empty else 0
        group_index_rows.append({
            'Benchmark_Group': group_key,
            'Title': title,
            'Directory': f'Benchmark_{group_key}',
            'Sources_Included': ';'.join(sorted(map(str, group_df['Source'].dropna().unique()))) if 'Source' in group_df.columns else '',
            'N_Compounds': int(group_df['Drug_ID'].nunique()) if 'Drug_ID' in group_df.columns else 0,
            'N_Candidate_Rows': int(group_df.shape[0]),
            'N_Engaged_Known_Target_Rows': n_pos,
        })
    if group_index_rows:
        pd.DataFrame(group_index_rows).to_csv(os.path.join(output_dir, 'Benchmark_Group_Index.csv'), index=False)

    print(f'[Success] Benchmark 图表保存至: {output_dir}/Benchmark_*')


# Backward-compatible alias: older scripts import this name.
generate_benchmark_ablation_outputs = generate_benchmark_outputs

# ---------------------------------------------------------------------
# Backward-compatible wrappers used by older scripts.
# ---------------------------------------------------------------------
def plot_benchmark_summary(benchmark_df, output_dir):
    """兼容旧接口：只画单指标 true target rank 图。新流程建议用 generate_benchmark_outputs。"""
    if benchmark_df is None or benchmark_df.empty:
        return
    df = benchmark_df.copy()
    # 将 benchmark table 视作候选阳性子集，不能用于 ROC；仅保留 rank 图。
    if 'Is_True_Target' not in df.columns:
        df['Is_True_Target'] = 1
    group_name = 'Both' if len(set(df.get('Source', pd.Series(['Both'])))) > 1 else str(df.get('Source', pd.Series(['Both'])).iloc[0])
    specs = _single_feature_specs(df, group_name)
    true_df = _true_target_df(df)
    _ensure_dir(output_dir)
    _plot_rank_comparison(true_df, specs, output_dir, 'Single_Feature', 'Single features')


def plot_feature_auc_curves_by_source(candidate_df, output_dir):
    """兼容旧接口：现在调用完整 benchmark 输出。"""
    generate_benchmark_outputs(candidate_df, output_dir)



def _safe_quantile_upper(values, q=0.95, min_upper=1.0):
    """Return a robust upper y-limit for zoomed count plots."""
    vals = pd.to_numeric(pd.Series(values), errors='coerce').replace([np.inf, -np.inf], np.nan).dropna()
    if vals.empty:
        return min_upper
    upper = float(vals.quantile(q))
    maxv = float(vals.max())
    if not np.isfinite(upper) or upper <= 0:
        upper = min_upper
    # Avoid hiding everything when all values are identical.
    if upper < min_upper:
        upper = min_upper
    if np.isclose(upper, maxv):
        return maxv * 1.10 if maxv > 0 else min_upper
    return upper * 1.10


def _collect_metric_outliers(df, metric_cols, group_cols=None, q=0.95):
    """Collect rows above the per-metric q quantile for audit tables."""
    if df is None or df.empty:
        return pd.DataFrame()
    group_cols = group_cols or []
    rows = []
    for metric in metric_cols:
        if metric not in df.columns:
            continue
        vals = pd.to_numeric(df[metric], errors='coerce').replace([np.inf, -np.inf], np.nan)
        valid = vals.dropna()
        if valid.empty:
            continue
        threshold = float(valid.quantile(q))
        mask = vals > threshold
        for _, r in df.loc[mask].iterrows():
            rec = {c: r.get(c, '') for c in group_cols}
            rec.update({
                'Metric': metric,
                'Value': float(pd.to_numeric(r.get(metric), errors='coerce')),
                f'Q{int(q*100)}_Threshold': threshold,
            })
            rows.append(rec)
    return pd.DataFrame(rows)


def _apply_count_axis_mode(ax, y_values, mode='full', q=0.95):
    """Apply full, log/symlog, or zoomed axis treatment to count-like plots.

    All box/count-style plots are constrained to have y >= 0.
    For log-like display, the upper limit is still auto-adjusted from the data.
    """
    vals = pd.to_numeric(pd.Series(y_values), errors='coerce').replace([np.inf, -np.inf], np.nan).dropna()
    maxv = float(vals.max()) if len(vals) else 1.0
    if not np.isfinite(maxv) or maxv <= 0:
        maxv = 1.0
    if mode == 'log':
        # symlog keeps zero-count compounds visible while compressing large outliers.
        ax.set_yscale('symlog', linthresh=1)
        # Keep lower bound at 0, but let the upper bound follow the data automatically.
        upper = max(maxv * 1.05, 1.0)
        ax.set_ylim(0, upper)
        ax.set_ylabel(ax.get_ylabel() + ' (symlog scale)' if ax.get_ylabel() else 'Count (symlog scale)')
    elif mode == 'zoomed':
        upper = _safe_quantile_upper(vals, q=q, min_upper=1.0)
        ax.set_ylim(0, upper)
        ax.text(
            0.02, 0.98, f'Zoomed to Q{int(q*100)}',
            transform=ax.transAxes, ha='left', va='top', fontsize=PUB_LABEL_SIZE,
            bbox=dict(boxstyle='round,pad=0.25', fc='white', ec='#bbbbbb', alpha=0.85)
        )
    else:
        upper = max(maxv * 1.05, 1.0)
        ax.set_ylim(0, upper)
    # Explicitly restore y-axis visibility/ticks because some matplotlib+symlog
    # combinations can hide them after style/layout operations.
    ax.yaxis.set_visible(True)
    ax.tick_params(axis='y', left=True, labelleft=True)

def _safe_despine(ax=None, offset=5):
    """Seaborn despine wrapper that is safe for symlog/zoomed axes.

    seaborn.despine(trim=True) can fail with IndexError when matplotlib has no
    usable ticks after symlog or tight y-limit transforms. For these QC plots,
    trimming is cosmetic, so we fall back to trim=False.
    """
    try:
        sns.despine(trim=True, offset=offset, ax=ax)
    except Exception:
        try:
            sns.despine(trim=False, offset=offset, ax=ax)
        except Exception:
            pass



# ---------------------------------------------------------------------
# Network and random-disease plots kept from the previous workflow.
# ---------------------------------------------------------------------

def generate_source_qc_plots(metadata_df, drug_omics_dict, engagement_df, output_dir):
    """Generate source-level QC figures for protein coverage and log2FC distribution.

    Outputs:
      - Source_Protein_Coverage_Summary.csv
      - Source_Protein_Coverage_Venn_Summary.csv
      - Source_Protein_Coverage_Comparison.png/pdf
      - Source_Protein_Coverage_Comparison_Boxplot.png/pdf
      - Source_Protein_Coverage_Comparison_Boxplot_LogScale.png/pdf
      - Source_Protein_Coverage_Comparison_Boxplot_Zoomed95.png/pdf
      - Protein_Coverage_Outlier_Compounds.csv
      - Source_Log2FC_Density.png/pdf
      - InHouse_State_Distribution.csv
      - InHouse_State_Distribution_Pie.png/pdf
      - Public_State_Distribution.csv
      - Public_State_Distribution_Pie.png/pdf
    """
    if metadata_df is None or metadata_df.empty or not drug_omics_dict:
        print('[Warning] No metadata/omics data available for source QC plots.')
        return

    qc_dir = os.path.join(output_dir, 'Source_QC')
    _ensure_dir(qc_dir)

    # -----------------------------
    # 1. Per-compound coverage table
    # -----------------------------
    coverage_rows = []
    fc_rows = []
    quantified_sets = {}

    for _, meta in metadata_df.iterrows():
        drug_id = str(meta.get('Drug_ID', '')).strip()
        compound = str(meta.get('Compound Name', drug_id)).strip()
        source = str(meta.get('Source', '')).strip()
        df = drug_omics_dict.get(drug_id)
        if df is None or df.empty or 'Gene Symbol' not in df.columns:
            continue

        tmp = df.copy()
        tmp['Gene Symbol'] = tmp['Gene Symbol'].astype(str).str.strip()
        tmp = tmp[tmp['Gene Symbol'].ne('')]
        if tmp.empty:
            continue

        quantified_genes = set(tmp['Gene Symbol'].dropna().astype(str))
        quantified_sets.setdefault(source, set()).update(quantified_genes)

        if 'engaged' in tmp.columns:
            engaged_mask = tmp['engaged'].astype(str).str.lower().isin(['true', '1', 'yes', 'y']) | (tmp['engaged'] == True)
        elif 'significant' in tmp.columns:
            engaged_mask = tmp['significant'].astype(str).str.lower().isin(['true', '1', 'yes', 'y']) | (tmp['significant'] == True)
        else:
            engaged_mask = pd.Series(False, index=tmp.index)
        engaged_genes = set(tmp.loc[engaged_mask, 'Gene Symbol'].dropna().astype(str))

        coverage_rows.append({
            'Drug_ID': drug_id,
            'Compound': compound,
            'Source': source,
            'Quantified_Proteins': int(len(quantified_genes)),
            'Engaged_Proteins': int(len(engaged_genes)),
        })

        if 'log2_FC' in tmp.columns:
            fcs = pd.to_numeric(tmp['log2_FC'], errors='coerce').replace([np.inf, -np.inf], np.nan).dropna()
            if len(fcs) > 0:
                fc_rows.append(pd.DataFrame({
                    'Drug_ID': drug_id,
                    'Compound': compound,
                    'Source': source,
                    'log2FC': fcs.values,
                }))

    coverage_df = pd.DataFrame(coverage_rows)
    if coverage_df.empty:
        print('[Warning] Source coverage table is empty; skipping source QC plots.')
        return
    coverage_df.to_csv(os.path.join(qc_dir, 'Source_Protein_Coverage_Summary.csv'), index=False)

    fc_df = pd.concat(fc_rows, ignore_index=True) if fc_rows else pd.DataFrame(columns=['Drug_ID', 'Compound', 'Source', 'log2FC'])
    if not fc_df.empty:
        fc_df.to_csv(os.path.join(qc_dir, 'Source_Log2FC_Distribution_Long.csv'), index=False)

    # Fixed order and colors for source comparison.
    source_order = [s for s in [SOURCE_INHOUSE, SOURCE_PUBLIC_LYSATE, SOURCE_PUBLIC_CELL] if s in set(coverage_df['Source'])]
    source_order += [s for s in coverage_df['Source'].dropna().unique().tolist() if s not in source_order]
    source_palette = {
        SOURCE_INHOUSE: '#D62728',
        SOURCE_PUBLIC_LYSATE: '#1F77B4',
        SOURCE_PUBLIC_CELL: '#2CA02C',
    }
    for s in source_order:
        source_palette.setdefault(s, '#6C757D')

    # -----------------------------
    # 1b. Compound development-state pie charts for In-house and Public
    # -----------------------------
    def _find_state_col(df):
        if df is None or df.empty:
            return None
        for c in df.columns:
            key = re.sub(r"[\s_\-:/()]+", "", str(c).strip().lower())
            if key in {'publicstate', 'publicdevelopmentstate', 'developmentstate', 'clinicalstate', 'clinicalphase', 'phase', 'state'}:
                return c
        for c in df.columns:
            s = str(c).strip().lower()
            if ('public' in s and 'state' in s) or ('development' in s and 'state' in s):
                return c
        return None

    def _make_autopct_from_values(values):
        total = float(sum(values))
        def _autopct(_pct):
            count = int(round(_pct * total / 100.0))
            return f'{count}' if count > 0 else ''
        return _autopct

    def _plot_state_pie(meta_sub, source_label, stem_name, title_text):
        if meta_sub is None or meta_sub.empty:
            print(f'[Warning] No metadata for {source_label}; skipping state pie chart.')
            return
        state_col = _find_state_col(meta_sub)
        if state_col is None:
            print(f'[Warning] State column not found for {source_label}; skipping state pie chart.')
            return
        state = meta_sub[state_col].fillna('').astype(str).str.strip()
        state = state[state.ne('')]
        if len(state) == 0:
            print(f'[Warning] State column for {source_label} exists but all values are empty; skipping state pie chart.')
            return
        state_counts = state.value_counts().sort_values(ascending=False)
        pie_df = state_counts.rename_axis('Public_State').reset_index(name='Count')
        pie_df['Percentage'] = pie_df['Count'] / pie_df['Count'].sum() * 100.0
        pie_df.to_csv(os.path.join(qc_dir, f'{stem_name}_State_Distribution.csv'), index=False)

        plt.figure(figsize=(7.2, 6.8))
        colors = sns.color_palette('Set2', n_colors=len(pie_df))
        plt.pie(
            pie_df['Count'],
            labels=pie_df['Public_State'],
            autopct=_make_autopct_from_values(pie_df['Count'].tolist()),
            startangle=90,
            counterclock=False,
            colors=colors,
            wedgeprops={'linewidth': 1, 'edgecolor': 'white'},
        )
        plt.title(title_text, fontweight='bold')
        plt.tight_layout()
        pie_png = os.path.join(qc_dir, f'{stem_name}_State_Distribution_Pie.png')
        plt.savefig(pie_png, dpi=300, bbox_inches='tight')
        plt.savefig(os.path.join(qc_dir, f'{stem_name}_State_Distribution_Pie.pdf'), bbox_inches='tight')
        plt.close()
        print(f'[Success] {source_label} state pie chart saved to: {pie_png}')

    if metadata_df is not None and not metadata_df.empty:
        inhouse_meta = metadata_df[metadata_df['Source'].astype(str).eq(SOURCE_INHOUSE)].copy() if 'Source' in metadata_df.columns else pd.DataFrame()
        public_meta = metadata_df[metadata_df['Source'].astype(str).map(_is_public_pisa_source)].copy() if 'Source' in metadata_df.columns else pd.DataFrame()
        _plot_state_pie(inhouse_meta, 'In-house', 'InHouse', 'In-house iTSA compounds by development state')
        _plot_state_pie(public_meta, 'Public PISA', 'Public_PISA', 'Public PISA compounds by development state')

    # -----------------------------
    # 2. Coverage figure: split violins + Venn
    # -----------------------------
    set_pub_theme(style='ticks', font_scale=1.0)
    fig, axes = plt.subplots(1, 3, figsize=(18, 5.8), gridspec_kw={'width_ratios': [1.1, 1.1, 1.2]})

    def _split_violin(ax, y_col, title, ylabel):
        plot_df = coverage_df.copy()
        plot_df['Metric'] = title
        n_sources = plot_df['Source'].nunique()
        if n_sources == 2:
            sns.violinplot(
                data=plot_df, x='Metric', y=y_col, hue='Source', hue_order=source_order,
                split=True, inner='quartile', cut=0, linewidth=1.3,
                palette={k: source_palette[k] for k in source_order}, ax=ax
            )
            sns.stripplot(
                data=plot_df, x='Metric', y=y_col, hue='Source', hue_order=source_order,
                dodge=True, color='black', size=3.5, alpha=0.55, jitter=0.10, ax=ax, legend=False
            )
            handles, labels = ax.get_legend_handles_labels()
            if handles:
                ax.legend(handles[:len(source_order)], labels[:len(source_order)], title='Source', frameon=True, loc='best')
        else:
            sns.violinplot(data=plot_df, x='Source', y=y_col, order=source_order, inner='quartile', cut=0,
                           linewidth=1.3, palette=source_palette, ax=ax)
            sns.stripplot(data=plot_df, x='Source', y=y_col, order=source_order, color='black', size=3.5,
                          alpha=0.55, jitter=0.15, ax=ax)
            ax.get_legend().remove() if ax.get_legend() is not None else None
        ax.set_title(title, fontweight='bold')
        ax.set_xlabel('')
        ax.set_ylabel(ylabel, fontweight='bold')
        ax.tick_params(axis='x', rotation=0)

    _split_violin(axes[0], 'Quantified_Proteins', 'Quantified proteins per compound', 'Number of proteins')
    _split_violin(axes[1], 'Engaged_Proteins', 'Engaged proteins per compound', 'Number of proteins')

    # Venn panel. Prefer matplotlib-venn if available; otherwise draw a simple two-circle Venn.
    ax = axes[2]
    set_in = quantified_sets.get(SOURCE_INHOUSE, set())
    set_pub = set().union(*(quantified_sets.get(src, set()) for src in PUBLIC_PISA_SOURCES))
    only_in = len(set_in - set_pub)
    only_pub = len(set_pub - set_in)
    inter = len(set_in & set_pub)
    union = len(set_in | set_pub)
    venn_summary = pd.DataFrame([{
        'InHouse_Quantified_Union': len(set_in),
        'Public_Quantified_Union': len(set_pub),
        'Intersection': inter,
        'InHouse_Only': only_in,
        'Public_Only': only_pub,
        'Union': union,
        'Jaccard_Index': inter / union if union else np.nan,
    }])
    venn_summary.to_csv(os.path.join(qc_dir, 'Source_Protein_Coverage_Venn_Summary.csv'), index=False)

    if set_in and set_pub:
        try:
            from matplotlib_venn import venn2
            v = venn2(subsets=(only_in, only_pub, inter), set_labels=('In-house', 'Public'), ax=ax)
            if v.get_patch_by_id('10'):
                v.get_patch_by_id('10').set_color(source_palette.get(SOURCE_INHOUSE, '#D62728'))
                v.get_patch_by_id('10').set_alpha(0.45)
            if v.get_patch_by_id('01'):
                v.get_patch_by_id('01').set_color(source_palette.get(SOURCE_PUBLIC_LYSATE, '#1F77B4'))
                v.get_patch_by_id('01').set_alpha(0.45)
            if v.get_patch_by_id('11'):
                v.get_patch_by_id('11').set_color('#9467BD')
                v.get_patch_by_id('11').set_alpha(0.50)
        except Exception:
            from matplotlib.patches import Circle
            ax.set_aspect('equal')
            ax.add_patch(Circle((0.43, 0.52), 0.31, color=source_palette.get(SOURCE_INHOUSE, '#D62728'), alpha=0.35))
            ax.add_patch(Circle((0.63, 0.52), 0.31, color=source_palette.get(SOURCE_PUBLIC_LYSATE, '#1F77B4'), alpha=0.35))
            ax.text(0.28, 0.52, f'{only_in}', ha='center', va='center', fontsize=PUB_TITLE_SIZE, fontweight='bold')
            ax.text(0.53, 0.52, f'{inter}', ha='center', va='center', fontsize=PUB_TITLE_SIZE, fontweight='bold')
            ax.text(0.78, 0.52, f'{only_pub}', ha='center', va='center', fontsize=PUB_TITLE_SIZE, fontweight='bold')
            ax.text(0.28, 0.16, 'In-house', ha='center', va='center', fontsize=PUB_LABEL_SIZE)
            ax.text(0.78, 0.16, 'Public', ha='center', va='center', fontsize=PUB_LABEL_SIZE)
            ax.set_xlim(0, 1)
            ax.set_ylim(0, 1)
            ax.axis('off')
    else:
        ax.text(0.5, 0.55, 'Venn requires both\nIn-house and Public data', ha='center', va='center', fontsize=PUB_LABEL_SIZE)
        ax.text(0.5, 0.35, f'In-house: {len(set_in)} proteins\nPublic: {len(set_pub)} proteins',
                ha='center', va='center', fontsize=PUB_LABEL_SIZE)
        ax.axis('off')
    ax.set_title('Quantified protein overlap', fontweight='bold')

    fig.suptitle('Protein coverage comparison between In-house iTSA and Public PISA lysate',
                 fontsize=PUB_TITLE_SIZE, fontweight='bold', y=1.03)
    sns.despine(trim=True, offset=5, ax=axes[0])
    sns.despine(trim=True, offset=5, ax=axes[1])
    plt.tight_layout()
    fig_path = os.path.join(qc_dir, 'Source_Protein_Coverage_Comparison.png')
    plt.savefig(fig_path, dpi=300, bbox_inches='tight')
    plt.savefig(os.path.join(qc_dir, 'Source_Protein_Coverage_Comparison.pdf'), bbox_inches='tight')
    plt.close()
    print(f'[Success] Source protein coverage figure saved to: {fig_path}')

    # -----------------------------
    # 2b. Coverage figure: boxplots + Venn
    # -----------------------------
    coverage_outliers = _collect_metric_outliers(
        coverage_df,
        metric_cols=['Quantified_Proteins', 'Engaged_Proteins'],
        group_cols=['Drug_ID', 'Compound', 'Source'],
        q=0.95,
    )
    if not coverage_outliers.empty:
        coverage_outliers.to_csv(os.path.join(qc_dir, 'Protein_Coverage_Outlier_Compounds.csv'), index=False)

    def _draw_coverage_boxplot_figure(mode='full', filename_suffix=''):
        set_pub_theme(style='ticks', font_scale=1.0)
        fig_box, axes_box = plt.subplots(1, 3, figsize=(18, 5.8), gridspec_kw={'width_ratios': [1.1, 1.1, 1.2]})

        def _boxplot_panel(ax, y_col, title, ylabel):
            plot_df = coverage_df.copy()
            sns.boxplot(data=plot_df, x='Source', y=y_col, order=source_order, palette=source_palette,
                        width=0.55, fliersize=0, linewidth=1.3, ax=ax)
            sns.stripplot(data=plot_df, x='Source', y=y_col, order=source_order, color='black', size=3.5,
                          alpha=0.55, jitter=0.12, ax=ax)
            ax.set_title(title, fontweight='bold')
            ax.set_xlabel('')
            ax.set_ylabel(ylabel, fontweight='bold')
            ax.tick_params(axis='x', rotation=10)
            _apply_count_axis_mode(ax, plot_df[y_col], mode=mode, q=0.95)

        _boxplot_panel(axes_box[0], 'Quantified_Proteins', 'Quantified proteins per compound', 'Number of proteins')
        _boxplot_panel(axes_box[1], 'Engaged_Proteins', 'Engaged proteins per compound', 'Number of proteins')
        # Make sure the left panel always shows the y-axis and label.
        axes_box[0].yaxis.set_visible(True)
        axes_box[0].tick_params(axis='y', left=True, labelleft=True)
        axes_box[0].set_ylabel('Number of proteins' + (' (symlog scale)' if mode == 'log' else ''), fontweight='bold')

        # Reuse Venn summary numbers for boxplot versions
        axb = axes_box[2]
        if set_in and set_pub:
            try:
                from matplotlib_venn import venn2
                vb = venn2(subsets=(only_in, only_pub, inter), set_labels=('In-house', 'Public'), ax=axb)
                if vb.get_patch_by_id('10'):
                    vb.get_patch_by_id('10').set_color(source_palette.get(SOURCE_INHOUSE, '#D62728'))
                    vb.get_patch_by_id('10').set_alpha(0.45)
                if vb.get_patch_by_id('01'):
                    vb.get_patch_by_id('01').set_color(source_palette.get(SOURCE_PUBLIC_LYSATE, '#1F77B4'))
                    vb.get_patch_by_id('01').set_alpha(0.45)
                if vb.get_patch_by_id('11'):
                    vb.get_patch_by_id('11').set_color('#9467BD')
                    vb.get_patch_by_id('11').set_alpha(0.50)
            except Exception:
                from matplotlib.patches import Circle
                axb.set_aspect('equal')
                axb.add_patch(Circle((0.43, 0.52), 0.31, color=source_palette.get(SOURCE_INHOUSE, '#D62728'), alpha=0.35))
                axb.add_patch(Circle((0.63, 0.52), 0.31, color=source_palette.get(SOURCE_PUBLIC_LYSATE, '#1F77B4'), alpha=0.35))
                axb.text(0.28, 0.52, f'{only_in}', ha='center', va='center', fontsize=PUB_TITLE_SIZE, fontweight='bold')
                axb.text(0.53, 0.52, f'{inter}', ha='center', va='center', fontsize=PUB_TITLE_SIZE, fontweight='bold')
                axb.text(0.78, 0.52, f'{only_pub}', ha='center', va='center', fontsize=PUB_TITLE_SIZE, fontweight='bold')
                axb.text(0.28, 0.16, 'In-house', ha='center', va='center', fontsize=PUB_LABEL_SIZE)
                axb.text(0.78, 0.16, 'Public', ha='center', va='center', fontsize=PUB_LABEL_SIZE)
                axb.set_xlim(0, 1)
                axb.set_ylim(0, 1)
                axb.axis('off')
        else:
            axb.text(0.5, 0.55, 'Venn requires both\nIn-house and Public data', ha='center', va='center', fontsize=PUB_LABEL_SIZE)
            axb.text(0.5, 0.35, f'In-house: {len(set_in)} proteins\nPublic: {len(set_pub)} proteins',
                    ha='center', va='center', fontsize=PUB_LABEL_SIZE)
            axb.axis('off')
        axb.set_title('Quantified protein overlap', fontweight='bold')

        mode_title = {'full': 'full scale', 'log': 'symlog y-axis', 'zoomed': 'zoomed to Q95'}.get(mode, mode)
        fig_box.suptitle(
            f'Protein coverage comparison between In-house iTSA and Public PISA lysate ({mode_title})',
            fontsize=PUB_TITLE_SIZE, fontweight='bold', y=1.03
        )
        _safe_despine(ax=axes_box[0], offset=5)
        _safe_despine(ax=axes_box[1], offset=5)
        plt.tight_layout()
        fig_box_path = os.path.join(qc_dir, f'Source_Protein_Coverage_Comparison_Boxplot{filename_suffix}.png')
        plt.savefig(fig_box_path, dpi=300, bbox_inches='tight')
        plt.savefig(os.path.join(qc_dir, f'Source_Protein_Coverage_Comparison_Boxplot{filename_suffix}.pdf'), bbox_inches='tight')
        plt.close()
        print(f'[Success] Source protein coverage boxplot figure saved to: {fig_box_path}')

    _draw_coverage_boxplot_figure(mode='full', filename_suffix='')
    _draw_coverage_boxplot_figure(mode='log', filename_suffix='_LogScale')
    _draw_coverage_boxplot_figure(mode='zoomed', filename_suffix='_Zoomed95')

    # -----------------------------
    # 3. log2FC distribution by source (dense histogram, x-range limited to -2 to 2)
    # -----------------------------
    if fc_df.empty:
        print('[Warning] log2FC distribution table is empty; skipping density plot.')
        return

    plt.figure(figsize=(8.8, 6.2))
    set_pub_theme(style='ticks', font_scale=1.0)
    plotted = False
    bins = np.linspace(-2, 2, 121)
    for src in source_order:
        vals = pd.to_numeric(fc_df.loc[fc_df['Source'] == src, 'log2FC'], errors='coerce').replace([np.inf, -np.inf], np.nan).dropna()
        vals = vals[(vals >= -2) & (vals <= 2)]
        if len(vals) == 0:
            continue
        color = source_palette.get(src, '#6C757D')
        label = src
        sns.histplot(vals, bins=bins, stat='count', element='bars', fill=True, alpha=0.35,
                     color=color, label=label)
        plotted = True
    if not plotted:
        plt.close()
        return
    plt.axvline(0, color='#333333', linewidth=1.2, linestyle='--')
    plt.xlim(-2, 2)
    plt.xlabel('log2FC', fontweight='bold')
    plt.ylabel('Count', fontweight='bold')
    plt.title('Distribution of thermal stability changes by source', fontweight='bold')
    plt.legend(title='Source', frameon=True)
    sns.despine(trim=True, offset=5)
    plt.tight_layout()
    fc_fig_path = os.path.join(qc_dir, 'Source_Log2FC_Density.png')
    plt.savefig(fc_fig_path, dpi=300, bbox_inches='tight')
    plt.savefig(os.path.join(qc_dir, 'Source_Log2FC_Density.pdf'), bbox_inches='tight')
    plt.close()
    print(f'[Success] Source log2FC density figure saved to: {fc_fig_path}')



def generate_kg_and_subnetwork_summary(df_kg, graph_results, metadata_df, output_dir):
    """Write KG node/edge statistics and subnetwork size distribution summaries/plots."""
    stats_dir = os.path.join(output_dir, 'Network_QC')
    _ensure_dir(stats_dir)

    # -----------------------------
    # 1. Knowledge graph node/edge statistics table
    # -----------------------------
    rows = []
    if df_kg is not None and not df_kg.empty:
        x_nodes = df_kg[['x_name']].rename(columns={'x_name': 'node'}).dropna() if 'x_name' in df_kg.columns else pd.DataFrame(columns=['node'])
        y_nodes = df_kg[['y_name']].rename(columns={'y_name': 'node'}).dropna() if 'y_name' in df_kg.columns else pd.DataFrame(columns=['node'])
        all_nodes = pd.concat([x_nodes, y_nodes], ignore_index=True).drop_duplicates()
        rows.append({'Section': 'Overall', 'Item': 'Unique nodes', 'Count': int(all_nodes.shape[0])})
        rows.append({'Section': 'Overall', 'Item': 'Edges', 'Count': int(df_kg.shape[0])})

        if {'x_name','x_type','y_name','y_type'}.issubset(df_kg.columns):
            node_types = pd.concat([
                df_kg[['x_name','x_type']].rename(columns={'x_name':'node','x_type':'type'}),
                df_kg[['y_name','y_type']].rename(columns={'y_name':'node','y_type':'type'})
            ], ignore_index=True)
            node_types = node_types.dropna(subset=['node']).copy()
            node_types['type'] = node_types['type'].fillna('NA').astype(str)
            node_types = node_types.drop_duplicates(subset=['node'])
            type_counts = node_types['type'].value_counts().sort_index()
            for k, v in type_counts.items():
                rows.append({'Section': 'Node type', 'Item': str(k), 'Count': int(v)})

            edge_type_pair_counts = df_kg.assign(TypePair=df_kg['x_type'].astype(str) + ' -> ' + df_kg['y_type'].astype(str))['TypePair'].value_counts().sort_index()
            for k, v in edge_type_pair_counts.items():
                rows.append({'Section': 'Edge type pair', 'Item': str(k), 'Count': int(v)})

        if 'relation' in df_kg.columns:
            rel_counts = df_kg['relation'].astype(str).value_counts().sort_index()
            for k, v in rel_counts.items():
                rows.append({'Section': 'Relation', 'Item': str(k), 'Count': int(v)})

    kg_stats_df = pd.DataFrame(rows)
    if not kg_stats_df.empty:
        kg_stats_df.to_csv(os.path.join(stats_dir, 'Knowledge_Graph_Node_Edge_Statistics.csv'), index=False)

    # -----------------------------
    # 2. Subnetwork size summary table
    # -----------------------------
    sub_rows = []
    meta_source = {}
    meta_compound = {}
    if metadata_df is not None and not metadata_df.empty:
        meta_source = metadata_df.set_index('Drug_ID')['Source'].to_dict() if 'Drug_ID' in metadata_df.columns and 'Source' in metadata_df.columns else {}
        meta_compound = metadata_df.set_index('Drug_ID')['Compound Name'].to_dict() if 'Drug_ID' in metadata_df.columns and 'Compound Name' in metadata_df.columns else {}

    for data in (graph_results or []):
        if data is None:
            continue
        drug_id = getattr(data, 'drug_name', '')
        source = meta_source.get(drug_id, '')
        compound = meta_compound.get(drug_id, drug_id)
        # Fallback source inference in case metadata lookup fails.
        if not source:
            if str(drug_id).endswith('_Public_PISA_cell'):
                source = SOURCE_PUBLIC_CELL
            elif str(drug_id).endswith('_Public_PISA_lysate'):
                source = SOURCE_PUBLIC_LYSATE
            else:
                source = SOURCE_INHOUSE
        if compound == drug_id and str(drug_id).endswith('_Public_PISA_cell'):
            compound = str(drug_id).replace('_Public_PISA_cell', '')
        if compound == drug_id and str(drug_id).endswith('_Public_PISA_lysate'):
            compound = str(drug_id).replace('_Public_PISA_lysate', '')
        n_nodes = int(len(getattr(data, 'node_names', [])))
        edge_index = getattr(data, 'edge_index', None)
        if edge_index is None:
            n_edges = 0
        else:
            try:
                n_edges = int(edge_index.shape[1] / 2)
            except Exception:
                n_edges = 0
        sub_rows.append({'Drug_ID': drug_id, 'Compound': compound, 'Source': source, 'Subnetwork_Nodes': n_nodes, 'Subnetwork_Edges': n_edges})

    sub_df = pd.DataFrame(sub_rows)
    if sub_df.empty:
        return
    # Keep expected source labels after recovery.
    sub_df['Source'] = sub_df['Source'].fillna('').astype(str).str.strip()
    sub_df = sub_df[sub_df['Source'].isin([SOURCE_INHOUSE, SOURCE_PUBLIC_LYSATE, SOURCE_PUBLIC_CELL])].copy()
    if sub_df.empty:
        return
    sub_df.to_csv(os.path.join(stats_dir, 'Subnetwork_Size_Summary.csv'), index=False)

    source_order = [s for s in [SOURCE_INHOUSE, SOURCE_PUBLIC_LYSATE, SOURCE_PUBLIC_CELL] if s in set(sub_df['Source'])]
    source_order += [s for s in sub_df['Source'].dropna().unique().tolist() if s not in source_order]
    source_palette = {SOURCE_INHOUSE: '#D62728', SOURCE_PUBLIC_LYSATE: '#1F77B4', SOURCE_PUBLIC_CELL: '#2CA02C'}
    for s in source_order:
        source_palette.setdefault(s, '#6C757D')

    # Summary stats table
    summary_rows = []
    for src, g in sub_df.groupby('Source'):
        for metric in ['Subnetwork_Nodes', 'Subnetwork_Edges']:
            vals = pd.to_numeric(g[metric], errors='coerce').dropna()
            if len(vals) == 0:
                continue
            summary_rows.append({'Source': src, 'Metric': metric, 'N_Compounds': int(len(vals)), 'Median': float(vals.median()), 'Mean': float(vals.mean()), 'Min': float(vals.min()), 'Max': float(vals.max())})
    pd.DataFrame(summary_rows).to_csv(os.path.join(stats_dir, 'Subnetwork_Size_Summary_By_Source.csv'), index=False)

    sub_outliers = _collect_metric_outliers(
        sub_df,
        metric_cols=['Subnetwork_Nodes', 'Subnetwork_Edges'],
        group_cols=['Drug_ID', 'Compound', 'Source'],
        q=0.95,
    )
    if not sub_outliers.empty:
        sub_outliers.to_csv(os.path.join(stats_dir, 'Subnetwork_Size_Outlier_Compounds.csv'), index=False)

    def _subnet_plot(kind='violin', axis_mode='full', filename_suffix=''):
        set_pub_theme(style='ticks', font_scale=1.0)
        fig, axes = plt.subplots(1, 2, figsize=(12.5, 5.6))
        metrics = [('Subnetwork_Nodes', 'Subnetwork nodes'), ('Subnetwork_Edges', 'Subnetwork edges')]
        for ax, (col, title) in zip(axes, metrics):
            if kind == 'violin':
                sns.violinplot(data=sub_df, x='Source', y=col, order=source_order, palette=source_palette,
                               inner='quartile', cut=0, linewidth=1.3, ax=ax)
            else:
                sns.boxplot(data=sub_df, x='Source', y=col, order=source_order, palette=source_palette,
                            width=0.55, fliersize=0, linewidth=1.3, ax=ax)
            sns.stripplot(data=sub_df, x='Source', y=col, order=source_order, color='black', size=3.5,
                          alpha=0.55, jitter=0.15, ax=ax)
            ax.set_title(title, fontweight='bold')
            ax.set_xlabel('')
            ax.set_ylabel('Count', fontweight='bold')
            ax.tick_params(axis='x', rotation=10)
            _apply_count_axis_mode(ax, sub_df[col], mode=axis_mode, q=0.95)
            _safe_despine(ax=ax, offset=5)

        mode_title = {'full': 'full scale', 'log': 'symlog y-axis', 'zoomed': 'zoomed to Q95'}.get(axis_mode, axis_mode)
        fig.suptitle(
            f'Distribution of compound-specific subnetwork sizes ({mode_title})',
            fontsize=PUB_TITLE_SIZE, fontweight='bold', y=1.03
        )
        plt.tight_layout()
        out_png = os.path.join(stats_dir, f'Subnetwork_Size_Distribution_{kind.capitalize()}{filename_suffix}.png')
        out_pdf = os.path.join(stats_dir, f'Subnetwork_Size_Distribution_{kind.capitalize()}{filename_suffix}.pdf')
        plt.savefig(out_png, dpi=300, bbox_inches='tight')
        plt.savefig(out_pdf, bbox_inches='tight')
        plt.close()

    _subnet_plot('violin', axis_mode='full', filename_suffix='')
    _subnet_plot('boxplot', axis_mode='full', filename_suffix='')
    _subnet_plot('boxplot', axis_mode='log', filename_suffix='_LogScale')
    _subnet_plot('boxplot', axis_mode='zoomed', filename_suffix='_Zoomed95')


def _compact_cluster_centers(cluster_labels, spacing=0.42):
    """Return very compact, non-ring anchor positions for node clusters.

    The anchors are packed in a small golden-angle disk rather than on an
    inner/outer circle. This helps keep proteins in the same cluster
    close while avoiding a network-pharmacology-like radial layout.
    """
    labels = list(cluster_labels or [])
    centers = {}
    if not labels:
        return centers
    golden_angle = np.pi * (3.0 - np.sqrt(5.0))
    for i, cl in enumerate(labels):
        radius = 0.0 if i == 0 else spacing * np.sqrt(i)
        theta = 0.35 + i * golden_angle
        centers[cl] = (radius * np.cos(theta), radius * np.sin(theta))
    return centers


def _shorten_edge_lengths(pos, edges, nodes, n_iter=80, alpha=0.030):
    """Post-process a layout by shortening visible edges while preserving shape.

    This is a mild Laplacian smoothing step applied only to visible protein
    nodes. It reduces total edge length in dense manuscript figures without
    reintroducing a disease-centered radial layout.
    """
    if not pos or not edges:
        return pos
    node_set = set(nodes or [])
    edge_list = [(a, b) for a, b in edges if a in node_set and b in node_set and a in pos and b in pos and a != b]
    if not edge_list:
        return pos
    arr = {n: np.array(pos[n], dtype=float) for n in pos if n in node_set}
    for _ in range(int(n_iter)):
        delta = {n: np.zeros(2, dtype=float) for n in arr}
        deg = {n: 0 for n in arr}
        for a, b in edge_list:
            mid = 0.5 * (arr[a] + arr[b])
            delta[a] += (mid - arr[a])
            delta[b] += (mid - arr[b])
            deg[a] += 1
            deg[b] += 1
        for n in arr:
            if deg[n] > 0:
                arr[n] += alpha * delta[n] / max(deg[n], 1)
    out = dict(pos)
    vals = np.array(list(arr.values()), dtype=float)
    if vals.size:
        center = vals.mean(axis=0)
        for n, v in arr.items():
            out[n] = tuple(map(float, v - center))
    return out


def _pagerank_value_map(node_names, x_feats, ranks_df=None):
    """Map node labels to PageRank values, preferring candidate table values."""
    pr = {}
    if ranks_df is not None and isinstance(ranks_df, pd.DataFrame) and not ranks_df.empty:
        gene_col = 'Gene' if 'Gene' in ranks_df.columns else ('Gene Symbol' if 'Gene Symbol' in ranks_df.columns else None)
        score_col = 'DiseaseWeighted_PageRank' if 'DiseaseWeighted_PageRank' in ranks_df.columns else ('PageRank' if 'PageRank' in ranks_df.columns else None)
        if gene_col and score_col:
            tmp = ranks_df[[gene_col, score_col]].copy()
            tmp[score_col] = pd.to_numeric(tmp[score_col], errors='coerce')
            for _, row in tmp.dropna(subset=[score_col]).iterrows():
                pr[str(row[gene_col])] = float(row[score_col])
    try:
        for i, n in enumerate(node_names):
            if n not in pr and x_feats is not None and x_feats.shape[1] > 6:
                val = float(x_feats[i, 6])
                if np.isfinite(val):
                    pr[n] = val
    except Exception:
        pass
    return pr


def _pagerank_radius_map(protein_nodes, pagerank_map, max_radius):
    """Scale protein node radii linearly with PageRank.

    The highest-PageRank protein keeps the previous maximum node radius. Lower
    PageRank proteins are assigned proportionally smaller radii; no square-root
    transform is applied.
    """
    nodes = list(protein_nodes or [])
    if not nodes:
        return {}
    vals = np.array([float(pagerank_map.get(n, 0.0) or 0.0) for n in nodes], dtype=float)
    vals[~np.isfinite(vals)] = 0.0
    vmin, vmax = float(np.min(vals)), float(np.max(vals))
    min_radius = max_radius * 0.35
    if vmax <= vmin + 1e-15:
        # If PageRank is degenerate, use an intermediate size rather than
        # pretending all nodes are maximum-priority.
        return {n: max_radius * 0.70 for n in nodes}
    out = {}
    for n, v in zip(nodes, vals):
        z = max(0.0, (float(v) - vmin) / (vmax - vmin))
        out[n] = float(min_radius + (max_radius - min_radius) * z)
    return out


def _safe_edge_score_value(x, default=1.0):
    """Return a finite, non-negative interaction confidence score for plotting."""
    try:
        v = float(x)
    except Exception:
        return float(default)
    if not np.isfinite(v):
        return float(default)
    return float(max(v, 0.0))


def _normalise_edge_scores(edge_records):
    """Add a robust 0-1 normalized score to edge records for visual styling."""
    records = list(edge_records or [])
    if not records:
        return records
    vals = np.array([_safe_edge_score_value(r.get('score', 1.0)) for r in records], dtype=float)
    vals[~np.isfinite(vals)] = 0.0
    if vals.size == 0:
        return records
    lo = float(np.percentile(vals, 5))
    hi = float(np.percentile(vals, 95))
    if hi <= lo + 1e-12:
        hi = float(np.max(vals))
        lo = float(np.min(vals))
    for rec, v in zip(records, vals):
        if hi <= lo + 1e-12:
            z = 0.55
        else:
            z = (float(v) - lo) / (hi - lo)
        rec['viz_score'] = float(np.clip(z, 0.0, 1.0))
        rec['weight'] = max(float(v), 1e-6)
    return records


def _visible_protein_edge_records(node_names, edge_index, edge_attr=None, disease=None):
    """Return de-duplicated visible protein-protein edges with confidence scores.

    PyG stores both directions of each undirected KG edge.  This helper collapses
    them into one undirected plotting edge and removes disease-hub edges from
    the publication figure while retaining disease-aware scores upstream.
    """
    node_names = list(node_names or [])
    if edge_index is None:
        return []
    edge_arr = np.asarray(edge_index)
    if edge_arr.ndim != 2 or edge_arr.shape[0] != 2:
        return []
    if edge_attr is not None:
        attr_arr = np.asarray(edge_attr)
        if attr_arr.ndim > 1:
            attr_arr = attr_arr.reshape(attr_arr.shape[0], -1)[:, 0]
    else:
        attr_arr = None

    by_key = {}
    for j in range(edge_arr.shape[1]):
        try:
            src, dst = int(edge_arr[0, j]), int(edge_arr[1, j])
        except Exception:
            continue
        if src < 0 or dst < 0 or src >= len(node_names) or dst >= len(node_names):
            continue
        a, b = node_names[src], node_names[dst]
        if a == b or a == disease or b == disease:
            continue
        key = tuple(sorted((str(a), str(b))))
        score = 1.0
        if attr_arr is not None and j < len(attr_arr):
            score = _safe_edge_score_value(attr_arr[j], default=1.0)
        prev = by_key.get(key)
        if prev is None or score > prev['score']:
            by_key[key] = {'a': key[0], 'b': key[1], 'score': score}
    return _normalise_edge_scores(list(by_key.values()))


def _build_visible_protein_graph(protein_nodes, edge_records):
    """Build the plotted protein-only graph from de-duplicated edge records."""
    G = nx.Graph() if nx is not None else None
    if G is None:
        return None
    G.add_nodes_from([str(n) for n in (protein_nodes or [])])
    for rec in edge_records or []:
        a, b = rec.get('a'), rec.get('b')
        if a not in G or b not in G or a == b:
            continue
        G.add_edge(a, b, score=float(rec.get('score', 1.0)),
                   viz_score=float(rec.get('viz_score', 0.55)),
                   weight=max(float(rec.get('score', 1.0)), 1e-6))
    return G


def _fallback_topology_communities(nodes):
    """Deterministic singleton/community fallback when NetworkX is unavailable."""
    community_map = {}
    communities = []
    for i, n in enumerate(sorted([str(x) for x in (nodes or [])])):
        community_map[n] = i + 1
        communities.append([n])
    return community_map, communities


def _detect_topological_communities(G, max_communities=12):
    """Detect protein communities from PPI/KG topology alone.

    The first pass uses greedy modularity on the visible protein graph, matching
    the topological-network emphasis of the reference paper.  Very
    small disconnected components are retained as their own modules; excess tiny
    modules are merged into an 'other' community for visual readability.
    """
    if nx is None or G is None or len(G.nodes) == 0:
        return _fallback_topology_communities([] if G is None else list(G.nodes))

    if G.number_of_edges() == 0:
        raw_comms = [{n} for n in sorted(G.nodes)]
    else:
        try:
            raw_comms = list(nx.community.greedy_modularity_communities(G, weight='weight'))
        except Exception:
            raw_comms = [set(c) for c in nx.connected_components(G)]

    raw_comms = [set(c) for c in raw_comms if c]
    raw_comms.sort(key=lambda c: (-len(c), sorted(c)[0]))

    # Keep the largest modules distinct; merge very small tail modules into the
    # final visual module to avoid a legend with dozens of entries.
    if max_communities and len(raw_comms) > max_communities:
        kept = raw_comms[:max_communities - 1]
        merged_tail = set().union(*raw_comms[max_communities - 1:])
        raw_comms = kept + [merged_tail]

    community_map = {}
    communities = []
    for idx, comm in enumerate(raw_comms, start=1):
        ordered = sorted(comm)
        communities.append(ordered)
        for n in ordered:
            community_map[n] = idx

    # Defensive: ensure isolated nodes not returned by community algorithm still
    # receive a community id.
    for n in sorted(G.nodes):
        if n not in community_map:
            community_map[n] = len(communities) + 1
            communities.append([n])
    return community_map, communities


def _fallback_topology_layout(nodes, community_map=None, seed=17):
    """Compact deterministic layout used if force-directed layout fails."""
    nodes = [str(n) for n in (nodes or [])]
    if not nodes:
        return {}
    community_map = community_map or {n: 1 for n in nodes}
    grouped = {}
    for n in sorted(nodes):
        grouped.setdefault(community_map.get(n, 999), []).append(n)
    centers = _compact_cluster_centers(sorted(grouped), spacing=0.72)
    pos = {}
    for c, group_nodes in grouped.items():
        cx, cy = centers.get(c, (0.0, 0.0))
        for i, n in enumerate(group_nodes):
            rr = 0.055 + 0.070 * np.sqrt(i)
            th = (i + int(c) * 7) * np.pi * (3.0 - np.sqrt(5.0))
            pos[n] = (float(cx + rr * np.cos(th)), float(cy + rr * np.sin(th)))
    return _rescale_layout(pos, target_extent=3.0)


def _rescale_layout(pos, target_extent=3.0):
    """Recentre and rescale a layout to a stable visual extent."""
    if not pos:
        return pos
    arr = np.array(list(pos.values()), dtype=float)
    if arr.size == 0:
        return pos
    center = arr.mean(axis=0)
    arr2 = arr - center
    max_abs = float(np.max(np.abs(arr2))) if arr2.size else 1.0
    scale = float(target_extent) / max(max_abs, 1e-6)
    out = {}
    for n, xy in pos.items():
        v = (np.array(xy, dtype=float) - center) * scale
        out[n] = (float(v[0]), float(v[1]))
    return out


def _ppi_community_layout(G, community_map, seed=17):
    """Two-level PPI community layout: modules first, proteins second.

    Communities are positioned as meta-nodes using inter-community edge weights;
    nodes inside each community are then arranged locally.  This produces a
    topology-first module view rather than a functional-enrichment anchor layout.
    """
    if nx is None or G is None or len(G.nodes) == 0:
        return {}
    nodes = [str(n) for n in G.nodes]
    if G.number_of_edges() == 0:
        return _fallback_topology_layout(nodes, community_map=community_map, seed=seed)

    rng = np.random.default_rng(seed)
    communities = sorted(set(community_map.get(n, 999) for n in nodes))
    c_graph = nx.Graph()
    c_graph.add_nodes_from(communities)
    for a, b, edata in G.edges(data=True):
        ca = community_map.get(a, 999)
        cb = community_map.get(b, 999)
        if ca == cb:
            continue
        w = float(edata.get('weight', 1.0))
        if c_graph.has_edge(ca, cb):
            c_graph[ca][cb]['weight'] += w
        else:
            c_graph.add_edge(ca, cb, weight=w)

    if len(communities) == 1:
        center_pos = {communities[0]: np.array([0.0, 0.0], dtype=float)}
    elif c_graph.number_of_edges() > 0:
        try:
            center_pos = nx.spring_layout(
                c_graph,
                seed=seed,
                weight='weight',
                k=1.15 / np.sqrt(max(len(communities), 2)),
                iterations=320,
                threshold=1e-4,
            )
        except Exception:
            center_pos = _compact_cluster_centers(communities, spacing=0.95)
    else:
        center_pos = _compact_cluster_centers(communities, spacing=0.95)

    center_pos = {c: np.array(xy, dtype=float) for c, xy in center_pos.items()}
    pos = {}
    for c in communities:
        members = sorted([n for n in nodes if community_map.get(n, 999) == c])
        center = center_pos.get(c, np.zeros(2, dtype=float))
        if len(members) == 1:
            pos[members[0]] = center + rng.normal(0.0, 0.015, size=2)
            continue
        sub = G.subgraph(members).copy()
        try:
            local = nx.spring_layout(
                sub,
                seed=seed + int(c) * 13,
                weight='weight',
                k=0.38 / np.sqrt(max(len(members), 2)),
                iterations=260 if len(members) <= 120 else 190,
                threshold=1e-4,
            )
        except Exception:
            local = _fallback_topology_layout(members, {n: 1 for n in members}, seed=seed + int(c))

        local_arr = np.array(list(local.values()), dtype=float)
        if local_arr.size:
            local_center = local_arr.mean(axis=0)
            max_abs = float(np.max(np.abs(local_arr - local_center)))
        else:
            local_center = np.zeros(2, dtype=float)
            max_abs = 1.0
        module_radius = 0.22 + 0.070 * np.sqrt(len(members))
        for n in members:
            v = (np.array(local[n], dtype=float) - local_center) / max(max_abs, 1e-6)
            pos[n] = center + module_radius * v

    # One global refinement keeps real high-confidence inter-module links short
    # without destroying the community scaffold.
    try:
        pos = nx.spring_layout(
            G,
            pos={n: np.array(pos[n], dtype=float) for n in pos},
            seed=seed,
            weight='weight',
            k=0.18 if len(nodes) <= 180 else 0.13,
            iterations=90,
            threshold=1e-4,
        )
    except Exception:
        pass
    target_extent = 2.7 if len(nodes) <= 180 else (3.3 if len(nodes) <= 360 else 3.9)
    return _rescale_layout({n: tuple(map(float, pos[n])) for n in pos}, target_extent=target_extent)




def _orient_layout_by_pca(pos):
    """Rotate a local layout so its main axis is horizontal for tighter packing."""
    if not pos or len(pos) < 3:
        return pos
    nodes = list(pos.keys())
    arr = np.array([pos[n] for n in nodes], dtype=float)
    arr = arr - arr.mean(axis=0)
    try:
        _vals, vecs = np.linalg.eigh(np.cov(arr.T))
        order = np.argsort(_vals)[::-1]
        vecs = vecs[:, order]
        rot = arr @ vecs
        # Make the broader dimension horizontal when possible.
        width = float(rot[:, 0].max() - rot[:, 0].min())
        height = float(rot[:, 1].max() - rot[:, 1].min())
        if height > width:
            rot = rot[:, ::-1]
        return {n: (float(x), float(y)) for n, (x, y) in zip(nodes, rot)}
    except Exception:
        return pos

def _relax_node_spacing(pos, nodes=None, radius_map=None, min_dist=None, n_iter=160, pad=0.030):
    """Reduce visual collisions while minimally perturbing a PPI layout.

    This is not a cluster anchor.  It is a lightweight label/node-collision
    relaxation step.  Distances are expressed in the same coordinate system as
    the drawn node radii, so the result remains stable after export.
    """
    if not pos:
        return pos
    use_nodes = [str(n) for n in (nodes if nodes is not None else list(pos.keys())) if str(n) in pos]
    if len(use_nodes) <= 1:
        return dict(pos)
    radius_map = radius_map or {}
    arr = {n: np.array(pos[n], dtype=float) for n in use_nodes}
    rng = np.random.default_rng(17)
    for _ in range(int(n_iter)):
        moved = False
        disp = {n: np.zeros(2, dtype=float) for n in use_nodes}
        for i, a in enumerate(use_nodes):
            pa = arr[a]
            ra = float(radius_map.get(a, 0.060))
            for b in use_nodes[i + 1:]:
                pb = arr[b]
                rb = float(radius_map.get(b, 0.060))
                target = float(min_dist) if min_dist is not None else (ra + rb + pad)
                dvec = pb - pa
                dist = float(np.linalg.norm(dvec))
                if dist <= 1e-9:
                    dvec = rng.normal(0.0, 1.0, size=2)
                    dist = float(np.linalg.norm(dvec))
                if dist < target:
                    unit = dvec / max(dist, 1e-9)
                    push = 0.52 * (target - dist) * unit
                    disp[a] -= push
                    disp[b] += push
                    moved = True
        if not moved:
            break
        for n in use_nodes:
            arr[n] += disp[n]
    out = dict(pos)
    for n, v in arr.items():
        out[n] = (float(v[0]), float(v[1]))
    return out


def _component_bounds(pos):
    if not pos:
        return (0.0, 0.0, 0.0, 0.0)
    xs = [float(xy[0]) for xy in pos.values()]
    ys = [float(xy[1]) for xy in pos.values()]
    return min(xs), max(xs), min(ys), max(ys)


def _shift_layout(pos, dx=0.0, dy=0.0):
    return {n: (float(x + dx), float(y + dy)) for n, (x, y) in pos.items()}


def _isolated_grid_layout(nodes, radius_map=None, spacing=None):
    """Pack proteins without visible PPI edges into a compact grid.

    Isolated proteins have no PPI geometry to preserve.  A grid prevents them
    from forming a misleading large circle and stops them from determining the
    force-directed layout of the connected PPI core.
    """
    nodes = [str(n) for n in (nodes or [])]
    if not nodes:
        return {}
    radius_map = radius_map or {}
    if spacing is None:
        max_r = max([float(radius_map.get(n, 0.060)) for n in nodes] + [0.060])
        spacing = max(0.34, 2.85 * max_r)
    n = len(nodes)
    cols = max(1, int(np.ceil(np.sqrt(n * 1.75))))
    pos = {}
    for i, n_name in enumerate(nodes):
        row = i // cols
        col = i % cols
        # Stagger alternate rows slightly.  This uses space more efficiently
        # than a rectangular grid without implying functional clustering.
        x = col * spacing + (0.5 * spacing if row % 2 else 0.0)
        y = -row * spacing
        pos[n_name] = (float(x), float(y))
    return _rescale_layout(pos, target_extent=max(0.42, 0.5 * max(1.0, np.sqrt(len(nodes))) * spacing))


def _layout_connected_ppi_component(G_sub, radius_map=None, seed=17, component_index=0):
    """Layout one connected PPI component using only topology/edge weights."""
    if nx is None or G_sub is None:
        return {}
    nodes = [str(n) for n in G_sub.nodes]
    n = len(nodes)
    if n == 0:
        return {}
    if n == 1 or G_sub.number_of_edges() == 0:
        return {nodes[0]: (0.0, 0.0)} if n == 1 else _isolated_grid_layout(nodes, radius_map=radius_map)

    H = G_sub.copy()
    # Raw KG scores can have a wide dynamic range.  Use the already robustified
    # viz_score for layout weights so high-confidence edges matter without
    # collapsing the component into a knot.
    for a, b, edata in H.edges(data=True):
        z = float(edata.get('viz_score', 0.55))
        H[a][b]['layout_weight'] = 0.35 + 0.75 * np.clip(z, 0.0, 1.0)

    try:
        pos = nx.spring_layout(
            H,
            seed=seed + component_index * 97,
            weight='layout_weight',
            k=1.18 / np.sqrt(max(n, 2)),
            iterations=650 if n <= 120 else 420,
            threshold=1e-5,
        )
    except Exception:
        try:
            pos = nx.kamada_kawai_layout(H, weight='layout_weight')
        except Exception:
            pos = _fallback_topology_layout(nodes, {node: 1 for node in nodes}, seed=seed + component_index)

    pos = _orient_layout_by_pca(pos)

    # Scale each component according to node count, not according to functional
    # clusters.  Dense PPI components get enough physical room for nodes/labels.
    target_extent = 0.42 + 0.23 * np.sqrt(max(n, 1))
    if n >= 25:
        target_extent *= 1.12
    pos = _rescale_layout({str(k): tuple(map(float, v)) for k, v in pos.items()}, target_extent=target_extent)
    local_pad = 0.040 if n <= 80 else 0.030
    pos = _relax_node_spacing(pos, nodes=nodes, radius_map=radius_map, n_iter=180, pad=local_pad)
    return pos


def _pack_layout_blocks(blocks, gap=0.58):
    """Shelf-pack multiple component layouts into a compact rectangular canvas."""
    clean = []
    for block in blocks:
        bpos = block.get('pos', {})
        if not bpos:
            continue
        xmin, xmax, ymin, ymax = _component_bounds(bpos)
        width = max(float(xmax - xmin), 0.25)
        height = max(float(ymax - ymin), 0.25)
        item = dict(block)
        item.update({'xmin': xmin, 'xmax': xmax, 'ymin': ymin, 'ymax': ymax,
                     'width': width, 'height': height, 'area': width * height})
        clean.append(item)
    if not clean:
        return {}

    # Largest real PPI component first, then compact singleton block and minor
    # components.  This fills the canvas rather than placing singletons on a
    # large ring.
    clean.sort(key=lambda b: (int(b.get('priority', 0)), -b['area'], -len(b.get('nodes', []))))
    total_area = sum(b['area'] for b in clean)
    largest_w = max(b['width'] for b in clean)
    target_width = max(largest_w * 1.08, np.sqrt(max(total_area, 1e-6)) * 1.28)

    cur_x, cur_y, row_h = 0.0, 0.0, 0.0
    placed = {}
    for b in clean:
        w, h = b['width'], b['height']
        if cur_x > 0 and (cur_x + w) > target_width:
            cur_x = 0.0
            cur_y += row_h + gap
            row_h = 0.0
        dx = cur_x - b['xmin']
        dy = cur_y - b['ymin']
        placed.update(_shift_layout(b['pos'], dx=dx, dy=dy))
        cur_x += w + gap
        row_h = max(row_h, h)

    # Recentre and flip y so the first shelf appears visually above lower rows.
    if placed:
        arr = np.array(list(placed.values()), dtype=float)
        center = arr.mean(axis=0)
        placed = {n: (float(x - center[0]), float(-(y - center[1]))) for n, (x, y) in placed.items()}
    return placed


def _ppi_component_layout(G, radius_map=None, seed=17):
    """Component-aware PPI-first layout.

    Connected PPI components are laid out independently and then packed.  This
    prevents disconnected/isolated proteins from stretching the force layout
    into a circle with large blank areas, while the position within each
    connected component remains determined by PPI/KG edges.
    """
    if nx is None or G is None or len(G.nodes) == 0:
        return {}
    radius_map = radius_map or {}
    components = [set(c) for c in nx.connected_components(G)] if G.number_of_nodes() else []
    components.sort(key=lambda c: (-G.subgraph(c).number_of_edges(), -len(c), sorted(c)[0]))

    isolated = sorted([next(iter(c)) for c in components if len(c) == 1 and G.degree(next(iter(c))) == 0],
                      key=lambda n: (-float(radius_map.get(str(n), 0.0)), str(n)))
    non_isolated = [c for c in components if not (len(c) == 1 and G.degree(next(iter(c))) == 0)]

    blocks = []
    for idx, comp in enumerate(non_isolated):
        sub = G.subgraph(comp).copy()
        bpos = _layout_connected_ppi_component(sub, radius_map=radius_map, seed=seed, component_index=idx)
        blocks.append({'name': f'component_{idx+1}', 'nodes': sorted(map(str, comp)), 'pos': bpos, 'priority': 0 if idx == 0 else 2})

    if isolated:
        iso_pos = _isolated_grid_layout(isolated, radius_map=radius_map)
        # Place the singleton block near the main component, not on an orbit.
        blocks.append({'name': 'isolated_proteins', 'nodes': isolated, 'pos': iso_pos, 'priority': 1})

    pos = _pack_layout_blocks(blocks, gap=0.62 if len(G.nodes) <= 180 else 0.74)
    # Final collision pass across packed blocks.  This only separates nodes; it
    # does not introduce cluster anchors.
    pos = _relax_node_spacing(pos, nodes=list(G.nodes), radius_map=radius_map,
                              n_iter=90, pad=0.035 if len(G.nodes) <= 180 else 0.028)
    return pos

def _select_backbone_edges(G, edge_records, max_extra_fraction=0.30):
    """Select a readable edge backbone: MST plus high-confidence extra edges."""
    records = list(edge_records or [])
    if nx is None or G is None or not records:
        return set()
    if len(records) <= 90 and len(G.nodes) <= 55:
        return {tuple(sorted((r['a'], r['b']))) for r in records}

    keep = set()
    for component in nx.connected_components(G):
        sub = G.subgraph(component).copy()
        if sub.number_of_edges() == 0:
            continue
        try:
            tree = nx.maximum_spanning_tree(sub, weight='weight')
            for a, b in tree.edges():
                keep.add(tuple(sorted((a, b))))
        except Exception:
            pass

    sorted_records = sorted(records, key=lambda r: (float(r.get('viz_score', 0.0)), float(r.get('score', 0.0))), reverse=True)
    n_extra = max(0, int(round(len(sorted_records) * float(max_extra_fraction))))
    # Require a high visual confidence threshold, but always include at least the
    # top n_extra records so moderately dense networks remain interpretable.
    threshold = np.percentile([float(r.get('viz_score', 0.0)) for r in sorted_records], 70) if sorted_records else 1.0
    for i, rec in enumerate(sorted_records):
        key = tuple(sorted((rec['a'], rec['b'])))
        if i < n_extra or float(rec.get('viz_score', 0.0)) >= threshold:
            keep.add(key)
    return keep


def _draw_topology_node(ax, x, y, radius, facecolor, label, border_color='#666666',
                        border_width=0.55, font_size=PUB_LABEL_SIZE):
    """Draw a single-color topology-community node."""
    circ = plt.Circle((x, y), radius, facecolor=facecolor, edgecolor=border_color,
                      linewidth=border_width, linestyle='-', zorder=3)
    ax.add_patch(circ)
    if label not in [None, '']:
        ax.text(x, y, str(label), ha='center', va='center', fontsize=font_size,
                color='black', zorder=4, clip_on=True)


def _write_topology_community_tables(G, community_map, ranks_df, save_base):
    """Write node- and community-level audit tables for the topology layout."""
    if G is None or not community_map:
        return
    pr = {}
    if ranks_df is not None and isinstance(ranks_df, pd.DataFrame) and not ranks_df.empty:
        gene_col = 'Gene' if 'Gene' in ranks_df.columns else ('Gene Symbol' if 'Gene Symbol' in ranks_df.columns else None)
        score_col = 'DiseaseWeighted_PageRank' if 'DiseaseWeighted_PageRank' in ranks_df.columns else ('PageRank' if 'PageRank' in ranks_df.columns else None)
        if gene_col and score_col:
            tmp = ranks_df[[gene_col, score_col]].copy()
            tmp[score_col] = pd.to_numeric(tmp[score_col], errors='coerce')
            pr = {str(r[gene_col]): float(r[score_col]) for _, r in tmp.dropna(subset=[score_col]).iterrows()}

    node_rows = []
    for n in sorted(G.nodes):
        node_rows.append({
            'Gene': n,
            'Topology_Community': int(community_map.get(n, 0)),
            'Degree_in_visible_graph': int(G.degree(n)),
            'PageRank': pr.get(n, np.nan),
        })
    df_nodes = pd.DataFrame(node_rows)
    df_nodes.to_csv(f'{save_base}_Topology_Community_Nodes.csv', index=False)

    if df_nodes.empty:
        return
    summary = (
        df_nodes.groupby('Topology_Community')
        .agg(
            N_Proteins=('Gene', 'count'),
            Median_PageRank=('PageRank', 'median'),
            Max_Degree=('Degree_in_visible_graph', 'max'),
            Proteins=('Gene', lambda x: ';'.join(map(str, x)))
        )
        .reset_index()
        .sort_values(['N_Proteins', 'Topology_Community'], ascending=[False, True])
    )
    summary.to_csv(f'{save_base}_Topology_Community_Summary.csv', index=False)

def _draw_protein_node(ax, x, y, radius, label, border_color='#666666', border_width=0.55, font_size=PUB_LABEL_SIZE):
    """Draw one protein node with the single uniform fill used for all proteins."""
    circ = plt.Circle((x, y), radius, facecolor=PROTEIN_NODE_FACECOLOR, edgecolor=border_color,
                      linewidth=border_width, zorder=3)
    ax.add_patch(circ)
    if label not in [None, '']:
        ax.text(x, y, str(label), ha='center', va='center', fontsize=font_size, color='black', zorder=4, clip_on=True)




def plot_candidate_p_dwpr_tidpc_scatter(ranks_df, save_path, title, top_k=10):
    """Plot candidate proteins in p-value vs disease-weighted PageRank space.

    X axis: -log10(p) (column ``P_Val``)
    Y axis: disease-weighted PageRank (column ``DiseaseWeighted_PageRank``)
    The Top-k genes by TIDPC rank are highlighted and annotated.
    """
    if ranks_df is None or len(ranks_df) == 0:
        return
    thermal_col = 'log10_adjp' if 'Thermal_Evidence_Basis' in ranks_df and set(ranks_df.Thermal_Evidence_Basis.dropna()) == {'adjusted'} else 'P_Val'
    required = ['Gene', thermal_col, 'DiseaseWeighted_PageRank']
    if not all(c in ranks_df.columns for c in required):
        return

    df = ranks_df.copy()
    df['Gene'] = df['Gene'].astype(str)
    df[thermal_col] = pd.to_numeric(df[thermal_col], errors='coerce')
    df['DiseaseWeighted_PageRank'] = pd.to_numeric(df['DiseaseWeighted_PageRank'], errors='coerce')
    df = df.replace([np.inf, -np.inf], np.nan).dropna(subset=[thermal_col, 'DiseaseWeighted_PageRank'])
    if df.empty:
        return

    rank_col = 'TIDPC_Rank' if 'TIDPC_Rank' in df.columns else ('DWPR_Rank' if 'DWPR_Rank' in df.columns else None)
    if rank_col is not None:
        df[rank_col] = pd.to_numeric(df[rank_col], errors='coerce')
        if rank_col == 'TIDPC_Rank':
            # Include all ties occupying a Top-k competition rank.
            top_df = df[df[rank_col].notna() & (df[rank_col] <= int(max(1, top_k)))].copy()
            top_df = top_df.sort_values([rank_col, thermal_col, 'DiseaseWeighted_PageRank'], ascending=[True, False, False])
        else:
            top_df = df.sort_values([rank_col, thermal_col, 'DiseaseWeighted_PageRank'], ascending=[True, False, False]).head(int(max(1, top_k))).copy()
    else:
        top_df = df.sort_values([thermal_col, 'DiseaseWeighted_PageRank'], ascending=[False, False]).head(int(max(1, top_k))).copy()

    out_dir = os.path.dirname(save_path)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)

    save_base, _ = os.path.splitext(save_path)
    plot_cols = [c for c in ['Gene', 'Compound', 'Source', 'Drug_ID', thermal_col, 'DiseaseWeighted_PageRank', 'TIDPC_Rank', 'TIDPC_Rank_Change_From_P', 'TIDPC_RankSum', 'TIDPC_NormalizedMean', 'TIDPC_P_Norm', 'TIDPC_DWPR_Norm', 'TIDPC_Method'] if c in df.columns]
    df[plot_cols].to_csv(f'{save_base}_PlotData.csv', index=False)

    set_pub_theme(style='ticks', font_scale=1.0)
    fig, ax = plt.subplots(figsize=(8.4, 7.2))

    base_mask = ~df['Gene'].isin(set(top_df['Gene']))
    base_df = df.loc[base_mask].copy()
    if not base_df.empty:
        ax.scatter(
            base_df[thermal_col],
            base_df['DiseaseWeighted_PageRank'],
            s=26,
            alpha=0.70,
            c='#A0A7B4',
            edgecolors='white',
            linewidths=0.35,
            label='Other candidates',
            zorder=2,
        )

    ax.scatter(
        top_df[thermal_col],
        top_df['DiseaseWeighted_PageRank'],
        s=54,
        alpha=0.95,
        c='#D55E00',
        edgecolors='black',
        linewidths=0.55,
        label=f'TIDPC Top-{top_k} rank (n={len(top_df)})',
        zorder=3,
    )

    x_span = float(df[thermal_col].max() - df[thermal_col].min()) if len(df) > 1 else 1.0
    y_span = float(df['DiseaseWeighted_PageRank'].max() - df['DiseaseWeighted_PageRank'].min()) if len(df) > 1 else 1.0
    x_span = x_span if np.isfinite(x_span) and x_span > 0 else 1.0
    y_span = y_span if np.isfinite(y_span) and y_span > 0 else 1.0
    x_step = 0.012 * x_span
    y_step = 0.018 * y_span
    offsets = [
        (1.0, 1.0), (1.0, -1.0), (-1.0, 1.0), (-1.0, -1.0),
        (1.5, 0.5), (0.5, 1.5), (-1.5, 0.5), (-0.5, -1.5),
        (2.0, 0.0), (0.0, 2.0),
    ]
    for i, (_, row) in enumerate(top_df.iterrows()):
        dxm, dym = offsets[i % len(offsets)]
        dx = dxm * x_step
        dy = dym * y_step
        ax.annotate(
            str(row['Gene']),
            xy=(row[thermal_col], row['DiseaseWeighted_PageRank']),
            xytext=(row[thermal_col] + dx, row['DiseaseWeighted_PageRank'] + dy),
            textcoords='data',
            fontsize=PUB_LABEL_SIZE,
            ha='left' if dx >= 0 else 'right',
            va='bottom' if dy >= 0 else 'top',
            arrowprops=dict(arrowstyle='-', lw=0.6, color='#555555', shrinkA=0, shrinkB=4),
            bbox=dict(boxstyle='round,pad=0.18', fc='white', ec='#999999', lw=0.45, alpha=0.96),
            zorder=4,
        )

    ax.set_xlabel(ADJ_P_LABEL if thermal_col == 'log10_adjp' else P_LABEL, fontweight='bold')
    ax.set_ylabel(DWPR_LABEL, fontweight='bold')
    ax.set_title(f'{title}: thermal evidence vs disease-weighted interactome centrality', fontweight='bold')
    ax.legend(frameon=True, fontsize=PUB_LABEL_SIZE)
    sns.despine(trim=True, offset=5)
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.savefig(f'{save_base}.pdf', dpi=300, bbox_inches='tight')
    plt.close(fig)

def plot_prediction_network(data, ranks_df, save_path, title, true_targets):
    """Draw a topology-first, publication-ready protein subnetwork figure.

    Visualization policy:
      1. DWPR is ranked on a disease-containing weighted graph. For figure
         readability, this plotting function displays the protein/PPI layer and
         suppresses the retained disease hub and disease-protein edges.
      2. Node coordinates are determined by PPI/KG connected components.
      3. Edge thickness and alpha encode KG/PPI confidence score; dense graphs
         are reduced to a maximum-spanning-tree backbone plus high-confidence
         extra edges.
      4. Node radius is proportional to PageRank; every protein uses the same
         fill; green border denotes engaged known target.
    """
    if data is None:
        return
    save_base = os.path.splitext(str(save_path))[0]
    out_dir = os.path.dirname(save_base)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)

    node_names = list(getattr(data, 'node_names', []))
    if not node_names:
        return

    try:
        x_feats = data.x.detach().cpu().numpy() if hasattr(data.x, 'detach') else np.asarray(data.x)
    except Exception:
        x_feats = np.asarray(data.x)
    try:
        edge_index = data.edge_index.detach().cpu().numpy() if getattr(data, 'edge_index', None) is not None and hasattr(data.edge_index, 'detach') else np.asarray(getattr(data, 'edge_index', np.zeros((2, 0), dtype=int)))
    except Exception:
        edge_index = np.zeros((2, 0), dtype=int)
    try:
        edge_attr = data.edge_attr.detach().cpu().numpy() if getattr(data, 'edge_attr', None) is not None and hasattr(data.edge_attr, 'detach') else getattr(data, 'edge_attr', None)
    except Exception:
        edge_attr = None

    disease_nodes = [node_names[i] for i in range(len(node_names)) if x_feats is not None and x_feats.shape[1] > 4 and x_feats[i, 4] == 1.0]
    disease = disease_nodes[0] if disease_nodes else None
    protein_nodes = [str(node_names[i]) for i in range(len(node_names)) if node_names[i] != disease]

    edge_records = _visible_protein_edge_records(node_names, edge_index, edge_attr=edge_attr, disease=disease)
    G_vis = _build_visible_protein_graph(protein_nodes, edge_records)
    if G_vis is None:
        return

    community_map, topology_communities = _detect_topological_communities(G_vis, max_communities=12)
    _write_topology_community_tables(G_vis, community_map, ranks_df, save_base)

    n_nodes = len(protein_nodes)
    fig_size = max(8.2, min(17.5, 7.4 + 0.024 * n_nodes))
    # Smaller maximum radii leave more coordinate room for dense PPI cores while
    # still encoding PageRank differences.
    max_node_radius = 0.118 if n_nodes <= 140 else (0.102 if n_nodes <= 260 else 0.086)
    pagerank_map = _pagerank_value_map(node_names, x_feats, ranks_df=ranks_df)
    protein_radius_map = _pagerank_radius_map(protein_nodes, pagerank_map, max_node_radius)

    # PPI-first component packing: positions come from topology only.
    pos = _ppi_component_layout(G_vis, radius_map=protein_radius_map, seed=17)
    if not pos:
        pos = _fallback_topology_layout(protein_nodes, community_map=community_map, seed=17)
        pos = _relax_node_spacing(pos, nodes=protein_nodes, radius_map=protein_radius_map, n_iter=140, pad=0.035)

    font_size = PUB_LABEL_SIZE

    fig, ax = plt.subplots(figsize=(fig_size, fig_size * 0.82))
    ax.set_aspect('equal')
    ax.axis('off')

    # Dense networks are rendered as a readable backbone rather than every edge.
    edge_keep = _select_backbone_edges(G_vis, edge_records, max_extra_fraction=0.24)
    edge_lookup = {tuple(sorted((r['a'], r['b']))): r for r in edge_records}
    for key in sorted(edge_keep):
        rec = edge_lookup.get(key)
        if rec is None:
            continue
        a, b = rec['a'], rec['b']
        if a not in pos or b not in pos:
            continue
        xa, ya = pos[a]
        xb, yb = pos[b]
        z = float(rec.get('viz_score', 0.55))
        linewidth = 0.20 + 1.55 * z
        alpha = 0.10 + 0.50 * z
        ax.plot([xa, xb], [ya, yb], color='#9E9E9E', linewidth=linewidth,
                alpha=alpha, zorder=1, solid_capstyle='round')

    true_targets = set(true_targets or [])
    label_nodes = set(true_targets)
    if ranks_df is not None and not ranks_df.empty and 'Gene' in ranks_df.columns:
        rank_basis = 'TIDPC_Rank' if 'TIDPC_Rank' in ranks_df.columns else ('DWPR_Rank' if 'DWPR_Rank' in ranks_df.columns else None)
        if rank_basis is not None:
            tmp_label = ranks_df[['Gene', rank_basis]].copy()
            tmp_label[rank_basis] = pd.to_numeric(tmp_label[rank_basis], errors='coerce')
            label_nodes.update(tmp_label.loc[tmp_label[rank_basis] <= 10, 'Gene'].astype(str).tolist())

    for node in protein_nodes:
        if node not in pos:
            continue
        x, y = pos[node]
        border_color = '#009E73' if node in true_targets else '#666666'
        border_width = 1.55 if node in true_targets else 0.50
        node_radius = protein_radius_map.get(node, max_node_radius * 0.72)
        node_label = node if node in label_nodes else ''
        _draw_protein_node(ax, x, y, node_radius, node_label,
                           border_color=border_color, border_width=border_width,
                           font_size=font_size)

    handles = []
    handles.append(plt.Line2D([0], [0], marker='o', linestyle='', markersize=8,
                              markerfacecolor='white', markeredgecolor='#009E73',
                              markeredgewidth=1.8, label='Engaged known target'))
    handles.append(plt.Line2D([0], [0], marker='o', linestyle='', markersize=8,
                              markerfacecolor='white', markeredgecolor='#333333',
                              label='Radius ∝ PageRank'))
    handles.append(plt.Line2D([0], [0], color='#9E9E9E', linewidth=2.0,
                              alpha=0.70, label='Edge width/alpha ∝ KG/PPI score'))
    if handles:
        ax.legend(handles=handles, bbox_to_anchor=(1.02, 1.0),
                  loc='upper left', frameon=True, fontsize=PUB_LEGEND_SIZE, title_fontsize=PUB_LEGEND_SIZE)

    xs = [p[0] for p in pos.values()]
    ys = [p[1] for p in pos.values()]
    if not xs or not ys:
        plt.close(fig)
        return
    pad = 0.48
    ax.set_xlim(min(xs) - pad, max(xs) + pad)
    ax.set_ylim(min(ys) - pad, max(ys) + pad)
    edge_note = 'MST backbone + top confidence edges' if len(edge_keep) < len(edge_records) else 'all visible protein-protein edges'
    isolated_count = sum(1 for n in protein_nodes if G_vis.degree(n) == 0) if G_vis is not None else 0
    iso_note = f'; isolated proteins packed separately: n={isolated_count}' if isolated_count else ''
    ax.set_title(
        f'{title}: PPI-first protein subnetwork\n'
        f'Labels show TIDPC Top-10 proteins and engaged known targets; {edge_note}{iso_note}',
        fontsize=PUB_TITLE_SIZE, fontweight='bold'
    )
    fig.tight_layout()
    fig.savefig(f'{save_base}.png', dpi=300, bbox_inches='tight')
    fig.savefig(f'{save_base}.pdf', bbox_inches='tight')
    plt.close(fig)

def _wilcoxon_with_ties(worse_vals, better_vals):
    """Paired Wilcoxon plus the tie bookkeeping the annotation needs.

    scipy drops zero-differences before ranking, so "N worse out of N total" is
    the wrong denominator to print next to the p-value: it makes a genuine
    majority look like a minority. Return the tested pair count separately.
    """
    d = np.asarray(worse_vals, dtype=float) - np.asarray(better_vals, dtype=float)
    d = d[np.isfinite(d)]
    n_total = int(len(d))
    n_tied = int((d == 0).sum())
    n_tested = n_total - n_tied
    n_worse = int((d > 0).sum())
    p_val = np.nan
    if n_tested >= 3:
        try:
            _, p_val = wilcoxon(np.asarray(worse_vals, dtype=float),
                                np.asarray(better_vals, dtype=float),
                                alternative='greater')
        except ValueError:
            p_val = np.nan
    return {'p': p_val, 'n_total': n_total, 'n_tied': n_tied,
            'n_tested': n_tested, 'n_worse': n_worse}


def _fmt_p(p_val):
    if not np.isfinite(p_val):
        return 'p = n/a'
    return f"p = {p_val:.3f}" if p_val >= 1e-3 else f"p = {p_val:.1e}"


def _stat_caption(st):
    """Tie-aware caption. Never prints a denominator the test did not use."""
    line = f"Wilcoxon {_fmt_p(st['p'])}\n{st['n_worse']}/{st['n_tested']} tested pairs worse"
    if st['n_tied']:
        line += f"\n({st['n_tied']} tied, excluded)"
    return line


def _paired_scatter(ax, x_better, y_worse, xlabel, ylabel, title, point_color):
    """True-vs-perturbed scatter with an identity line.

    Replaces the slope chart above ~20 compounds: 116 connected lines are an
    unreadable hairball, whereas one point per compound stays legible and the
    identity line makes the direction of every compound obvious at a glance.
    """
    x = np.asarray(x_better, dtype=float)
    y = np.asarray(y_worse, dtype=float)
    ok = np.isfinite(x) & np.isfinite(y)
    x, y = x[ok], y[ok]
    hi = max(float(np.nanmax(x)) if len(x) else 1.0,
             float(np.nanmax(y)) if len(y) else 1.0)
    hi = hi * 1.06 + 0.01

    ax.plot([0, hi], [0, hi], '-', color='#adb5bd', linewidth=1.8, zorder=1)
    worse = y > x
    ax.scatter(x[worse], y[worse], s=62, color=point_color, alpha=0.72,
               edgecolor='white', linewidth=1.0, zorder=4, label='Perturbation is worse')
    ax.scatter(x[~worse], y[~worse], s=62, color='#b8860b', alpha=0.85,
               edgecolor='white', linewidth=1.0, zorder=5, label='Perturbation is better/equal')
    ax.set_xlim(-0.01, hi)
    ax.set_ylim(-0.01, hi)
    ax.set_xlabel(xlabel, fontweight='bold')
    ax.set_ylabel(ylabel, fontweight='bold')
    ax.set_title(title, fontweight='bold', fontsize=PUB_TITLE_SIZE * 1.5, pad=12)
    ax.grid(alpha=0.22, linestyle=':')
    ax.set_axisbelow(True)


def _delta_ecdf(ax, deltas, xlabel, title, color):
    """ECDF of the paired change, with the no-change line marked."""
    d = np.sort(np.asarray(deltas, dtype=float))
    d = d[np.isfinite(d)]
    if len(d) == 0:
        return
    y = np.arange(1, len(d) + 1) / len(d)
    ax.step(d, y, where='post', color=color, linewidth=3.0, zorder=4)
    ax.axvline(0, color='#212529', linewidth=1.6, linestyle='--', zorder=3)
    frac_worse = float((d > 0).mean())
    ax.axhline(1 - frac_worse, color='#adb5bd', linewidth=1.2,
               linestyle=':', zorder=2)
    ax.set_xlabel(xlabel, fontweight='bold')
    ax.set_ylabel('Cumulative fraction of compounds', fontweight='bold')
    ax.set_title(title, fontweight='bold', fontsize=PUB_TITLE_SIZE * 1.5, pad=12)
    ax.set_ylim(-0.02, 1.02)
    ax.grid(alpha=0.22, linestyle=':')
    ax.set_axisbelow(True)


def plot_random_disease_control(rdm_df, output_dir, scope_label=None):
    """Random-disease control, paired per compound.

    Why paired: each compound contributes one true-disease observation and
    ``--random_disease_samples`` random-disease observations of the *same*
    compound. Pooling every draw and running an unpaired test is
    pseudo-replication; the draws are repeated measures, not independent
    samples.

    Why rank percentile: the two conditions build different graphs, and
    PageRank is normalized to sum 1, so a larger subnetwork depresses every raw
    score. Rank percentile within the compound's own candidate pool is
    scale-free. Lower is better.

    Layout scales with the number of compounds: a per-compound null strip is
    readable for a dozen compounds and useless for a hundred, so above the
    threshold the panels switch to a scatter against the identity line plus an
    ECDF of the paired change.
    """
    if rdm_df is None or rdm_df.empty:
        return

    metrics = [
        ('DWPR_Rank_Pct', 'Disease-weighted PageRank'),
        ('TIDPC_Rank_Pct', 'TIDPC consensus'),
    ]
    metrics = [(c, t) for c, t in metrics
               if c in rdm_df.columns and rdm_df[c].notna().any()]
    if not metrics:
        return

    # 'min' is the pre-specified primary collapse: it matches the recall@k
    # framing ("did at least one real target reach the top?"). 'median' weights
    # every annotated target equally and is reported as a sensitivity analysis.
    label_cols = [c for c in ('Compound', 'Source') if c in rdm_df.columns]

    def _collapse(how):
        agg = {c: how for c, _ in metrics}
        for c in label_cols:
            agg[c] = 'first'
        return rdm_df.groupby(['Drug_ID', 'task_id', 'Condition']).agg(agg).reset_index()

    task_df = _collapse('min')
    task_df_alt = _collapse('median')

    true_df = task_df[task_df['Condition'] == 'True Disease']
    rand_df = task_df[task_df['Condition'] == 'Random Disease']
    if true_df.empty or rand_df.empty:
        return

    def _display_name(drug_id):
        row = task_df[task_df['Drug_ID'] == drug_id].iloc[0]
        name = str(row['Compound']) if 'Compound' in row else str(drug_id)
        src = str(row['Source']) if 'Source' in row else ''
        if src == SOURCE_PUBLIC_CELL:
            return f"{name} (cell)"
        if src == SOURCE_PUBLIC_LYSATE:
            return f"{name} (lysate)"
        return name

    primary = metrics[0][0]
    per_compound = []
    for drug_id in sorted(true_df['Drug_ID'].unique()):
        t_rows = true_df[true_df['Drug_ID'] == drug_id]
        r_rows = rand_df[rand_df['Drug_ID'] == drug_id]
        if t_rows.empty or r_rows.empty:
            continue
        rec = {
            'Drug_ID': drug_id,
            'Compound': _display_name(drug_id),
            'Source': str(t_rows.iloc[0]['Source']) if 'Source' in t_rows else '',
            'N_Random_Diseases': int(r_rows['task_id'].nunique()),
        }
        for col, _ in metrics:
            t_val = float(t_rows[col].median())
            r_vals = r_rows[col].dropna().astype(float)
            if len(r_vals) == 0:
                continue
            n_worse = int((r_vals > t_val).sum())
            n_tie = int((r_vals == t_val).sum())
            beat_frac = (n_worse + 0.5 * n_tie) / len(r_vals)
            emp_p = (int((r_vals <= t_val).sum()) + 1) / (len(r_vals) + 1)
            tag = col.replace('_Rank_Pct', '')
            rec[f'{tag}_True'] = t_val
            rec[f'{tag}_Random_Median'] = float(r_vals.median())
            rec[f'{tag}_Delta'] = float(r_vals.median()) - t_val
            rec[f'{tag}_Beats_Random_Pct'] = 100.0 * beat_frac
            rec[f'{tag}_Empirical_P'] = float(emp_p)
        per_compound.append(rec)

    stats_df = pd.DataFrame(per_compound)
    if stats_df.empty:
        return
    sort_key = f"{primary.replace('_Rank_Pct', '')}_Beats_Random_Pct"
    stats_df = stats_df.sort_values(sort_key, ascending=False).reset_index(drop=True)
    per_compound_path = os.path.join(output_dir, 'Random_Disease_Control_PerCompound.csv')
    stats_df.to_csv(per_compound_path, index=False)

    summary_rows, stat_by_metric = [], {}
    for col, title in metrics:
        tag = col.replace('_Rank_Pct', '')
        t_vals = stats_df[f'{tag}_True'].astype(float)
        r_vals = stats_df[f'{tag}_Random_Median'].astype(float)
        st = _wilcoxon_with_ties(r_vals, t_vals)
        stat_by_metric[col] = st
        summary_rows.append({
            'Metric': col, 'Metric_Label': title,
            'Scope': str(scope_label) if scope_label else 'all',
            'Collapse': 'min (primary)',
            'Test': 'Wilcoxon signed-rank (paired, per compound)',
            'N_Compounds': st['n_total'],
            'N_Tested_Pairs': st['n_tested'],
            'N_Tied_Excluded': st['n_tied'],
            'N_Compounds_Random_Worse': st['n_worse'],
            'Median_True_Disease': float(t_vals.median()),
            'Median_Random_Disease': float(r_vals.median()),
            'Median_Delta': float((r_vals - t_vals).median()),
            'Median_Beats_Random_Pct': float(stats_df[f'{tag}_Beats_Random_Pct'].median()),
            'N_Compounds_Empirical_P_lt_0.05': int((stats_df[f'{tag}_Empirical_P'] < 0.05).sum()),
            'P_Value': st['p'],
            'Alternative': 'random > true (higher percentile is worse)',
        })

    t_alt = task_df_alt[task_df_alt['Condition'] == 'True Disease']
    r_alt = task_df_alt[task_df_alt['Condition'] == 'Random Disease']
    for col, title in metrics:
        tv = t_alt.groupby('Drug_ID')[col].median()
        rv = r_alt.groupby('Drug_ID')[col].median()
        common = tv.index.intersection(rv.index)
        tv, rv = tv[common].astype(float), rv[common].astype(float)
        st = _wilcoxon_with_ties(rv, tv)
        summary_rows.append({
            'Metric': col, 'Metric_Label': title,
            'Scope': str(scope_label) if scope_label else 'all',
            'Collapse': 'median (sensitivity)',
            'Test': 'Wilcoxon signed-rank (paired, per compound)',
            'N_Compounds': st['n_total'], 'N_Tested_Pairs': st['n_tested'],
            'N_Tied_Excluded': st['n_tied'], 'N_Compounds_Random_Worse': st['n_worse'],
            'Median_True_Disease': float(tv.median()),
            'Median_Random_Disease': float(rv.median()),
            'Median_Delta': float((rv - tv).median()),
            'Median_Beats_Random_Pct': np.nan,
            'N_Compounds_Empirical_P_lt_0.05': np.nan,
            'P_Value': st['p'],
            'Alternative': 'random > true (higher percentile is worse)',
        })
    summary_df = pd.DataFrame(summary_rows)

    # ---------------- figure ----------------
    set_pub_theme(style='ticks', font_scale=1.5)
    n_comp = len(stats_df)
    compact = n_comp > RANDOM_DISEASE_COMPACT_THRESHOLD
    c_rand = '#4A6FA5'

    if compact:
        fig = plt.figure(figsize=(7.6 * len(metrics), 13.0))
        gs = fig.add_gridspec(2, len(metrics), hspace=0.36, wspace=0.30,
                              top=0.895, bottom=0.065, left=0.095, right=0.985)
        for k, (col, title) in enumerate(metrics):
            tag = col.replace('_Rank_Pct', '')
            tv = stats_df[f'{tag}_True'].astype(float).values
            rv = stats_df[f'{tag}_Random_Median'].astype(float).values
            ax = fig.add_subplot(gs[0, k])
            _paired_scatter(ax, tv, rv,
                            'True disease\n(rank percentile, lower is better)',
                            'Random disease (median)', title, c_rand)
            st = stat_by_metric[col]
            ax.annotate(_stat_caption(st), xy=(0.03, 0.97), xycoords='axes fraction',
                        ha='left', va='top', fontsize=PUB_LABEL_SIZE * 1.2,
                        fontweight='bold',
                        bbox=dict(boxstyle='round,pad=0.4', fc='#f8f9fa',
                                  ec='#ced4da', alpha=0.95))
            if k == 0:
                ax.legend(loc='lower right', frameon=True, framealpha=0.94,
                          edgecolor='#ced4da', fontsize=PUB_LEGEND_SIZE * 1.15)
            ax2 = fig.add_subplot(gs[1, k])
            _delta_ecdf(ax2, rv - tv,
                        'Change in rank percentile\n(positive = random is worse)',
                        f'{title}: paired change', c_rand)
            med_beat = float(stats_df[f'{tag}_Beats_Random_Pct'].median())
            n_sig = int((stats_df[f'{tag}_Empirical_P'] < 0.05).sum())
            ax2.annotate(f"True disease beats {med_beat:.0f}% of random draws (median)\n"
                         f"{n_sig}/{n_comp} compounds with empirical p < 0.05",
                         xy=(0.03, 0.97), xycoords='axes fraction', ha='left', va='top',
                         fontsize=PUB_LABEL_SIZE * 1.15, fontweight='bold',
                         bbox=dict(boxstyle='round,pad=0.4', fc='#f8f9fa',
                                   ec='#ced4da', alpha=0.95))
    else:
        col_true = '#c0392b'
        fig = plt.figure(figsize=(17.5, max(7.5, 0.62 * n_comp + 3.4)))
        gs = fig.add_gridspec(1, 1 + len(metrics),
                              width_ratios=[1.85] + [1.0] * len(metrics), wspace=0.42)
        axA = fig.add_subplot(gs[0, 0])
        order = list(stats_df['Drug_ID'])
        ypos = np.arange(n_comp)[::-1]
        for y, drug_id in zip(ypos, order):
            vals = rand_df.loc[rand_df['Drug_ID'] == drug_id, primary].dropna().astype(float)
            if len(vals):
                parts = axA.violinplot([vals.values], positions=[y], vert=False,
                                       widths=0.78, showextrema=False, showmedians=False)
                for body in parts['bodies']:
                    body.set_facecolor(c_rand)
                    body.set_alpha(0.42)
                    body.set_edgecolor(c_rand)
                    body.set_linewidth(1.2)
                axA.plot([vals.median()], [y], marker='|', color=c_rand,
                         markersize=17, markeredgewidth=3.0, zorder=4)
            t_val = float(stats_df.loc[stats_df['Drug_ID'] == drug_id,
                                       f"{primary.replace('_Rank_Pct', '')}_True"].iloc[0])
            axA.plot([t_val], [y], marker='D', color=col_true, markersize=11,
                     markeredgecolor='white', markeredgewidth=1.4, zorder=6)
        axA.set_yticks(ypos)
        axA.set_yticklabels([_display_name(d) for d in order])
        axA.set_xlabel('Known-target rank percentile\n(lower is better)', fontweight='bold')
        axA.set_title('Per-compound null distribution', fontweight='bold',
                      fontsize=PUB_TITLE_SIZE * 1.5, pad=12)
        axA.set_xlim(left=-0.02)
        axA.grid(axis='x', alpha=0.25, linestyle=':')
        axA.set_axisbelow(True)
        axA.legend(handles=[
            Line2D([0], [0], marker='D', color='none', markerfacecolor=col_true,
                   markeredgecolor='white', markersize=11, label='True disease'),
            Patch(facecolor=c_rand, alpha=0.42, edgecolor=c_rand,
                  label='Alternative disease terms'),
        ], loc='upper center', bbox_to_anchor=(0.5, -0.115), ncol=2,
            frameon=True, framealpha=0.94, edgecolor='#ced4da')

        for k, (col, title) in enumerate(metrics):
            tag = col.replace('_Rank_Pct', '')
            ax = fig.add_subplot(gs[0, k + 1])
            t_vals = stats_df[f'{tag}_True'].astype(float).values
            r_vals = stats_df[f'{tag}_Random_Median'].astype(float).values
            for tv, rv in zip(t_vals, r_vals):
                worse = rv > tv
                ax.plot([0, 1], [tv, rv], '-', color='#6c757d' if worse else '#b8860b',
                        alpha=0.75 if worse else 0.95,
                        linewidth=2.0 if worse else 2.8, zorder=2)
            ax.plot(np.zeros_like(t_vals), t_vals, 'D', color=col_true, markersize=10,
                    markeredgecolor='white', markeredgewidth=1.3, zorder=5)
            ax.plot(np.ones_like(r_vals), r_vals, 'o', color=c_rand, markersize=10,
                    markeredgecolor='white', markeredgewidth=1.3, zorder=5)
            finite = np.concatenate([t_vals, r_vals])
            finite = finite[np.isfinite(finite)]
            if len(finite):
                ax.set_ylim(bottom=min(0.0, finite.min()) - 0.01,
                            top=finite.max() * 1.30 + 0.01)
            ax.set_xlim(-0.35, 1.35)
            ax.set_xticks([0, 1])
            ax.set_xticklabels(['True\ndisease', 'Random\n(median)'], fontweight='bold')
            ax.set_title(title, fontweight='bold', fontsize=PUB_TITLE_SIZE * 1.5, pad=12)
            if k == 0:
                ax.set_ylabel('Known-target rank percentile\n(lower is better)',
                              fontweight='bold')
            ax.annotate(_stat_caption(stat_by_metric[col]), xy=(0.5, 0.97),
                        xycoords='axes fraction', ha='center', va='top',
                        fontsize=PUB_LABEL_SIZE * 1.25, fontweight='bold',
                        bbox=dict(boxstyle='round,pad=0.45', fc='#f8f9fa',
                                  ec='#ced4da', alpha=0.95))
            ax.grid(axis='y', alpha=0.25, linestyle=':')
            ax.set_axisbelow(True)

    suptitle = 'Random-disease control: known-target rank percentile'
    if scope_label:
        suptitle += f'  (scope: {scope_label}, n = {n_comp} compounds)'
    fig.suptitle(suptitle, fontweight='bold', fontsize=PUB_SUPTITLE_SIZE * 1.5,
                 y=0.965 if compact else 0.985)
    sns.despine(fig=fig, trim=False, offset=4)
    if compact:
        pass  # geometry already fixed on the gridspec above
    else:
        fig.subplots_adjust(left=0.155, right=0.985, top=0.885, bottom=0.135)

    save_path = os.path.join(output_dir, 'Random_Disease_Control_Comparison.png')
    fig.savefig(save_path, dpi=PUB_DPI, bbox_inches='tight')
    fig.savefig(save_path.replace('.png', '.pdf'), bbox_inches='tight')
    plt.close(fig)

    stats_path = os.path.join(output_dir, 'Random_Disease_Control_Statistics.csv')
    summary_df.to_csv(stats_path, index=False)
    print(f"[Success] 随机阴性对照验证图保存至: {save_path}")
    print(f"[Success] 随机阴性对照统计表保存至: {stats_path}")
    print(f"[Success] 每化合物经验百分位表保存至: {per_compound_path}")


def plot_target_edge_ablation(ab_df, output_dir):
    """Ablation A: remove known-target disease edges, then re-rank.

    Direct disease support is removed in the expected adverse direction, but
    deleting several edges jointly can reorder targets in either direction. The
    informative quantities are the compound-level paired change and how much
    ranking survives after removal.

    Panels
    ------
    A  full vs ablated scatter against the identity line
    B  ECDF of the paired change, with top-k retention annotated
    C  stratification by direct disease-edge membership recorded before the
       joint deletion, rather than inferred from the resulting rank change
    """
    if ab_df is None or ab_df.empty:
        return
    need = {
        'Drug_ID', 'True_Target', 'Has_Direct_Disease_Edge_PreAblation',
        'Rank_Pct_Full', 'Rank_Pct_Ablated',
    }
    if not need.issubset(ab_df.columns):
        missing = sorted(need.difference(ab_df.columns))
        raise ValueError(
            'Target-edge ablation output is missing required columns '
            f'{missing}. Re-run the ablation computation; direct edge membership '
            'must not be inferred from rank changes.'
        )

    df = ab_df.dropna(subset=['Rank_Pct_Full', 'Rank_Pct_Ablated']).copy()
    if df.empty:
        return
    df['Target_Delta'] = df['Rank_Pct_Ablated'] - df['Rank_Pct_Full']
    edge_text = (df['Has_Direct_Disease_Edge_PreAblation'].astype(str)
                 .str.strip().str.lower())
    edge_flag = edge_text.map({'true': True, 'false': False, '1': True, '0': False})
    if edge_flag.isna().any():
        bad = sorted(edge_text[edge_flag.isna()].unique())
        raise ValueError(
            f'Invalid Has_Direct_Disease_Edge_PreAblation values: {bad}')
    df['Has_Direct_Disease_Edge'] = edge_flag.astype(bool)

    def _label(drug_id):
        row = df[df['Drug_ID'] == drug_id].iloc[0]
        name = str(row.get('Compound', drug_id))
        src = str(row.get('Source', ''))
        if src == SOURCE_PUBLIC_CELL:
            return f"{name} (cell)"
        if src == SOURCE_PUBLIC_LYSATE:
            return f"{name} (lysate)"
        return name

    per = df.groupby('Drug_ID').agg(
        Rank_Pct_Full=('Rank_Pct_Full', 'min'),
        Rank_Pct_Ablated=('Rank_Pct_Ablated', 'min'),
        N_Targets=('True_Target', 'nunique'),
    ).reset_index()
    per['Compound'] = per['Drug_ID'].map(_label)
    per['Delta'] = per['Rank_Pct_Ablated'] - per['Rank_Pct_Full']
    per = per.sort_values('Delta').reset_index(drop=True)

    st = _wilcoxon_with_ties(per['Rank_Pct_Ablated'], per['Rank_Pct_Full'])
    n = len(per)

    thresholds = [0.01, 0.05, 0.10, 0.20]
    retention = [{
        'Top_K_Percentile': thr,
        'Frac_Full': float((per['Rank_Pct_Full'] <= thr).mean()),
        'Frac_Ablated': float((per['Rank_Pct_Ablated'] <= thr).mean()),
    } for thr in thresholds]
    retention_df = pd.DataFrame(retention)

    no_edge = df[~df['Has_Direct_Disease_Edge']]
    has_edge = df[df['Has_Direct_Disease_Edge']]

    set_pub_theme(style='ticks', font_scale=1.5)
    c_abl = '#c0392b'
    fig = plt.figure(figsize=(21.5, 7.4))
    gs = fig.add_gridspec(1, 3, wspace=0.32)

    ax = fig.add_subplot(gs[0, 0])
    _paired_scatter(ax, per['Rank_Pct_Full'].values, per['Rank_Pct_Ablated'].values,
                    'Full KG\n(rank percentile, lower is better)',
                    "Known-target disease edges removed",
                    'Paired change', c_abl)
    ax.annotate(_stat_caption(st) + "\n(paired by compound)",
                xy=(0.03, 0.97), xycoords='axes fraction', ha='left', va='top',
                fontsize=PUB_LABEL_SIZE * 1.2, fontweight='bold',
                bbox=dict(boxstyle='round,pad=0.4', fc='#f8f9fa', ec='#ced4da', alpha=0.95))
    ax.legend(loc='lower right', frameon=True, framealpha=0.94,
              edgecolor='#ced4da', fontsize=PUB_LEGEND_SIZE * 1.15)

    ax2 = fig.add_subplot(gs[0, 1])
    _delta_ecdf(ax2, per['Delta'].values,
                'Change in rank percentile after ablation\n(positive = worse without the edge)',
                'Magnitude of degradation', c_abl)
    keep_txt = "\n".join(
        f"Top {int(r['Top_K_Percentile'] * 100)}%: "
        f"{r['Frac_Full'] * 100:.0f}% → {r['Frac_Ablated'] * 100:.0f}%"
        for r in retention)
    ax2.annotate("Compounds retaining a known target\n" + keep_txt,
                 xy=(0.97, 0.05), xycoords='axes fraction', ha='right', va='bottom',
                 fontsize=PUB_LABEL_SIZE * 1.15, fontweight='bold',
                 bbox=dict(boxstyle='round,pad=0.4', fc='#f8f9fa', ec='#ced4da', alpha=0.95))

    ax3 = fig.add_subplot(gs[0, 2])
    groups, labels, colors = [], [], []
    if len(no_edge):
        groups.append(no_edge['Rank_Pct_Full'].astype(float).values)
        labels.append(f'No direct\ndisease edge\n(n = {len(no_edge)})')
        colors.append('#2E7D32')
    if len(has_edge):
        groups.append(has_edge['Rank_Pct_Full'].astype(float).values)
        labels.append(f'Has direct\ndisease edge\n(n = {len(has_edge)})')
        colors.append('#4A6FA5')
    if groups:
        positions = np.arange(len(groups))
        # A KDE fitted to a dozen points invents a shape it cannot support, so
        # small groups get a box instead of a violin.
        for i, (g, c) in enumerate(zip(groups, colors)):
            if len(g) >= 20:
                parts = ax3.violinplot([g], positions=[i], widths=0.7,
                                       showextrema=False, showmedians=False)
                for body in parts['bodies']:
                    body.set_facecolor(c)
                    body.set_alpha(0.45)
                    body.set_edgecolor(c)
                    body.set_linewidth(1.4)
            else:
                bp = ax3.boxplot([g], positions=[i], widths=0.44, patch_artist=True,
                                 showfliers=False, medianprops=dict(linewidth=0))
                for box in bp['boxes']:
                    box.set_facecolor(c)
                    box.set_alpha(0.35)
                    box.set_edgecolor(c)
                    box.set_linewidth(1.4)
                for w in bp['whiskers'] + bp['caps']:
                    w.set_color(c)
                    w.set_linewidth(1.4)
        for i, (g, c) in enumerate(zip(groups, colors)):
            jitter = (np.random.default_rng(0).random(len(g)) - 0.5) * 0.22
            ax3.scatter(np.full(len(g), i) + jitter, g, s=34, color=c,
                        alpha=0.55, edgecolor='white', linewidth=0.6, zorder=4)
            ax3.plot([i - 0.3, i + 0.3], [np.median(g)] * 2, '-',
                     color='#212529', linewidth=2.6, zorder=6)
        ax3.set_xticks(positions)
        ax3.set_xticklabels(labels, fontweight='bold')
    ax3.set_ylabel('Known-target rank percentile in the full KG\n(lower is better)',
                   fontweight='bold')
    ax3.set_title('Targets without a direct disease edge', fontweight='bold',
                  fontsize=PUB_TITLE_SIZE * 1.5, pad=12)
    ax3.grid(axis='y', alpha=0.22, linestyle=':')
    ax3.set_axisbelow(True)
    if len(no_edge):
        ax3.annotate(
            f"{(no_edge['Rank_Pct_Full'] <= 0.10).mean() * 100:.0f}% without a direct "
            f"edge\nstill rank in the top 10%",
            xy=(0.97, 0.97), xycoords='axes fraction', ha='right', va='top',
            fontsize=PUB_LABEL_SIZE * 1.15, fontweight='bold',
            bbox=dict(boxstyle='round,pad=0.4', fc='#f8f9fa', ec='#ced4da', alpha=0.95))

    fig.suptitle("Ablation A: removing known-target disease edges",
                 fontweight='bold', fontsize=PUB_SUPTITLE_SIZE * 1.5, y=0.99)
    sns.despine(fig=fig, trim=False, offset=4)
    fig.subplots_adjust(left=0.065, right=0.99, top=0.845, bottom=0.165)

    save_path = os.path.join(output_dir, 'Ablation_Target_Disease_Edge.png')
    fig.savefig(save_path, dpi=PUB_DPI, bbox_inches='tight')
    fig.savefig(save_path.replace('.png', '.pdf'), bbox_inches='tight')
    plt.close(fig)

    per_path = os.path.join(output_dir, 'Ablation_Target_Disease_Edge_PerCompound.csv')
    per.to_csv(per_path, index=False)
    retention_path = os.path.join(output_dir, 'Ablation_Target_Disease_Edge_Retention.csv')
    retention_df.to_csv(retention_path, index=False)
    strat_path = os.path.join(output_dir, 'Ablation_Target_Disease_Edge_Stratified.csv')
    df[['Drug_ID', 'Compound', 'Source', 'True_Target',
        'Has_Direct_Disease_Edge_PreAblation', 'Has_Direct_Disease_Edge',
        'Rank_Pct_Full', 'Rank_Pct_Ablated', 'Target_Delta']].to_csv(
            strat_path, index=False)

    summary = pd.DataFrame([{
        'Test': 'Wilcoxon signed-rank (paired, per compound)',
        'Note': 'Known-target disease edges were removed jointly by indication; read the paired change and retention columns.',
        'N_Compounds': st['n_total'],
        'N_Tested_Pairs': st['n_tested'],
        'N_Tied_Excluded': st['n_tied'],
        'N_Compounds_Worse': st['n_worse'],
        'Median_Rank_Pct_Full': float(per['Rank_Pct_Full'].median()),
        'Median_Rank_Pct_Ablated': float(per['Rank_Pct_Ablated'].median()),
        'Median_Delta': float(per['Delta'].median()),
        'Frac_Top10pct_Full': float((per['Rank_Pct_Full'] <= 0.10).mean()),
        'Frac_Top10pct_Ablated': float((per['Rank_Pct_Ablated'] <= 0.10).mean()),
        'N_Targets_No_Direct_Edge': int(len(no_edge)),
        'N_Targets_With_Direct_Edge': int(len(has_edge)),
        'Median_RankPct_No_Direct_Edge': float(no_edge['Rank_Pct_Full'].median()) if len(no_edge) else np.nan,
        'Frac_Top10pct_No_Direct_Edge': float((no_edge['Rank_Pct_Full'] <= 0.10).mean()) if len(no_edge) else np.nan,
        'P_Value': st['p'],
        'Alternative': 'ablated > full (higher percentile is worse)',
    }])
    stats_path = os.path.join(output_dir, 'Ablation_Target_Disease_Edge_Statistics.csv')
    summary.to_csv(stats_path, index=False)

    print(f"[Success] 靶点疾病边消融图保存至: {save_path}")
    print(f"[Success] 靶点疾病边消融统计表保存至: {stats_path}")
    print(f"[Success] 靶点疾病边消融每化合物表保存至: {per_path}")
    print(f"[Success] Top-k 保持率表保存至: {retention_path}")
    print(f"[Success] 有无直接疾病边分层表保存至: {strat_path}")
