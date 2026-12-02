import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use('Agg')  # 非交互式后端
import seaborn as sns
# from gseapy import enrichr
import os
import matplotlib.patches as mpatches
from itertools import combinations
from matplotlib.colors import LinearSegmentedColormap

drug_name = 'Dasatinib'
ref_sets = {'ref_HCC': False, 
            'ref_MASH': False, 
            'ref_CRC': False, 
            'ref_OSC': False, 
            'ref_BC': False, 
            'ref_AML': False,
            'ref_PRAD': False,
            'ref_NSCLC': False,
            'ref_IPF': False, 
            }
            
genes_to_highlight = []


def _as_finite_numeric(series, fill_value=np.nan):
    """Convert a Series to numeric and replace +/-inf with NaN or fill_value."""
    s = pd.to_numeric(series, errors='coerce').replace([np.inf, -np.inf], np.nan)
    if fill_value is not np.nan:
        s = s.fillna(fill_value)
    return s


def _safe_minmax_norm(series, constant_value=1.0):
    """Min-max normalize safely.

    If all finite values are identical, return constant_value for finite entries
    and 0 for missing entries. This avoids 0/0 -> NaN during DEG scoring.
    """
    s = _as_finite_numeric(series)
    finite = s.dropna()
    if finite.empty:
        return pd.Series(0.0, index=s.index)

    min_val = finite.min()
    max_val = finite.max()
    delta = max_val - min_val
    if (not np.isfinite(delta)) or delta == 0:
        return pd.Series(np.where(s.notna(), constant_value, 0.0), index=s.index, dtype=float)

    return ((s - min_val) / delta).fillna(0.0).clip(lower=0.0, upper=1.0)


def _safe_geomean_score(norm_a, norm_b):
    """Geometric mean for two normalized scores, with NaN/inf protection."""
    a = _as_finite_numeric(norm_a, fill_value=0.0).clip(lower=0.0)
    b = _as_finite_numeric(norm_b, fill_value=0.0).clip(lower=0.0)
    score = np.sqrt(a * b)
    return pd.Series(score, index=a.index).replace([np.inf, -np.inf], np.nan).fillna(0.0)


def _sanitize_score_columns(df, columns):
    """Make score columns finite numeric, filling missing or infinite values with 0."""
    for col in columns:
        if col in df.columns:
            df[col] = _as_finite_numeric(df[col], fill_value=0.0)
    return df

def calculate_scores(df, score_type):
    """
    Calculates and normalizes scores from different data sources.

    This implementation is robust to:
    - p value = 0 leading to log10_p = inf;
    - all values in a score column being identical, causing min-max denominator = 0;
    - missing values introduced by outer merges across reference sets.
    """
    df = df.copy()

    if score_type == 'file1':
        # File 1 score: combines log10_p and log2_FC.
        if 'log10_p' not in df.columns or 'log2_FC' not in df.columns:
            raise ValueError("file1 缺少 log10_p 或 log2_FC 列")

        df['log10_p'] = _as_finite_numeric(df['log10_p'])
        df['log2_FC'] = _as_finite_numeric(df['log2_FC'])
        df = df.dropna(subset=['Gene Symbol'])

        df['log10_p_norm'] = _safe_minmax_norm(df['log10_p'], constant_value=1.0)
        df['log2_FC_abs_norm'] = _safe_minmax_norm(df['log2_FC'].abs(), constant_value=1.0)
        df['omics'] = _safe_geomean_score(df['log10_p_norm'], df['log2_FC_abs_norm'])
        return df[['Gene Symbol', 'omics']]

    elif score_type == 'file2':
        # File 2 score: directly from 'Score' column.
        if 'Score' not in df.columns:
            raise ValueError("file2 缺少 Score 列")
        df['network'] = _as_finite_numeric(df['Score'], fill_value=0.0)
        return df[['Gene Symbol', 'network']]

    elif score_type == 'file3':
        # Generic TCGA/GTEx or IPF/healthy DEG result.
        if 'gene' not in df.columns or 'log10_p' not in df.columns or 'log2FC_mean' not in df.columns:
            raise ValueError("DEG 文件缺少 gene、log10_p 或 log2FC_mean 列")

        df['log10_p'] = _as_finite_numeric(df['log10_p'])
        df['log2FC_mean'] = _as_finite_numeric(df['log2FC_mean'])
        df = df.dropna(subset=['gene'])

        df['log10_p_norm'] = _safe_minmax_norm(df['log10_p'], constant_value=1.0)
        df['log2FC_mean_abs_norm'] = _safe_minmax_norm(df['log2FC_mean'].abs(), constant_value=1.0)
        df['HCC DEG'] = _safe_geomean_score(df['log10_p_norm'], df['log2FC_mean_abs_norm'])

        keep_cols = ['gene', 'HCC DEG']
        if 'UpDown' in df.columns:
            keep_cols.append('UpDown')
        return df[keep_cols].rename(columns={'gene': 'Gene Symbol'})

    elif score_type == 'file4':
        # MASH DEG result keeps Gene Symbol as the identifier column.
        if 'Gene Symbol' not in df.columns or 'log10_p' not in df.columns or 'log2FC_mean' not in df.columns:
            raise ValueError("MASH DEG 文件缺少 Gene Symbol、log10_p 或 log2FC_mean 列")

        df['log10_p'] = _as_finite_numeric(df['log10_p'])
        df['log2FC_mean'] = _as_finite_numeric(df['log2FC_mean'])
        df = df.dropna(subset=['Gene Symbol'])

        df['log10_p_norm'] = _safe_minmax_norm(df['log10_p'], constant_value=1.0)
        df['log2FC_mean_abs_norm'] = _safe_minmax_norm(df['log2FC_mean'].abs(), constant_value=1.0)
        df['MASH DEG'] = _safe_geomean_score(df['log10_p_norm'], df['log2FC_mean_abs_norm'])
        return df[['Gene Symbol', 'MASH DEG']]

    else:
        raise ValueError(f"未知 score_type: {score_type}")

def plot_ranking_comparison(merged_df, highlight_genes=None, drug_name=""):
    """
    Plots the ranking comparison between overall score and omics score (file1),
    annotating all genes with different styles for highlighted vs. non-highlighted.
    """
    if highlight_genes is None:
        highlight_genes = []

    
    plt.figure(figsize=(15, 12))
    ax = sns.scatterplot(x='rank_omics_network', y='rank_omics', data=merged_df, alpha=0.6, color='gray')
    max_rank = max(merged_df['rank_omics'].max(), merged_df['rank_omics_network'].max())
    
    # Set plot limits based on max_rank
    plt.xlim(0, max_rank * 1.1)
    plt.ylim(0, max_rank * 1.1) # Keep y-axis from 0 to max_rank normally

    plt.plot([0, max_rank], [0, max_rank], color='red', linestyle='--') # Diagonal line for reference
    
    plt.title('Ranking Comparison: Omics + Network Score vs. Omics Score', fontsize=16)
    plt.xlabel('Rank based on Omics + Network Score', fontsize=12)
    plt.ylabel('Rank based on Omics Score', fontsize=12)
    
    # Annotate all genes
    for _, row in merged_df.iterrows():
        gene_name = row['Gene Symbol']
        # Check if the ranks are valid numbers before annotating
        if pd.notna(row['rank_omics_network']) and pd.notna(row['rank_omics']):
            if gene_name in highlight_genes:
                # Highlighted genes: red, bold, normal font size
                ax.text(row['rank_omics_network'], row['rank_omics'], gene_name,
                        fontsize=12, color='red', fontweight='bold', ha='left', va='bottom')
            else:
                # Non-highlighted genes: black, normal weight, smaller font size to reduce clutter
                ax.text(row['rank_omics_network'], row['rank_omics'], gene_name,
                        fontsize=12, color='black', fontweight='normal', ha='left', va='bottom', alpha=0.7) # Added alpha
    
    plt.grid(True, linestyle='--', alpha=0.6)
    plt.tight_layout()
    plt.savefig(f'scripts/results/{drug_name}/{drug_name}_ranking_comparison_all_annotated.png', dpi=300)
    plt.close() # Close the plot to free memory
    print(f"Ranking comparison plot (all genes annotated) saved to scripts/results/{drug_name}_ranking_comparison_all_annotated.png")

def plot_top_n_scores(df, n=20, drug_name=""):
    """
    Plots bar chart of scores for the top N overall ranked genes.
    """
    top_n_genes = df.head(n)
    
    plot_df = top_n_genes[['Gene Symbol', 'score_omics', 'score_network', 'score_HCC_DEG', 'overall_score']]
    plot_df = plot_df.set_index('Gene Symbol')
    
    plt.figure(figsize=(15, 8))
    ax = plot_df[['score_omics', 'score_network', 'score_HCC_DEG']].plot(kind='bar', figsize=(15, 8), width=0.8)
    
    # Overlay overall score
    overall_scores = plot_df['overall_score']
    ax.scatter(np.arange(len(overall_scores)), overall_scores, color='red', marker='o', s=50, label='Overall Score')
    
    plt.title(f'Scores for Top {n} Overall Ranked Genes', fontsize=16)
    plt.xlabel('Gene Symbol', fontsize=12)
    plt.ylabel('Score', fontsize=12)
    plt.xticks(rotation=45, ha='right')
    plt.legend(loc='upper right')
    plt.grid(axis='y', linestyle='--', alpha=0.6)
    plt.tight_layout()
    plt.savefig(f'scripts/results/{drug_name}/{drug_name}_top_{n}_scores.png', dpi=300)
    plt.close()
    print(f"Top {n} genes scores plot saved to scripts/results/{drug_name}_top_{n}_scores.png")

def plot_top_n_multi_scoring(df, n=20, drug_name="", score_scenarios={}):
    """
    Plots individual stacked bar charts for top N genes per scoring scenario,
    and a heatmap comparing gene rankings across all scenarios.

    Changes from V1/Original:
    1. Titles and Axis Labels are reverted to the original, simpler version.
    2. Correctly uses 'omics' and 'network' component scores for stacked bars 
       in combination scenarios (like 'Omics + Network'/'Full Integration'), 
       assuming 'omics_network' is the sum of 'omics' and 'network'.
    3. Retains V1's improvements: no combined_score line, warm-color heatmap, full rank display.
    """
    if not score_scenarios:
        print("Error: score_scenarios dictionary is empty.")
        return

    # 假设组合场景中的 'omics_network' 列是 'omics' 和 'network' 列的和
    # 如果组合项有不同的组件，需要在此处添加更多逻辑
    COMPONENT_MAPPING = {
        'omics_network': ['omics', 'network'],
        'quit': ['omics', 'network', 'HCC DEG', 'MASH DEG', 'CRC DEG', 'OSC DEG', 'BC DEG', 'AML DEG', 'PRAD DEG', 'NSCLC DEG', 'IPF DEG'],
        # ... 可以添加更多组合，例如 'full_score': ['omics', 'network', 'clinical']
    }
    
    # 计算子图数量
    num_scenarios = len(score_scenarios)
    num_plots = num_scenarios + 1
    
    # 动态调整布局
    cols = min(4, num_plots)
    rows = (num_plots + cols - 1) // cols 
    
    # 保持最多 8 个图的展示，超出部分不显示
    if num_plots > 8:
        rows = 2
        cols = 4
        
    fig, axes = plt.subplots(rows, cols, figsize=(5 * cols, 6 * rows))
    # 展平 axes 数组，方便索引
    axes = axes.flatten() if rows * cols > 1 else np.array([axes])

    # 1. Title 退回原版
    fig.suptitle(f'Top {n} Genes Across Different Scoring Methods - {drug_name}',
                 fontsize=18, fontweight='bold')
    
    # 存储每个场景的 top N 基因
    scenario_top_genes = {}
    all_top_genes = set()
    
    # --- 绘制个体评分场景的堆叠柱状图 ---
    scenario_names = list(score_scenarios.keys())
    
    for i, scenario_name in enumerate(scenario_names):
        if i >= rows * cols - 1: # 留一个位置给热力图
            break
            
        score_cols = score_scenarios[scenario_name]
        ax = axes[i]
        
        # 2.1 确定用于排序和堆叠的列
        temp_df = df.copy()
        
        # score_cols 始终只有一个元素，作为排序的 combined_score_col
        combined_score_col = score_cols[0] if score_cols else None
        
        # *** 关键优化部分 ***
        # 确定用于堆叠的组件列
        if combined_score_col in COMPONENT_MAPPING:
            # 如果是组合得分（如 'omics_network'），使用其分解的组件作为堆叠列
            stack_cols = [col for col in COMPONENT_MAPPING[combined_score_col] if col in temp_df.columns]
        else:
            # 对于单项得分，自身就是唯一的堆叠列
            stack_cols = [col for col in score_cols if col in temp_df.columns]
            
        if not stack_cols or not combined_score_col or combined_score_col not in temp_df.columns:
             ax.set_title(f'{scenario_name} (Error: Missing Score Cols)', color='red')
             continue
             
        # 用于排序的 combined_score 必须是存在的；强制转成有限数值，避免 NaN/inf 导致 nlargest/rank 异常。
        temp_df['combined_score'] = _as_finite_numeric(temp_df[combined_score_col], fill_value=0.0)
        
        # 2.2 获取 Top N 基因
        top_genes = temp_df.nlargest(n, 'combined_score')
        scenario_top_genes[scenario_name] = top_genes['Gene Symbol'].tolist()
        all_top_genes.update(scenario_top_genes[scenario_name])
        
        # 2.3 准备绘图数据
        # 关键：plot_data 必须包含用于堆叠的 stack_cols
        plot_data_cols = ['Gene Symbol'] + stack_cols + ['combined_score']
        # 确保所有列都在 top_genes 中，尤其是 stack_cols 可能是原始 df 中的列
        # 并且组合得分的 top_genes 应该包含 stack_cols
        plot_data = top_genes[[col for col in plot_data_cols if col in top_genes.columns]].set_index('Gene Symbol')

        # 2.4 绘制堆叠柱状图
        colors = plt.cm.tab10.colors 
        bottom = np.zeros(len(plot_data))
        
        for j, score_col in enumerate(stack_cols): # 使用 stack_cols 进行堆叠
            if score_col in plot_data.columns:
                 bar_values = _as_finite_numeric(plot_data[score_col], fill_value=0.0).values
                 ax.bar(range(len(plot_data)), bar_values,
                        bottom=bottom, label=score_col, # 标签使用组件列名
                        color=colors[j % len(colors)], alpha=0.9, width=0.8)
                 bottom += bar_values
        
        # 2.5 格式化 (Title/Axis Title 退回原版)
        ax.set_title(f'{scenario_name}', fontsize=12, fontweight='bold')
        ax.set_xlabel('Genes', fontsize=10)
        ax.set_ylabel('Scores', fontsize=10)
        ax.set_xticks(range(len(plot_data)))
        ax.set_xticklabels(plot_data.index, rotation=45, ha='right', fontsize=8)
        ax.grid(axis='y', alpha=0.3)
        ax.legend(loc='upper right', fontsize=8, title='Component Scores')

    # 隐藏多余的子图（除最后一个热力图位置外）
    for i in range(len(scenario_names), rows * cols - 1):
        fig.delaxes(axes[i])
        
    # --- 创建比较热力图 ---
    ax_comp = axes[rows * cols - 1] # 放在最后一个子图位置
    
    # 2.1 准备热力图矩阵：填充完整排名
    all_genes_list = sorted(list(all_top_genes))
    comparison_matrix = pd.DataFrame(np.nan, index=all_genes_list,
                                     columns=scenario_names) # 使用完整的场景名列表
    
    # 仅使用成功计算分数的场景
    for scenario in scenario_top_genes.keys():
        score_cols = score_scenarios[scenario]
        temp_df = df.copy()
        
        combined_score_col = score_cols[0] if score_cols and score_cols[0] in temp_df.columns else None
        
        if not combined_score_col:
            continue
            
        # 重新计算该场景的组合分数并排序 (与 bar plot 保持一致)
        # 注意：这里我们使用 score_cols[0] 作为排序的分数列
        temp_df['combined_score'] = _as_finite_numeric(temp_df[combined_score_col], fill_value=0.0)
        temp_df['Rank'] = temp_df['combined_score'].rank(method='min', ascending=False).astype('Int64')
        
        # 提取 top N 基因在完整数据集中的排名
        for gene in all_genes_list:
            if gene in temp_df['Gene Symbol'].values:
                rank = temp_df.loc[temp_df['Gene Symbol'] == gene, 'Rank'].iloc[0]
                comparison_matrix.loc[gene, scenario] = rank

    # 2.2 筛选和排序热力图数据
    plot_matrix = comparison_matrix.dropna(subset=scenario_names, how='all').copy()
    
    if plot_matrix.empty:
        ax_comp.text(0.5, 0.5, 'No consensus genes to plot.', 
                     horizontalalignment='center', verticalalignment='center')
    else:
        plot_matrix['Appearence_Count'] = (~plot_matrix.isna()).sum(axis=1)
        # 筛选至少出现在两个场景中的基因
        plot_matrix = plot_matrix[plot_matrix['Appearence_Count'] >= 2] 
        
        if plot_matrix.empty:
             ax_comp.text(0.5, 0.5, 'No consensus genes appearing in ≥2 scenarios.', 
                     horizontalalignment='center', verticalalignment='center')
        else:
            sort_col = 'Full Integration' if 'Full Integration' in plot_matrix.columns else plot_matrix.columns[0]
            plot_matrix = plot_matrix.sort_values(by=[sort_col], ascending=[True]).drop(columns=['Appearence_Count'])

            max_heatmap_genes = 25
            if len(plot_matrix) > max_heatmap_genes:
                plot_matrix = plot_matrix.head(max_heatmap_genes)
                
            # 2.3 绘制热力图 (保留 V1 的优化)
            plot_matrix = plot_matrix.apply(pd.to_numeric, errors='coerce')
            sns.heatmap(
                plot_matrix, 
                annot=True, 
                fmt='g', 
                cmap='YlOrRd_r', # 暖色系反转：排名小 (好) 颜色深/暖
                ax=ax_comp, 
                cbar_kws={'label': 'Rank (Lower is Better/Hotter)'},
                linewidths=.5,
                linecolor='lightgray'
            )
        
    # Heatmap Title/Axis Title 退回原版
    ax_comp.set_title(f'Gene Rankings Across Methods\n(Top 20 Genes appearing in ≥2 scenarios)',
                      fontsize=12, fontweight='bold')
    ax_comp.set_xlabel('Scoring Methods', fontsize=10)
    ax_comp.set_ylabel('Genes', fontsize=10)
    ax_comp.tick_params(axis='y', rotation=0)

    # 调整布局
    plt.tight_layout(rect=[0, 0, 1, 0.98]) 
    
    # 保存绘图
    # 假设 'scripts/results/{drug_name}/' 目录已存在，如果不存在，需要处理
    # import os
    # os.makedirs(f'scripts/results/{drug_name}', exist_ok=True)
    plt.savefig(f'scripts/results/{drug_name}/{drug_name}_top_{n}_multi_scoring.png', dpi=300, bbox_inches='tight')
    
    # 打印总结
    print(f"\nPlot saved to scripts/results/{drug_name}/{drug_name}_top_{n}_multi_scoring.png")
    print(f"\n=== Top {n} Genes Analysis Summary for {drug_name} ===")
    
    # Find consensus genes (appearing in multiple scenarios)
    print(f"\n--- Consensus genes (appearing in multiple scenarios) ---")
    gene_counts = {}
    for genes in scenario_top_genes.values():
        for gene in genes:
            gene_counts[gene] = gene_counts.get(gene, 0) + 1
    
    consensus_genes = [(gene, count) for gene, count in gene_counts.items() if count > 1]
    consensus_genes.sort(key=lambda x: x[1], reverse=True)
    
    for gene, count in consensus_genes[:10]:  # Show top 10 consensus genes
        scenarios = [scenario for scenario, genes in scenario_top_genes.items() if gene in genes]
        print(f"**{gene}**: appears in **{count}** scenarios ({', '.join(scenarios)})")
    
def plot_enrichment_results(df, title, save_path):
    """
    Plots enrichment results from a DataFrame.
    """
    try:
        significant_pathways = df[df['P-value'] < 0.05].sort_values(by='P-value', ascending=True)
        
        if significant_pathways.empty:
            print(f"No significant pathways (P-value < 0.05) found for plotting in {title}.")
            return

        significant_pathways['log10_P-value'] = -np.log10(significant_pathways['P-value'])
        significant_pathways = significant_pathways.head(20)

        plt.figure(figsize=(12, 8))
        sns.barplot(x='log10_P-value', y='Term', data=significant_pathways, palette='viridis')
        
        plt.title(title, fontsize=16)
        plt.xlabel('-log10(P-value)', fontsize=12)
        plt.ylabel('Pathway Term', fontsize=12)
        plt.tight_layout()
        plt.savefig(save_path, dpi=300)
        plt.close()
        print(f"Enrichment plot saved to {save_path}")

    except Exception as e:
        print(f"Error during plotting enrichment results: {e}")

def plot_score_rank_changes(df, genes_to_highlight, drug_name, score_scenarios):
    """
    Plots the ranking changes for highlighted genes across different scoring combinations.

    Changes:
    1. Uses existing rank columns (f'rank_{scenario_name}') from the input DataFrame (df)
       instead of re-calculating the combined score and rank.
    2. Changes the heatmap color scheme to 'YlOrRd_r' for consistency.
    """
    if not score_scenarios:
        print("Error: score_scenarios dictionary is empty.")
        return
        
    # Create an empty DataFrame to store ranks for highlighted genes
    rank_df = pd.DataFrame(index=genes_to_highlight)
    
    # 1. 使用现有的排名列
    temp_df = df.set_index('Gene Symbol') # 以 Gene Symbol 为索引方便查找

    for scenario_name, scenario_col in score_scenarios.items():
        rank_col_name = f'rank_{scenario_col[0]}'
        
        if rank_col_name in temp_df.columns:
            try:
                # 直接从 temp_df 中获取高亮基因的排名
                # 注意：如果基因不在 top N 排名中，loc可能会返回NaN，这是我们期望的
                rank_data = pd.to_numeric(temp_df.loc[genes_to_highlight, rank_col_name], errors='coerce')
                rank_df[scenario_name] = rank_data
            except KeyError as e:
                # 某些基因可能不在 df 中，这应该在 genes_to_highlight 准备时处理
                print(f"Warning: Issue extracting rank for {scenario_name}. Check if genes are present in df. Error: {e}")
                rank_df[scenario_name] = np.nan
        else:
            print(f"Warning: Rank column '{rank_col_name}' not found in the input DataFrame. Skipping this scenario.")
            rank_df[scenario_name] = np.nan
    
    # 清理掉所有排名都是 NaN 的基因
    rank_df.dropna(how='all', inplace=True)
    if rank_df.empty:
        print("Error: None of the highlighted genes were found with rank data across any scenario.")
        return None

    # Update genes_to_highlight list based on the genes that actually have data
    valid_genes_to_highlight = rank_df.index.tolist()
    
    rank_df = rank_df.apply(pd.to_numeric, errors='coerce')

    # --- 创建可视化 ---
    fig, axes = plt.subplots(1, 2, figsize=(16, 6))
    fig.suptitle(f'Gene Ranking Changes Across Different Scoring Methods\n{drug_name} (Highlighted Genes)', 
                 fontsize=16, fontweight='bold')
    
    # 1. Line plot showing rank changes for each gene
    ax1 = axes[0]
    scenarios = list(rank_df.columns)
    colors = plt.cm.tab10(np.linspace(0, 1, len(valid_genes_to_highlight)))
    
    for i, gene in enumerate(valid_genes_to_highlight):
        ax1.plot(scenarios, rank_df.loc[gene], marker='o', linewidth=2.5, 
                 markersize=8, label=gene, color=colors[i], alpha=0.8)
    
    ax1.set_ylabel('Rank (Lower is Better)', fontsize=12, fontweight='bold')
    ax1.set_title('Rank Changes by Gene', fontsize=14, fontweight='bold')
    ax1.grid(True, alpha=0.3)
    ax1.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
    ax1.invert_yaxis()  # Lower rank number = better rank (更接近图表顶部)
    plt.setp(ax1.get_xticklabels(), rotation=45, ha='right')
    
    # 2. Heatmap of ranks
    ax2 = axes[1]
    sns.heatmap(
        rank_df.T, 
        annot=True, 
        fmt='.0f', 
        cmap='YlOrRd_r', # 2. 修改为一致的暖色系反转
        cbar_kws={'label': 'Rank (Lower is Better/Hotter)'}, 
        ax=ax2
    )
    ax2.set_title('Rank Heatmap', fontsize=14, fontweight='bold')
    ax2.set_xlabel('Genes', fontsize=12, fontweight='bold')
    ax2.set_ylabel('Scoring Methods', fontsize=12, fontweight='bold')
    
    plt.tight_layout()
    
    # 确保目录存在
    # import os
    # os.makedirs(f'scripts/results/{drug_name}', exist_ok=True)
    
    plt.savefig(f'scripts/results/{drug_name}/{drug_name}_rank_heatmap.png', dpi=300, bbox_inches='tight')
    plt.close()
    
    print(f"\nPlot saved to scripts/results/{drug_name}/{drug_name}_rank_heatmap.png")
    return rank_df

def main(drug_name, ref_sets, genes_to_highlight=[], weights=None):
    """
    Main function to process files, calculate scores, generate reports and plots.
    
    Parameters:
    -----------
    drug_name : str
        Name of the drug being analyzed
    ref_sets : dict
        Dictionary indicating which reference sets are selected
    genes_to_highlight : list
        List of gene symbols to highlight in plots
    weights : dict, optional
        Dictionary of weights for different score components.
        Keys should match column names (e.g., 'omics', 'network', 'HCC DEG', etc.).
        If None, defaults to equal weights (1.0) for all selected components.
    """
    print(f"Starting to process score files for {drug_name}...")
    
    results_dir = 'scripts/results'
    os.makedirs(results_dir, exist_ok=True)
    
    file1_path = f'scripts/results/{drug_name}/{drug_name}_significant_genes.csv'
    file2_path = f'scripts/results/{drug_name}/{drug_name}_network_scores.csv'
    file3_path = f'scripts/results/{drug_name}/{drug_name}_ref_HCC_DEGs.csv'
    file4_path = f'scripts/results/{drug_name}/{drug_name}_MASH_DEGs.csv'
    file5_path = f'scripts/results/{drug_name}/{drug_name}_ref_CRC_DEGs.csv'
    file6_path = f'scripts/results/{drug_name}/{drug_name}_ref_OSC_DEGs.csv'
    file7_path = f'scripts/results/{drug_name}/{drug_name}_ref_BC_DEGs.csv'
    file8_path = f'scripts/results/{drug_name}/{drug_name}_ref_AML_DEGs.csv'
    file9_path = f'scripts/results/{drug_name}/{drug_name}_ref_PRAD_DEGs.csv'
    file10_path = f'scripts/results/{drug_name}/{drug_name}_ref_NSCLC_DEGs.csv'
    file11_path = f'scripts/results/{drug_name}/{drug_name}_ref_IPF_DEGs.csv'

    score_scenarios = {
        "Omics": ['omics'],
        "Network": ['network'],
    }

    try:
        df1 = pd.read_csv(file1_path)
        df1 = df1.drop_duplicates(subset=['Gene Symbol'])
        df1 = df1[df1['significant'] == True]
        score1_df = calculate_scores(df1, 'file1')
        
        df2 = pd.read_csv(file2_path)
        score2_df = calculate_scores(df2, 'file2')
        merged_df = pd.merge(score1_df, score2_df, on='Gene Symbol', how='outer')

        if ref_sets.get('ref_HCC', False):
            df3 = pd.read_csv(file3_path)
            score3_df = calculate_scores(df3, 'file3')
            score_scenarios['HCC DEGs'] = ['HCC DEG']
            merged_df = pd.merge(merged_df, score3_df, on='Gene Symbol', how='outer')

        if ref_sets.get('ref_MASH', False):
            df4 = pd.read_csv(file4_path)
            score4_df = calculate_scores(df4, 'file4')
            score_scenarios['MASH DEGs'] = ['MASH DEG']
            merged_df = pd.merge(merged_df, score4_df, on='Gene Symbol', how='outer')

        if ref_sets.get('ref_CRC', False):
            df5 = pd.read_csv(file5_path)
            score5_df = calculate_scores(df5, 'file3')
            score5_df = score5_df.rename(columns={'HCC DEG': 'CRC DEG'})
            score_scenarios['CRC DEGs'] = ['CRC DEG']
            merged_df = pd.merge(merged_df, score5_df, on='Gene Symbol', how='outer')

        if ref_sets.get('ref_OSC', False):
            df5 = pd.read_csv(file6_path)
            score5_df = calculate_scores(df5, 'file3')
            score5_df = score5_df.rename(columns={'HCC DEG': 'OSC DEG'})
            score_scenarios['OSC DEGs'] = ['OSC DEG']
            merged_df = pd.merge(merged_df, score5_df, on='Gene Symbol', how='outer')
    
        if ref_sets.get('ref_BC', False):
            df5 = pd.read_csv(file7_path)
            score5_df = calculate_scores(df5, 'file3')
            score5_df = score5_df.rename(columns={'HCC DEG': 'BC DEG'})
            score_scenarios['BC DEGs'] = ['BC DEG']
            merged_df = pd.merge(merged_df, score5_df, on='Gene Symbol', how='outer')
        
        if ref_sets.get('ref_AML', False):
            df5 = pd.read_csv(file8_path)
            score5_df = calculate_scores(df5, 'file3')
            score5_df = score5_df.rename(columns={'HCC DEG': 'AML DEG'})
            score_scenarios['AML DEGs'] = ['AML DEG']
            merged_df = pd.merge(merged_df, score5_df, on='Gene Symbol', how='outer')

        if ref_sets.get('ref_PRAD', False):
            df5 = pd.read_csv(file9_path)
            score5_df = calculate_scores(df5, 'file3')
            score5_df = score5_df.rename(columns={'HCC DEG': 'PRAD DEG'})
            score_scenarios['PRAD DEGs'] = ['PRAD DEG']
            merged_df = pd.merge(merged_df, score5_df, on='Gene Symbol', how='outer')

        if ref_sets.get('ref_NSCLC', False):
            df5 = pd.read_csv(file10_path)
            score5_df = calculate_scores(df5, 'file3')
            score5_df = score5_df.rename(columns={'HCC DEG': 'NSCLC DEG'})
            score_scenarios['NSCLC DEGs'] = ['NSCLC DEG']
            merged_df = pd.merge(merged_df, score5_df, on='Gene Symbol', how='outer')

        if ref_sets.get('ref_IPF', False):
            df5 = pd.read_csv(file11_path)
            score5_df = calculate_scores(df5, 'file3')
            score5_df = score5_df.rename(columns={'HCC DEG': 'IPF DEG'})
            score_scenarios['IPF DEGs'] = ['IPF DEG']
            merged_df = pd.merge(merged_df, score5_df, on='Gene Symbol', how='outer')

        score_scenarios["Omics + Network"] = ['omics_network']
        score_scenarios["Full Integration"] = ['full_integration']
    except FileNotFoundError as e:
        print(f"Error: File not found at {e.filename}. Please check the file paths.")
        return
    except Exception as e:
        print(f"An error occurred during file reading or data processing: {e}")
        return

    # 外连接合并不同来源后，某些参考集缺失会产生 NaN；p=0 或 0/0 归一化也可能产生 inf/NaN。
    # 在后续加权和排序前统一清理。
    merged_df = merged_df.replace([np.inf, -np.inf], np.nan)
    merged_df['omics'] = _as_finite_numeric(merged_df['omics'], fill_value=0.0)
    merged_df = merged_df[merged_df['omics'] > 0].copy()
    numeric_candidate_cols = [c for c in merged_df.columns if c not in ['Gene Symbol', 'UpDown']]
    merged_df = _sanitize_score_columns(merged_df, numeric_candidate_cols)
    merged_df.fillna(0, inplace=True)
    
    unique_genes = list(set(genes_to_highlight))
    genes_to_highlight = unique_genes
    # Filter genes_to_highlight to only include genes present in merged_df
    if len(genes_to_highlight)>0:
        available_genes = set(merged_df['Gene Symbol'])
        original_count = len(genes_to_highlight)
        genes_to_highlight = [gene for gene in genes_to_highlight if gene in available_genes]
        filtered_count = len(genes_to_highlight)
        
        if filtered_count < original_count:
            missing_genes = [gene for gene in unique_genes if gene not in available_genes]
            print(f"Warning: {original_count - filtered_count} genes from genes_to_highlight were not found in the data and will be excluded.")
            print(f"Missing genes: {missing_genes}")
        
        if filtered_count > 0:
            print(f"Using {filtered_count} genes for highlighting: {genes_to_highlight}")
        else:
            print("No genes from genes_to_highlight were found in the data.")
            genes_to_highlight = []

    # 映射关系：ref_sets的键 -> 列名和权重键
    ref_mapping = {
        'ref_HCC': 'HCC DEG',
        'ref_MASH': 'MASH DEG',
        'ref_CRC': 'CRC DEG',
        'ref_OSC': 'OSC DEG',
        'ref_BC': 'BC DEG',
        'ref_AML': 'AML DEG',
        'ref_PRAD': 'PRAD DEG',
        'ref_NSCLC': 'NSCLC DEG',
        'ref_IPF': 'IPF DEG',
    }

    # 使用传入的权重，如果没有传入则使用默认权重
    if weights is None:
        # 默认权重：基础权重（总是参与计算的）
        weights = {'omics': 0.5, 'network': 0.5}
        
        # 根据ref_sets动态添加权重
        for ref_key, col_name in ref_mapping.items():
            if ref_sets.get(ref_key, False):  # 只有为True时才添加
                weights[col_name] = 1
    else:
        # 使用传入的权重，确保只包含实际存在的列
        # 过滤掉merged_df中不存在的列
        available_cols = set(merged_df.columns)
        weights = {col: float(weights[col]) for col in weights.keys() if col in available_cols and np.isfinite(float(weights[col]))}
        
        # 确保至少包含omics和network
        if 'omics' not in weights:
            weights['omics'] = 0.5
        if 'network' not in weights:
            weights['network'] = 0.5

    # 归一化权重，确保权重总和为1
    total_weight = sum(weights.values())
    if total_weight > 0:
        weights = {col: w / total_weight for col, w in weights.items()}
    else:
        # 如果所有权重都为0，使用平均权重
        num_cols = len(weights)
        weights = {col: 1.0 / num_cols for col in weights.keys()}
    
    # 打印权重信息用于调试
    print(f"\n使用权重配置: {weights}")
    print(f"权重总和: {sum(weights.values()):.6f}")

    # 动态计算加权平均分
    # 使用加权平均：sum(score * weight)，权重已归一化
    for col in weights.keys():
        merged_df[col] = _as_finite_numeric(merged_df[col], fill_value=0.0)

    merged_df['full_integration'] = sum(
        merged_df[col] * weights[col] for col in weights.keys()
    )
    merged_df['full_integration'] = _as_finite_numeric(merged_df['full_integration'], fill_value=0.0)

    final_ranking_df = merged_df.sort_values(by='full_integration', ascending=False).reset_index(drop=True)
    final_ranking_df.index = final_ranking_df.index + 1
    final_ranking_df['rank_full_integration'] = final_ranking_df.index
    
    score_cols = list(weights.keys())
    new_score_cols = []
    pair_combinations = list(combinations(score_cols, 2))
    for col1, col2 in pair_combinations:
        new_col_name = f'{col1}_{col2}'
        # 计算加权平均分
        weight1 = weights[col1]
        weight2 = weights[col2]
        total_weight = weight1 + weight2
        if total_weight <= 0 or not np.isfinite(total_weight):
            final_ranking_df[new_col_name] = 0.0
        else:
            final_ranking_df[new_col_name] = (
                _as_finite_numeric(final_ranking_df[col1], fill_value=0.0) * weight1 +
                _as_finite_numeric(final_ranking_df[col2], fill_value=0.0) * weight2
            ) / total_weight
        final_ranking_df[new_col_name] = _as_finite_numeric(final_ranking_df[new_col_name], fill_value=0.0)
        new_score_cols.append(new_col_name)
    
    # 如果需要，也可以计算所有三三组合的平均分
    # triplet_combinations = list(combinations(score_cols, 3))
    # for col1, col2, col3 in triplet_combinations:
    #     new_col_name = f'{col1}_{col2}_{col3}'
        
    #     # 计算加权平均分
    #     weight1 = weights[col1]
    #     weight2 = weights[col2]
    #     weight3 = weights[col3]
    #     total_weight = weight1 + weight2 + weight3
    #     final_ranking_df[new_col_name] = (
    #         final_ranking_df[col1] * weight1 + 
    #         final_ranking_df[col2] * weight2 + 
    #         final_ranking_df[col3] * weight3
    #     ) / total_weight
    #     new_score_cols.append(new_col_name)

    all_score_cols = score_cols + new_score_cols
    for col in all_score_cols:
        rank_col_name = f'rank_{col}' # 排名列名：原列名 + '_rank'
        
        # 计算排名：分数越高，排名数字越小（即排名越靠前）
        # method='min': 相同分数的行获得相同的最小排名
        # ascending=False: 降序排列，分数大的排名靠前
        final_ranking_df[col] = _as_finite_numeric(final_ranking_df[col], fill_value=0.0)
        final_ranking_df[rank_col_name] = final_ranking_df[col].rank(method='min', ascending=False).astype('Int64')
        
    
    final_ranking_df.to_csv(f'scripts/results/{drug_name}/{drug_name}_integrated_scores.csv', index=True)
    print(f"\nFinal integrated scores saved to scripts/results/{drug_name}_integrated_scores.csv")
    
    # if len(genes_to_highlight)>0:
    #     plot_ranking_comparison(final_ranking_df, genes_to_highlight, drug_name)
    
    top_n = 20
    plot_top_n_multi_scoring(final_ranking_df, n=top_n, drug_name=drug_name, score_scenarios=score_scenarios)

    if len(genes_to_highlight) > 0:
        plot_score_rank_changes(final_ranking_df, genes_to_highlight, drug_name, score_scenarios=score_scenarios)
    else:
        print("No genes provided for highlighting, skipping rank changes plot.")

if __name__ == "__main__":
    # drug_name = 'ursolic acid'
    # genes_to_highlight = ['SPP1']

    # drug_name = 'Clesacostat'
    # genes_to_highlight = ['APOE', 'APOC3', 'CHI3L1', 'WNT5A']

    main(drug_name, ref_sets, genes_to_highlight)

    # drug_name = 'OPA-Alloimperatorin10'
    # genes_to_highlight = ['AVL9', 'DNAJC9', 'ABHD4', 'PLIN3']

    # drug_name = 'F6'
    # genes_to_highlight = []