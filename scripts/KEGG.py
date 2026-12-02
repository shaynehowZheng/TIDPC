import pandas as pd
import numpy as np
import os
import matplotlib.pyplot as plt
import seaborn as sns
from gseapy import enrichr

# --- 1. 定义文件路径和常量 ---
DRUG_NAME = "Palbociclib"  # !!! 请替换为实际的药物名称 !!!
INPUT_FILENAME = f'data/processed/deepcover_moa/{DRUG_NAME}/{DRUG_NAME}_significant_genes.csv'

# 定义新的输出子文件夹路径
# 例如: 'scripts/results/example_drug_analysis'
OUTPUT_FOLDER = os.path.join('data/processed/deepcover_moa', f'{DRUG_NAME}')

# 定义输出文件路径
VOLCANO_PLOT_FILE = os.path.join(OUTPUT_FOLDER, f'volcano_plot_{DRUG_NAME}.png')
KEGG_BAR_PLOT_FILE = os.path.join(OUTPUT_FOLDER, f'kegg_barplot_{DRUG_NAME}.png')
GO_BAR_PLOT_FILE = os.path.join(OUTPUT_FOLDER, f'go_barplot_{DRUG_NAME}.png')
KEGG_OUTPUT_FILE = os.path.join(OUTPUT_FOLDER, f'kegg_enrichment_results_{DRUG_NAME}.csv')
GO_OUTPUT_FILE = os.path.join(OUTPUT_FOLDER, f'go_enrichment_results_{DRUG_NAME}.csv')

# 确保输出目录和子文件夹存在
os.makedirs(OUTPUT_FOLDER, exist_ok=True)

print(f"尝试读取文件: {INPUT_FILENAME}")
print(f"所有结果将保存到文件夹: {OUTPUT_FOLDER}")

# --- 2. 自定义绘图函数 ---

def plot_volcano(df, fc_col, p_col, sig_col, plot_file):
    """绘制火山图"""
    plt.figure(figsize=(10, 8))
    
    # 将显著基因放在上层绘制
    sns.scatterplot(
        x=df[fc_col], 
        y=df[p_col], 
        hue=df[sig_col], 
        palette={True: 'red', False: 'gray'}, 
        alpha=0.6,
        s=20,
        legend='full'
    )
    
    # 增加截止线 (可以根据需要调整)
    p_cutoff = 1.301 # -log10(0.05)
    fc_cutoff = 0.58  # 约 log2(1.5)
    
    plt.axhline(y=p_cutoff, color='black', linestyle='--', linewidth=1)
    plt.axvline(x=fc_cutoff, color='black', linestyle=':', linewidth=1)
    plt.axvline(x=-fc_cutoff, color='black', linestyle=':', linewidth=1)
    
    plt.xlabel(r'$\log_2$(Fold Change)')
    plt.ylabel(r'$-\log_{10}(P\text{-value})$')
    plt.title(f'Volcano Plot for {DRUG_NAME} Treatment')
    plt.grid(True, linestyle=':', alpha=0.5)
    
    # 调整图例
    handles, labels = plt.gca().get_legend_handles_labels()
    # 移除 Hue 的标题
    plt.legend(handles=handles, labels=['Not Significant', 'Significant'], title='') 
    
    plt.tight_layout()
    plt.savefig(plot_file, dpi=300)
    plt.close()
    print(f"火山图已保存到: {plot_file}")

def plot_enrichment_barplot(results_df, title, plot_file, p_cutoff=0.05):
    """
    绘制富集分析条形图，筛选所有 Adjusted P-value < p_cutoff 的通路。
    """
    if results_df.empty:
        print(f"警告: {title} 结果为空，跳过绘图。")
        return

    # --- 1. 筛选显著通路 ---
    # 确保 'Adjusted P-value' 列是数值类型
    results_df['Adjusted P-value'] = pd.to_numeric(results_df['Adjusted P-value'], errors='coerce')
    
    # 筛选 Adjusted P-value 小于截止值 (0.05) 的行
    significant_df = results_df[results_df['Adjusted P-value'] < p_cutoff].copy()
    
    if significant_df.empty:
        print(f"警告: {title} 未找到 Adjusted P-value < {p_cutoff} 的显著富集通路，跳过绘图。")
        return
    
    print(f"找到 {len(significant_df)} 条 {title} 显著富集通路 (Adj P < {p_cutoff})。")

    # --- 2. 计算绘图值并排序 ---
    # 我们使用 -log10(Adjusted P-value) 作为条形图的长度
    # 使用 np.log10(p) 代替 pd.np.log10(p)
    # 必须确保导入了 numpy as np
    significant_df['Neg_Log10_AdjP'] = -significant_df['Adjusted P-value'].apply(lambda p: np.log10(p))
    
    # 按 Neg_Log10_AdjP 降序排序，确保最显著的通路在顶部（或底部，取决于绘图）
    significant_df.sort_values(by='Neg_Log10_AdjP', ascending=False, inplace=True)

    # --- 3. 绘制条形图 ---
    # 动态调整图表高度以适应通路数量
    num_terms = len(significant_df)
    # 最小高度为 6，每增加 5 个通路增加 1 单位高度
    fig_height = max(6, int(num_terms / 5) + 1)
    
    plt.figure(figsize=(12, fig_height)) 
    sns.barplot(
        x='Neg_Log10_AdjP', 
        y='Term', 
        data=significant_df, 
        palette='viridis' 
    )
    
    # 绘制显著性截止线 ( -log10(0.05) 约等于 1.301)
    p_cutoff_value = -np.log10(p_cutoff)
    plt.axvline(x=p_cutoff_value, color='red', linestyle='--', linewidth=1, label=f'Adj P={p_cutoff} Cutoff')
    
    plt.xlabel(r'$-\log_{10}(\text{Adjusted } P\text{-value})$')
    plt.ylabel('Pathway/Term')
    plt.title(f'Significantly Enriched Pathways for {DRUG_NAME} ({title}, Adjusted P < {p_cutoff})')
    plt.grid(axis='x', linestyle=':', alpha=0.6)
    plt.legend()
    plt.tight_layout()
    plt.savefig(plot_file, dpi=300)
    plt.close()
    print(f"{title} 显著条形图 ({num_terms} 条通路) 已保存到: {plot_file}")


# --- 3. 读取、筛选和绘图 ---

try:
    df = pd.read_csv(INPUT_FILENAME)
    
    # 数据预处理
    df.rename(columns={'log10_p': 'Neg_Log10_P', 'log2_FC': 'Log2FC'}, inplace=True)
    df['significant'] = df['significant'].astype(bool)

    # 绘制火山图
    plot_volcano(df, 'Log2FC', 'Neg_Log10_P', 'significant', VOLCANO_PLOT_FILE)
    
    # 筛选显著基因
    significant_genes_df = df[df['significant'] == True]
    gene_list = significant_genes_df['Gene Symbol'].tolist()
    
    print(f"已筛选出 {len(gene_list)} 个显著基因用于富集分析。")

    if not gene_list:
        print("警告：没有显著基因被筛选出来，跳过富集分析。")
    else:
        # --- 4. KEGG 富集分析 (使用 gseapy.enrichr) ---
        print("\n开始 KEGG 富集分析...")
        kegg_enr = enrichr(
            gene_list=gene_list,
            gene_sets=['KEGG_2021_Human'],
            organism='human',
            outdir=None,
            cutoff=0.05
        )

        # 保存 KEGG 结果
        if not kegg_enr.results.empty:
            kegg_enr.results.to_csv(KEGG_OUTPUT_FILE, index=False)
            plot_enrichment_barplot(kegg_enr.results.copy(), 'KEGG Pathways', KEGG_BAR_PLOT_FILE)
            print(f"KEGG 富集分析结果已保存到: {KEGG_OUTPUT_FILE}")
        else:
            print("KEGG 富集分析未找到显著富集通路。")

        # --- 5. GO 富集分析 (使用 gseapy.enrichr) ---
        print("\n开始 GO 富集分析...")
        go_dbs = [
            'GO_Biological_Process_2023', 
            'GO_Molecular_Function_2023', 
            'GO_Cellular_Component_2023'
        ]
        
        go_enr = enrichr(
            gene_list=gene_list,
            gene_sets=go_dbs,
            organism='human',
            outdir=None,
            cutoff=0.05
        )

        # 保存 GO 结果
        if not go_enr.results.empty:
            go_enr.results.to_csv(GO_OUTPUT_FILE, index=False)
            plot_enrichment_barplot(go_enr.results.copy(), 'GO Terms', GO_BAR_PLOT_FILE)
            print(f"GO 富集分析结果已保存到: {GO_OUTPUT_FILE}")
        else:
            print("GO 富集分析未找到显著富集结果。")
            
except FileNotFoundError:
    print(f"错误：文件未找到。请确保文件路径 {INPUT_FILENAME} 正确。")
except Exception as e:
    print(f"处理过程中发生错误: {e}")