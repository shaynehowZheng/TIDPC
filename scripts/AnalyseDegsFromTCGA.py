import pandas as pd
import numpy as np
from scipy import stats
from statsmodels.stats.multitest import multipletests
import os

# ================= 配置区域 =================
# 定义输入路径
DATASETS = {
    "HCC": {
        "tumor": "datasets/TCGA/expr_TCGA_LIHC.tsv",
        "normal": "datasets/TCGA/expr_GTEX_Liver.tsv"
    },
    "CRC": {
        "tumor": "datasets/TCGA/TCGA Colon Adenocarcinoma.tsv",
        "normal": "datasets/TCGA/GTEX Colon.tsv"
    },
    "OSC": {
        "tumor": "datasets/TCGA/TCGA Ovarian Serous Cystadenocarcinoma.tsv",
        "normal": "datasets/TCGA/GTEX Ovary.tsv"
    },
    "BC": {
        "tumor": "datasets/TCGA/TCGA Breast Invasive Carcinoma.tsv",
        "normal": "datasets/TCGA/GTEX Breast.tsv"
    },
    "AML": {
        "tumor": "datasets/TCGA/TCGA Acute Myeloid Leukemia.tsv",
        "normal": "datasets/TCGA/GTEX Blood.tsv"
    },
    "PRAD": {
        "tumor": "datasets/TCGA/TCGA Prostate Adenocarcinoma.tsv",
        "normal": "datasets/TCGA/GTEX Prostate.tsv"
    },
    "NSCLC": {
        "tumor": "datasets/TCGA/TCGA Lung Adenocarcinoma.tsv",
        "normal": "datasets/TCGA/GTEX Lung.tsv"
    }
}

MAPPING_FILE = "datasets/data/ENSGID_to_NCBIGeneID.txt"
OUTPUT_DIR = "datasets/TCGA"
OUTPUT_FILE = os.path.join(OUTPUT_DIR, "All_Cancer_DEA_Results.xlsx")

# 阈值设置
FC_THRESHOLD = 1.0   # Log2FC 阈值 (绝对值 > 1 代表差异两倍)
P_ADJ_THRESHOLD = 0.05


# ================= 工具函数 =================

def strip_ensembl_version(gene_id):
    """
    将 ENSG ID 统一转换为非版本编号形式：
    ENSG00000198888.2 -> ENSG00000198888
    """
    if pd.isna(gene_id):
        return gene_id
    gene_id = str(gene_id).strip()
    return gene_id.split('.', 1)[0]


def collapse_by_stable_id(df):
    """
    将带版本号的基因索引统一成非版本编号。
    若同一个 stable ID 出现多行（不同版本号或重复），按行均值合并。
    """
    df = df.copy()
    df.index = df.index.map(strip_ensembl_version)
    # 同一个 stable ID 若出现多次，按行均值合并
    df = df.groupby(df.index).mean()
    return df


# ================= 功能函数 =================

def load_mapping_file(filepath):
    """
    读取 ENSG -> Gene Symbol 的映射文件。
    匹配逻辑：只比较 Gene stable ID 的非版本编号。
    """
    print(f"正在读取映射文件: {filepath}...")
    try:
        df = pd.read_csv(filepath, sep='\t')
        df.columns = [c.strip() for c in df.columns]

        # 将带版本号列标准化为非版本编号
        df['Gene stable ID'] = df['Gene stable ID version'].map(strip_ensembl_version)

        # 清理空值和重复
        df['Gene name'] = df['Gene name'].astype(str).str.strip()
        df.loc[df['Gene name'].isin(['', 'nan', 'None']), 'Gene name'] = np.nan

        # 同一个 stable ID 若有多条记录，优先保留第一个非空 Gene name
        df = df.dropna(subset=['Gene stable ID'])
        df = df.sort_values(by=['Gene stable ID'])
        df = df.drop_duplicates(subset=['Gene stable ID'], keep='first')

        mapping = dict(zip(df['Gene stable ID'], df['Gene name']))
        return mapping

    except Exception as e:
        print(f"读取映射文件失败: {e}")
        return {}


def analyze_dataset(cancer_type, paths, gene_mapping):
    """对单个癌种进行差异分析"""
    print(f"\n--- 开始分析: {cancer_type} ---")

    # 1. 读取数据
    try:
        tumor_df = pd.read_csv(paths['tumor'], sep='\t', index_col=0)
        normal_df = pd.read_csv(paths['normal'], sep='\t', index_col=0)
    except FileNotFoundError as e:
        print(f"错误: 找不到文件 - {e}")
        return None

    print(f"原始 Tumor 样本数: {tumor_df.shape[1]}, 原始 Normal 样本数: {normal_df.shape[1]}")
    print(f"原始 Tumor 基因数: {tumor_df.shape[0]}, 原始 Normal 基因数: {normal_df.shape[0]}")

    # 2. 将 tumor / normal 的基因ID统一为非版本编号
    tumor_df = collapse_by_stable_id(tumor_df)
    normal_df = collapse_by_stable_id(normal_df)

    print(f"去版本号后 Tumor 基因数: {tumor_df.shape[0]}, Normal 基因数: {normal_df.shape[0]}")

    # 3. 取基因交集（按非版本编号匹配）
    common_genes = tumor_df.index.intersection(normal_df.index)
    tumor_df = tumor_df.loc[common_genes]
    normal_df = normal_df.loc[common_genes]
    print(f"共有基因数量（按非版本编号匹配）: {len(common_genes)}")

    if len(common_genes) == 0:
        print(f"{cancer_type} 没有可用于分析的共同基因。")
        return None

    # 4. 计算 Log2 Fold Change
    # 假设数据已经是Log2转换过的（如Log2(TPM+1)或类似），直接相减
    print("计算 Log2FC...")
    mean_tumor = tumor_df.mean(axis=1)
    mean_normal = normal_df.mean(axis=1)
    log2fc = mean_tumor - mean_normal

    # 5. 计算 P-value (Welch's t-test，不假设方差相等)
    print("计算 P-value (T-test)...")
    t_stat, p_values = stats.ttest_ind(
        tumor_df,
        normal_df,
        axis=1,
        equal_var=False,
        nan_policy='omit'
    )

    # 处理 NaN
    p_values = np.nan_to_num(p_values, nan=1.0)

    # 6. FDR 校正 (Benjamini-Hochberg)
    print("执行 FDR 校正...")
    reject, p_adj, _, _ = multipletests(p_values, method='fdr_bh')

    # 7. 构建结果 DataFrame
    results = pd.DataFrame({
        'ENSG_ID': common_genes,   # 这里已经是非版本编号
        'Log2FC': log2fc.values,
        'P_value': p_values,
        'FDR': p_adj
    })

    # 8. 映射 Gene Symbol
    results['Gene_Symbol'] = results['ENSG_ID'].map(gene_mapping)
    results['Gene_Symbol'] = results['Gene_Symbol'].fillna(results['ENSG_ID'])

    # 9. 判定上下调
    conditions = [
        (results['FDR'] < P_ADJ_THRESHOLD) & (results['Log2FC'] > FC_THRESHOLD),
        (results['FDR'] < P_ADJ_THRESHOLD) & (results['Log2FC'] < -FC_THRESHOLD)
    ]
    choices = ['Up', 'Down']
    results['Regulation'] = np.select(conditions, choices, default='Stable')

    # 10. 整理列顺序
    results = results[['ENSG_ID', 'Gene_Symbol', 'Log2FC', 'P_value', 'FDR', 'Regulation']]
    results.sort_values('FDR', ascending=True, inplace=True)

    return results


# ================= 主程序 =================

def main():
    # 确保输出目录存在
    if not os.path.exists(OUTPUT_DIR):
        os.makedirs(OUTPUT_DIR)

    # 加载基因映射
    gene_map = load_mapping_file(MAPPING_FILE)

    # 初始化 Excel Writer
    print(f"\n准备保存结果至: {OUTPUT_FILE}")
    with pd.ExcelWriter(OUTPUT_FILE, engine='openpyxl') as writer:
        for cancer, paths in DATASETS.items():
            df_res = analyze_dataset(cancer, paths, gene_map)

            if df_res is not None:
                df_res.to_excel(writer, sheet_name=cancer, index=False)
                print(f"{cancer} 分析完成，已写入 Sheet。")
            else:
                print(f"{cancer} 分析跳过。")

    print("\n所有分析已完成！")


if __name__ == "__main__":
    main()