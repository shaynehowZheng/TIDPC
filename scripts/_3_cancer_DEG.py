import os
import sys
import re
import pandas as pd
import numpy as np
from scipy.stats import ttest_ind
from statsmodels.stats.multitest import multipletests
import matplotlib
matplotlib.use('Agg')  # 非交互式后端
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
from pathlib import Path

DRUG_NAME = "20-Hydroxydihydrorankinidine"
ref_set="ref_CRC"
# 默认的根输出目录
BASE_OUTPUT_DIR = "scripts/results/"
# 默认的输入数据路径
gene_map_path = "datasets/data/ENSGID_to_NCBIGeneID.txt"
HCC_PATHS = {
    "tumor": "datasets/TCGA/expr_TCGA_LIHC.tsv",
    "normal": "datasets/TCGA/expr_GTEX_Liver.tsv" # 假设 GTEX 路径
}
CRC_PATHS = {
    "tumor": "datasets/TCGA/TCGA Colon Adenocarcinoma.tsv",
    "normal": "datasets/TCGA/GTEX Colon.tsv" # 假设 GTEX 路径
}

OSC_PATHS = {
    "tumor": "datasets/TCGA/TCGA Ovarian Serous Cystadenocarcinoma.tsv",
    "normal": "datasets/TCGA/GTEX Ovary.tsv" # 假设 GTEX 路径
}

BC_PATHS = {
    "tumor": "datasets/TCGA/TCGA Breast Invasive Carcinoma.tsv",
    "normal": "datasets/TCGA/GTEX Breast.tsv" # 假设 GTEX 路径
}
AML_PATHS = {
    "tumor": "datasets/TCGA/TCGA Acute Myeloid Leukemia.tsv",
    "normal": "datasets/TCGA/GTEX Blood.tsv" # 假设 GTEX 路径
}
PRAD_PATHS = {
    "tumor": "datasets/TCGA/TCGA Prostate Adenocarcinoma.tsv",
    "normal": "datasets/TCGA/GTEX Prostate.tsv" # 假设 GTEX 路径
}
NSCLC_PATHS = {
    "tumor": "datasets/TCGA/TCGA Lung Adenocarcinoma.tsv",
    "normal": "datasets/TCGA/GTEX Lung.tsv" # 假设 GTEX 路径
}
IPF_PATHS = {
    # GSE70866：病人 BAL 细胞表达矩阵 vs 正常人 BAL 细胞表达矩阵
    # 该文件由前一步脚本生成，行名可以是 ENSG/ENSG.版本号/Gene Symbol，列为样本。
    "tumor": "datasets/TCGA/GSE70866_IPF_gene_expression.tsv",
    "normal": "datasets/TCGA/GSE70866_healthy_gene_expression.tsv"
}

REF_SET_PATHS = {
    "ref_HCC": HCC_PATHS,
    "ref_CRC": CRC_PATHS,
    "ref_OSC": OSC_PATHS,
    "ref_BC": BC_PATHS,
    "ref_AML": AML_PATHS,
    "ref_PRAD": PRAD_PATHS,
    "ref_NSCLC": NSCLC_PATHS,
    "ref_IPF": IPF_PATHS,
}

REF_SET_LABELS = {
    "ref_HCC": ("Tumor", "Normal", "Tumor vs Normal"),
    "ref_CRC": ("Tumor", "Normal", "Tumor vs Normal"),
    "ref_OSC": ("Tumor", "Normal", "Tumor vs Normal"),
    "ref_BC": ("Tumor", "Normal", "Tumor vs Normal"),
    "ref_AML": ("Tumor", "Normal", "Tumor vs Normal"),
    "ref_PRAD": ("Tumor", "Normal", "Tumor vs Normal"),
    "ref_NSCLC": ("Tumor", "Normal", "Tumor vs Normal"),
    "ref_IPF": ("IPF", "Healthy donor", "IPF vs Healthy donor"),
}
# ------------------------------
def read_expr(path: str) -> pd.DataFrame:
    """读取表达矩阵（行=ENSG、ENSG.版本号或 Gene Symbol，列=样本）。"""
    df = pd.read_csv(path, sep="	", header=0)
    if df.empty:
        raise ValueError(f"表达矩阵为空：{path}")

    first_col = df.columns[0]
    df = df.set_index(first_col)
    df.index = df.index.astype(str).str.strip()

    # GEO/GTEx 文件有时会重复同一基因；这里按行名取平均，避免后续 loc 返回重复行。
    df = df.apply(pd.to_numeric, errors="coerce")
    if df.index.has_duplicates:
        df = df.groupby(level=0).mean()

    return df

def strip_version(ensg_series: pd.Index) -> pd.Index:
    """去掉ENSG的版本号（ENSG... .xx）"""
    return ensg_series.to_series().str.replace(r"\.\d+$", "", regex=True).astype(str).values

def load_gene_map(path: str) -> pd.DataFrame:
    """读取基因映射表，输出 gene_name、gene_id、gene_id_nov。

    兼容常见列名：Ensembl Gene ID / Gene stable ID version / Gene name / HGNC symbol 等。
    """
    gm = pd.read_csv(path, sep="	", header=0, dtype=str)
    norm_cols = {c.lower().strip(): c for c in gm.columns}

    def pick_column(candidates):
        for candidate in candidates:
            key = candidate.lower().strip()
            if key in norm_cols:
                return norm_cols[key]
        # 宽松匹配
        for c in gm.columns:
            c_norm = c.lower().strip()
            if any(candidate.lower().strip() in c_norm for candidate in candidates):
                return c
        return None

    gid_col = pick_column([
        "gene stable id version",
        "gene stable id",
        "ensembl gene id",
        "ensembl_gene_id",
        "gene_id",
    ])
    gname_col = pick_column([
        "gene name",
        "hgnc symbol",
        "external gene name",
        "gene symbol",
        "symbol",
        "ncbi gene (formerly entrezgene) accession",
    ])

    if gid_col is None or gname_col is None:
        raise ValueError(
            "基因映射表需要同时包含 Ensembl ID 列和 Gene Symbol 列。"
            f"当前列名为：{gm.columns.tolist()}"
        )

    gm = gm[[gid_col, gname_col]].rename(columns={gid_col: "gene_id", gname_col: "gene_name"})
    gm["gene_id"] = gm["gene_id"].astype(str).str.strip()
    gm["gene_name"] = gm["gene_name"].astype(str).str.strip().str.upper()
    gm = gm[(gm["gene_id"] != "") & (gm["gene_name"] != "") & (gm["gene_name"].str.lower() != "nan")]
    gm["gene_id_nov"] = gm["gene_id"].str.replace(r"\.\d+$", "", regex=True)
    gm = gm.drop_duplicates(subset=["gene_name"]).reset_index(drop=True)
    return gm[["gene_name", "gene_id", "gene_id_nov"]]

def ensure_subset(df: pd.DataFrame, genes: list, gene_map: pd.DataFrame | None = None) -> pd.DataFrame:
    """在表达矩阵中定位指定基因。

    支持三类表达矩阵行名：
    1. Gene Symbol，例如 TP53；
    2. ENSG，例如 ENSG00000141510；
    3. ENSG.版本号，例如 ENSG00000141510.18。
    """
    df_index = pd.Index(df.index.astype(str).str.strip())
    direct_exact = {idx: idx for idx in df_index}
    direct_upper = {idx.upper(): idx for idx in df_index}

    df_idx_nov = pd.Index(strip_version(df_index))
    ensg_nov_to_full = dict(zip(df_idx_nov, df_index))

    sym2ensg = {}
    if gene_map is not None and not gene_map.empty:
        sym2ensg = dict(zip(gene_map["gene_name"].astype(str).str.upper(), gene_map["gene_id_nov"]))

    found = {}
    not_found = []
    for raw_gene in genes:
        gene = str(raw_gene).strip()
        gene_upper = gene.upper()
        gene_nov = re.sub(r"\.\d+$", "", gene)
        matched_row = None

        # 1) 直接匹配行名：支持 Gene Symbol、ENSG、ENSG.版本号。
        if gene in direct_exact:
            matched_row = direct_exact[gene]
        elif gene_upper in direct_upper:
            matched_row = direct_upper[gene_upper]
        elif gene_nov in ensg_nov_to_full:
            matched_row = ensg_nov_to_full[gene_nov]
        else:
            # 2) Gene Symbol -> ENSG，再匹配表达矩阵行名。
            ensg_nov = sym2ensg.get(gene_upper)
            if ensg_nov is not None and ensg_nov in ensg_nov_to_full:
                matched_row = ensg_nov_to_full[ensg_nov]

        if matched_row is not None:
            found[gene_upper] = matched_row
        else:
            not_found.append(gene)

    if not found:
        preview = ", ".join(not_found[:10])
        raise ValueError(
            "所选基因均未匹配到表达矩阵，请检查基因映射或表达矩阵行名。"
            f"未匹配示例：{preview}"
        )

    sub = df.loc[list(found.values())].copy()
    sub.index = list(found.keys())
    return sub

def log2p1(df: pd.DataFrame) -> pd.DataFrame:
    """log2(TPM + 1)，避免极端值与0"""
    return np.log2(2**df.astype(float) + 1.0)

def cohens_d(x: np.ndarray, y: np.ndarray) -> float:
    """Cohen's d（Welch 版本）"""
    x = np.asarray(x, dtype=float); y = np.asarray(y, dtype=float)
    nx, ny = len(x), len(y)
    if nx < 2 or ny < 2:
        return np.nan
    vx, vy = x.var(ddof=1), y.var(ddof=1)
    s = np.sqrt(((nx - 1) * vx + (ny - 1) * vy) / (nx + ny - 2))
    if s == 0: 
        return 0.0
    return (x.mean() - y.mean()) / s


def safe_neg_log10_pvalue(p):
    """Return -log10(p) without creating inf for p=0."""
    try:
        p = float(p)
    except (TypeError, ValueError):
        return np.nan
    if not np.isfinite(p):
        return np.nan
    if p <= 0:
        p = np.nextafter(0, 1)
    return -np.log10(p)


def compare_groups(tumor_df: pd.DataFrame, normal_df: pd.DataFrame) -> pd.DataFrame:
    """差异结果表计算"""
    rows = []
    for g in tumor_df.index:
        xt = tumor_df.loc[g].dropna().values
        xn = normal_df.loc[g].dropna().values
        
        # 原始脚本的 DEG 分析逻辑
        if len(xt) >= 2 and len(xn) >= 2:
            stat, p = ttest_ind(xt, xn, equal_var=False)
        else:
            stat, p = np.nan, np.nan
            
        log10_p = safe_neg_log10_pvalue(p)
        
        # 计算平均值和 log2FC
        t_mean = np.mean(xt) if len(xt) > 0 else np.nan
        n_mean = np.mean(xn) if len(xn) > 0 else np.nan
        log2fc_mean = (t_mean - n_mean) if (len(xt)>0 and len(xn)>0) else np.nan
        
        res = {
            "gene": g,
            "tumor_mean": t_mean,
            "normal_mean": n_mean,
            "log2FC_mean": log2fc_mean,
            "cohens_d": cohens_d(xt, xn),
            "pval_welch_t": p,
            "log10_p": log10_p
        }
        rows.append(res)
        
    out = pd.DataFrame(rows).set_index("gene")
    
    # BH-FDR 多重校正
    if out["pval_welch_t"].notna().sum() > 0:
        m = out["pval_welch_t"].values
        mask = ~np.isnan(m)
        padj = np.full_like(m, np.nan, dtype=float)
        padj[mask] = multipletests(m[mask], method="fdr_bh")[1]
        out["FDR_BH"] = padj
        safe_fdr = pd.to_numeric(out["FDR_BH"], errors="coerce")
        safe_fdr = safe_fdr.where(safe_fdr > 0, np.nextafter(0, 1))
        out["log10_adjp"] = -np.log10(safe_fdr)
    else:
        out["FDR_BH"] = np.nan
    
    # 新增 UpDown 列
    out["UpDown"] = "stable"
    up_mask = (out["log2FC_mean"] > 0)
    down_mask = (out["log2FC_mean"] < 0)
    out.loc[up_mask, "UpDown"] = "up-regulated"
    out.loc[down_mask, "UpDown"] = "down-regulated"
    
    out = out.sort_values(["FDR_BH", "pval_welch_t", "log2FC_mean"], ascending=[True, True, False])
    return out

# ------------------------------
# 封装的主函数
# ------------------------------
def analyze_cancer_degs(
    drug_name: str,
    ref_set: str,
) -> dict:
    """
    对药物显著性靶点在参考疾病数据中的差异表达进行分析并绘图。

    Args:
        drug_name: 药物名称，用于确定输入文件路径和输出文件夹/文件名。
            - True (默认): 正常计算并保存结果。
            - False: 在保存结果前，将 log10_p 和 log2FC_mean 列的值全部改为 0。
        base_output_dir: 结果文件保存的根目录 (默认: scripts/results/)。
        tumor_path: 肿瘤样本表达矩阵路径。
        normal_path: 正常样本表达矩阵路径。
        gene_map_path: 基因ID映射文件路径。
        
    Returns:
        一个包含输出文件路径的字典。
    """
    if ref_set not in REF_SET_PATHS:
        raise ValueError(f"无效的参考基因组: {ref_set}")

    PATHS = REF_SET_PATHS[ref_set]
    case_label, control_label, comparison_label = REF_SET_LABELS.get(
        ref_set,
        ("Tumor", "Normal", "Tumor vs Normal")
    )
    tumor_path = PATHS["tumor"]
    normal_path = PATHS["normal"]
    output_dir = Path(BASE_OUTPUT_DIR) / drug_name
    
    # 输入文件路径 (来自上一个脚本的输出)
    significant_genes_path = output_dir / f"{drug_name}_significant_genes.csv"
    
    # 输出文件路径 (根据用户要求重命名)
    output_deg_path = output_dir / f"{drug_name}_{ref_set}_DEGs.csv"
    output_plot_path = output_dir / f"{drug_name}_{ref_set}_DEGs_plot.png"
    
    output_files = {}

    # 确保输出目录存在
    os.makedirs(output_dir, exist_ok=True)

    # 检查所有文件是否存在
    for path in [significant_genes_path, tumor_path, normal_path, gene_map_path]:
        if not Path(path).exists():
            print(f"❌ 错误：文件未找到 -> {path}")
            return output_files

    # 1. 读取显著性基因列表
    print(f"📖 正在从 {significant_genes_path} 读取显著性基因...")
    try:
        # 使用 str 类型读取以避免 pandas 自动类型转换问题 (原脚本是这样做的)
        sig_genes_df = pd.read_csv(significant_genes_path, header=0, dtype=str)
        sig_genes_df = sig_genes_df.drop_duplicates(subset=['Gene Symbol'])
        # 筛选 significant 为 True 的基因（需处理 str.lower() 兼容性）
        genes_to_analyze = sig_genes_df[
            sig_genes_df['significant'].astype(str).str.lower() == 'true'
        ]['Gene Symbol'].tolist()
    except KeyError as e:
        print(f"❌ 错误: 要求的列在CSV文件中不存在。错误详情: {e}")
        return output_files
    
    if not genes_to_analyze:
        print("⚠️ 未找到任何显著性基因，程序终止。")
        return output_files

    # 2. 读取表达矩阵和基因映射表
    print("📖 正在读取表达数据...")
    try:
        tumor_df_full = read_expr(tumor_path)
        normal_df_full = read_expr(normal_path)
        gene_map = load_gene_map(gene_map_path)
    except Exception as e:
        print(f"❌ 错误: 表达数据或基因映射表读取失败。错误详情: {e}")
        return output_files


    # 3. 筛选基因子集， log2(TPM+1) 转换
    print(f"🧬 正在筛选 {len(genes_to_analyze)} 个指定的基因...")
    try:
        tumor_sub = ensure_subset(tumor_df_full, genes_to_analyze, gene_map)
        normal_sub = ensure_subset(normal_df_full, genes_to_analyze, gene_map)
        tumor_log = log2p1(tumor_sub)
        normal_log = log2p1(normal_sub)
    except ValueError as e:
        print(f"❌ 错误: 基因子集筛选失败。错误详情: {e}")
        return output_files
    

    # 4. 差异分析
    print("🔬 正在进行差异分析...")
    deg = compare_groups(tumor_log, normal_log)

    # 6. 保存结果 CSV (重命名为 HJT F2-3_HCC DEGs.csv)
    deg.to_csv(output_deg_path, index=True)
    output_files['deg_csv'] = str(output_deg_path)
    print(f"✅ 差异结果已保存: {output_deg_path}")
    print("\n--- 结果预览 ---")
    print(deg[["tumor_mean", "normal_mean", "log2FC_mean", "UpDown", "cohens_d", "pval_welch_t", "FDR_BH"]].round(4).head())
    print("------------------")

    # 7. 绘图部分
    print("\n📊 正在生成图表...")

    # 如果显著性基因太多，只画前50个
    genes_for_plot = deg.index.tolist()[:50]
    
    # 准备绘图数据 (再次筛选，因为只画前50个)
    tumor_sub_log_plot = log2p1(ensure_subset(tumor_df_full, genes_for_plot, gene_map))
    normal_sub_log_plot = log2p1(ensure_subset(normal_df_full, genes_for_plot, gene_map))

    fig, ax = plt.subplots(figsize=(15, 8))

    # 设置箱型图位置
    positions_tumor = np.arange(len(genes_for_plot)) * 2 - 0.4
    positions_normal = np.arange(len(genes_for_plot)) * 2 + 0.4

    data_tumor = [tumor_sub_log_plot.loc[gene].dropna().values for gene in genes_for_plot]
    data_normal = [normal_sub_log_plot.loc[gene].dropna().values for gene in genes_for_plot]

    # 绘制箱型图
    bpl = ax.boxplot(data_tumor, positions=positions_tumor, widths=0.6,
                     patch_artist=True, boxprops=dict(facecolor='orange', alpha=0.7), showfliers=False)
    bpr = ax.boxplot(data_normal, positions=positions_normal, widths=0.6,
                     patch_artist=True, boxprops=dict(facecolor='blue', alpha=0.7), showfliers=False)

    # 添加显著性星号 (基于 deg 结果, 则 FDR_BH=1.0, 不会显示星号)
    deg_for_plot = deg.loc[genes_for_plot]
    for i, gene in enumerate(genes_for_plot):
        fdr = deg_for_plot.loc[gene, 'FDR_BH']
        significance = ""
        if fdr <= 0.001:
            significance = "***"
        elif fdr <= 0.01:
            significance = "**"
        elif fdr <= 0.05:
            significance = "*"

        if significance:
            # 找到最大值作为星号的高度
            y_max_tumor = np.max(data_tumor[i]) if len(data_tumor[i]) > 0 else 0
            y_max_normal = np.max(data_normal[i]) if len(data_normal[i]) > 0 else 0
            y_max = max(y_max_tumor, y_max_normal)
            
            x1, x2 = positions_tumor[i], positions_normal[i]
            y, h, col = y_max + 0.5, 0.2, "black"
            ax.plot([x1, x1, x2, x2], [y, y+h, y+h, y], lw=1.5, c=col)
            ax.text((x1+x2)*.5, y+h+0.1, significance, ha='center', va='bottom',
                    fontsize=14, color=col)

    # 样式设置
    ax.set_facecolor('white')
    ax.set_ylabel('Expression')
    ax.set_title(f'Gene Expression Comparison: {comparison_label} (Top {len(genes_for_plot)} Genes for {drug_name})', fontsize=16)
    ax.set_xticks(np.arange(len(genes_for_plot)) * 2)
    ax.set_xticklabels(genes_for_plot, rotation=45, ha='right')
    ax.grid(axis='y', linestyle='--', alpha=0.5)
    ax.legend([bpl["boxes"][0], bpr["boxes"][0]], [f'{case_label} (Orange)', f'{control_label} (Blue)'])

    plt.tight_layout()
    plt.savefig(output_plot_path, dpi=300)
    plt.close(fig)
    output_files['plot_png'] = str(output_plot_path)
    print(f"✅ 图表已生成并保存至 {output_plot_path}。")
    
    return output_files

# --- 示例调用（可选，请确保文件路径存在） ---
if __name__ == "__main__":
    # 请根据您的实际环境修改文件路径
    # WARNING: 默认路径可能不适用于您的系统，请修改 DEFAULT_PATHS
    
    # 示例: 正常运行
    result_files_hcc_ref = analyze_cancer_degs(DRUG_NAME, ref_set)
    # print("\n正常参考 HCC DEGs 运行结果:", result_files_hcc_ref)