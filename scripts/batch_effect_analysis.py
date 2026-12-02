"""
Batch Effect Analysis – Thermal Proteomics (TPP)
=================================================
Compares two dataset sources:
  - Batch 1 (Public): published eLife data
  - Batch 2 (Lab):    in-house experimental data

Pipeline:
  1. Data loading & integration
  2. Batch effect visualisation (PCA, t-SNE, correlation heatmap, distributions)
  3. ComBat batch correction
  4. Post-correction evaluation
"""

import os
import glob
import warnings
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import seaborn as sns
from pathlib import Path
from scipy import stats
from scipy.stats import pearsonr, spearmanr
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from sklearn.manifold import TSNE
from pycombat import Combat

warnings.filterwarnings("ignore")

# ── Output directory ────────────────────────────────────────────────────────
OUT_DIR = Path("results/batch_effect")
OUT_DIR.mkdir(parents=True, exist_ok=True)

# ── Colour palette ──────────────────────────────────────────────────────────
PALETTE = {
    "Public": "#4C72B0",   # blue  – public data
    "Lab":    "#DD8452",   # orange – lab data
}
STYLE = {
    "font.family": "DejaVu Sans",
    "axes.spines.top": False,
    "axes.spines.right": False,
    "figure.dpi": 150,
    "savefig.dpi": 150,
    "savefig.bbox": "tight",
}
plt.rcParams.update(STYLE)


# ══════════════════════════════════════════════════════════════════════════════
# 1. 数据加载
# ══════════════════════════════════════════════════════════════════════════════

def load_public_data(supp1_path: str, supp4_path: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    加载公开数据集。
    supp1: 化合物信息表
    supp4: 热蛋白质组学矩阵（蛋白质 × 样本）
    返回: (化合物信息 df, 宽格式表达矩阵 df)
    """
    print("  [1/2] 加载公开数据集化合物信息 ...")
    compound_info = pd.read_excel(supp1_path, engine="openpyxl")
    # 规范列名（可能存在空格）
    compound_info.columns = compound_info.columns.str.strip()
    print(f"        化合物数: {len(compound_info)}, 列: {list(compound_info.columns)}")

    print("  [2/2] 加载公开数据集表达矩阵 ...")
    expr_raw = pd.read_excel(supp4_path, engine="openpyxl", index_col=0)
    print(f"        矩阵维度: {expr_raw.shape} (蛋白质 × 样本)")

    # 从列名提取化合物名（格式：CompoundName_Log2FC_RepN）
    # DMSO 列单独保留作参考，其余为药物处理
    return compound_info, expr_raw


def load_lab_data(summary_path: str, test_dir: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    加载实验室数据集。
    summary: 化合物信息
    test_dir: 每个化合物一个 CSV 文件
    返回: (化合物信息 df, 宽格式表达矩阵 df)
    """
    print("  [1/2] 加载实验室数据集化合物信息 ...")
    compound_info = pd.read_csv(summary_path)
    compound_info.columns = compound_info.columns.str.strip()
    print(f"        化合物数: {len(compound_info)}, 列: {list(compound_info.columns)}")

    print("  [2/2] 加载实验室各化合物 CSV 文件 ...")
    csv_files = glob.glob(os.path.join(test_dir, "*.csv"))
    if not csv_files:
        raise FileNotFoundError(f"在 {test_dir} 下未找到任何 CSV 文件")

    frames = {}
    dup_report = []
    for f in sorted(csv_files):
        compound_name = Path(f).stem          # 文件名即化合物名
        df = pd.read_csv(f)
        df.columns = df.columns.str.strip()
        if "Gene Symbol" not in df.columns or "log2_FC" not in df.columns:
            print(f"        ⚠️  {Path(f).name} 缺少必要列，跳过")
            continue

        # 去除基因名为空的行
        df = df.dropna(subset=["Gene Symbol"])
        df["Gene Symbol"] = df["Gene Symbol"].astype(str).str.strip()

        # 检测并处理文件内重复基因名（取 log2_FC 均值）
        dup_genes = df["Gene Symbol"][df["Gene Symbol"].duplicated()].unique()
        if len(dup_genes) > 0:
            dup_report.append(f"{Path(f).name}: {len(dup_genes)} 个重复基因（取均值）")
            df = df.groupby("Gene Symbol", as_index=True)["log2_FC"].mean()
        else:
            df = df.set_index("Gene Symbol")["log2_FC"]

        frames[compound_name] = df

    if dup_report:
        print(f"        ℹ️  检测到文件内重复基因，已取均值处理:")
        for msg in dup_report:
            print(f"           · {msg}")

    if not frames:
        raise ValueError("实验室数据：没有成功加载任何化合物文件")

    # 合并：各文件基因集可能不同，outer join 保留并集，缺失值为 NaN
    expr_lab = pd.DataFrame(frames)          # 蛋白质 × 化合物
    print(f"        加载化合物数: {len(frames)}, 覆盖蛋白质数: {expr_lab.shape[0]}")
    return compound_info, expr_lab


def parse_public_matrix(expr_raw: pd.DataFrame) -> pd.DataFrame:
    """
    从公开数据宽格式矩阵中提取每个化合物的均值（Rep1+Rep2 取均值）。
    列名格式: CompoundName_Log2FC_RepN
    返回: 蛋白质 × 化合物（每个化合物取均值）
    """
    # 分解列名
    col_info = []
    for col in expr_raw.columns:
        parts = col.rsplit("_", 2)            # 从右切，最多切2刀
        if len(parts) == 3:
            compound, _, rep = parts
        else:
            compound = col
            rep = "Rep1"
        col_info.append({"col": col, "compound": compound, "rep": rep})
    col_df = pd.DataFrame(col_info)

    # 按化合物聚合（取均值）
    compound_means = {}
    for compound, grp in col_df.groupby("compound"):
        cols = grp["col"].tolist()
        compound_means[compound] = expr_raw[cols].mean(axis=1)

    return pd.DataFrame(compound_means)


# ══════════════════════════════════════════════════════════════════════════════
# 2. 数据整合：取两个批次共有的蛋白质
# ══════════════════════════════════════════════════════════════════════════════

def integrate_datasets(
    expr_public: pd.DataFrame,
    expr_lab: pd.DataFrame,
    min_nonmissing_frac: float = 0.5,
) -> tuple[pd.DataFrame, pd.Series]:
    """
    整合两个批次的表达矩阵。

    公开数据索引格式: GENE_UniprotID（如 KDM1A_O60341）
    实验室数据索引:    基因名（如 IPO7）

    策略：从公开数据索引中提取基因名（下划线前部分），与实验室数据对齐。

    返回:
        combined_df : 蛋白质 × 样本（已对齐，非DMSO列）
        batch_labels: 每个样本所属批次（"Public" / "Lab"）
    """
    print("\n── 整合数据集 ──────────────────────────────────────────────")

    # 从公开数据索引提取基因名
    expr_public = expr_public.copy()
    expr_public.index = expr_public.index.str.split("_").str[0]
    expr_public.index.name = "Gene"

    expr_lab = expr_lab.copy()
    expr_lab.index.name = "Gene"

    # 去重（公开数据同一基因可能对应多条蛋白质）
    expr_public = expr_public.groupby(expr_public.index).mean()
    expr_lab    = expr_lab.groupby(expr_lab.index).mean()

    # 去除 DMSO 列（不是真正的药物处理）
    pub_drug_cols = [c for c in expr_public.columns if "DMSO" not in c.upper()]
    expr_public = expr_public[pub_drug_cols]

    # 共有基因
    common_genes = expr_public.index.intersection(expr_lab.index)
    print(f"  公开数据基因数: {len(expr_public.index)}")
    print(f"  实验室数据基因数: {len(expr_lab.index)}")
    print(f"  共有基因数: {len(common_genes)}")

    if len(common_genes) < 10:
        raise ValueError("共有基因数过少（<10），请检查基因名匹配策略")

    pub_sub = expr_public.loc[common_genes]
    lab_sub = expr_lab.loc[common_genes]

    # 重命名列，避免冲突
    pub_sub.columns = [f"Pub_{c}" for c in pub_sub.columns]
    lab_sub.columns = [f"Lab_{c}" for c in lab_sub.columns]

    combined = pd.concat([pub_sub, lab_sub], axis=1)

    # 过滤缺失值过多的蛋白质
    frac_ok = combined.notna().mean(axis=1)
    combined = combined[frac_ok >= min_nonmissing_frac]
    print(f"  过滤后保留蛋白质数 (缺失率<{1-min_nonmissing_frac:.0%}): {len(combined)}")

    # 填充剩余缺失值（用基因行均值填充）
    combined = combined.apply(lambda row: row.fillna(row.mean()), axis=1)

    # 批次标签
    batch_labels = pd.Series(
        ["Public"] * len(pub_sub.columns) + ["Lab"] * len(lab_sub.columns),
        index=combined.columns,
        name="Batch"
    )

    return combined, batch_labels


# ══════════════════════════════════════════════════════════════════════════════
# 3. 批次效应可视化
# ══════════════════════════════════════════════════════════════════════════════

def _batch_colors(batch_labels: pd.Series) -> list:
    return [PALETTE[b] for b in batch_labels]


def plot_value_distribution(combined: pd.DataFrame, batch_labels: pd.Series,
                             suffix: str = "before") -> None:
    """每个样本 log2FC 分布的箱线图 + 小提琴图"""
    fig, axes = plt.subplots(1, 2, figsize=(16, 5))

    # 箱线图
    ax = axes[0]
    data_T = combined.T.copy()
    data_T.index = [f"{i+1}" for i in range(len(data_T))]
    positions = range(len(data_T))
    colors = _batch_colors(batch_labels)

    bp = ax.boxplot(
        [combined[col].dropna().values for col in combined.columns],
        positions=list(positions),
        patch_artist=True,
        showfliers=False,
        widths=0.6,
        medianprops=dict(color="white", linewidth=1.5),
    )
    for patch, color in zip(bp["boxes"], colors):
        patch.set_facecolor(color)
        patch.set_alpha(0.8)

    ax.set_xticks([])
    ax.set_xlabel("Samples  (left: Public · right: Lab)", fontsize=10)
    ax.set_ylabel("log2 Fold Change", fontsize=10)
    ax.set_title(f"Per-sample log2FC Distribution ({suffix})", fontsize=12, fontweight="bold")
    ax.axhline(0, color="gray", linestyle="--", linewidth=0.8, alpha=0.6)

    patches = [mpatches.Patch(color=v, label=k) for k, v in PALETTE.items()]
    ax.legend(handles=patches, fontsize=9)

    # 密度图（所有样本叠加按批次着色）
    ax2 = axes[1]
    for col, batch in zip(combined.columns, batch_labels):
        vals = combined[col].dropna()
        vals.plot.density(ax=ax2, color=PALETTE[batch], alpha=0.3, linewidth=1)

    ax2.set_xlabel("log2 Fold Change", fontsize=10)
    ax2.set_ylabel("Density", fontsize=10)
    ax2.set_title(f"log2FC Density Distribution ({suffix})", fontsize=12, fontweight="bold")
    ax2.axvline(0, color="gray", linestyle="--", linewidth=0.8)
    ax2.legend(handles=patches, fontsize=9)

    plt.tight_layout()
    fig.savefig(OUT_DIR / f"01_distribution_{suffix}.png")
    plt.close(fig)
    print(f"  ✔ Saved: 01_distribution_{suffix}.png")


def _outlier_labels(coords_2d: np.ndarray, sample_names: list,
                    z_thresh: float = 2.0) -> list[tuple]:
    """
    Return (index, label, x, y) for points whose Mahalanobis-like z-score
    in the 2-D PCA plane exceeds z_thresh.
    Compound name is extracted from column label: Pub_CompoundName → CompoundName.
    """
    from scipy.spatial.distance import mahalanobis
    from numpy.linalg import inv

    cov = np.cov(coords_2d.T)
    try:
        VI = inv(cov)
    except np.linalg.LinAlgError:
        VI = np.eye(2)

    center = coords_2d.mean(axis=0)
    dists = np.array([mahalanobis(pt, center, VI) for pt in coords_2d])

    # z-score of Mahalanobis distances
    mu, sd = dists.mean(), dists.std()
    z = (dists - mu) / (sd + 1e-9)

    outliers = []
    for i, (zi, name) in enumerate(zip(z, sample_names)):
        if zi > z_thresh:
            # strip Pub_ / Lab_ prefix to get compound name
            label = name.split("_", 1)[1] if "_" in name else name
            outliers.append((i, label, coords_2d[i, 0], coords_2d[i, 1]))
    return outliers


def _annotate_outliers(ax, outliers: list, fontsize: int = 7,
                        text_color: str = "#222222") -> None:
    """Add non-overlapping text labels for outlier points."""
    from matplotlib.patheffects import withStroke
    texts = []
    for (_, label, x, y) in outliers:
        txt = ax.text(
            x, y, f" {label}",
            fontsize=fontsize, color=text_color, va="center",
            path_effects=[withStroke(linewidth=2, foreground="white")],
            clip_on=True,
        )
        texts.append(txt)
    # Best-effort nudge to reduce overlap (requires adjustText if available)
    try:
        from adjustText import adjust_text
        adjust_text(texts, ax=ax, expand_points=(1.3, 1.5),
                    arrowprops=dict(arrowstyle="-", color="gray", lw=0.6))
    except ImportError:
        pass


def plot_pca(combined: pd.DataFrame, batch_labels: pd.Series,
             suffix: str = "before", n_components: int = 10,
             point_alpha: float = 0.3, outlier_z: float = 2.0) -> None:
    """
    PCA scatter plot (PC1 vs PC2 and PC2 vs PC3).
    Points are semi-transparent; statistically outlying samples are annotated
    with their compound name (Mahalanobis z-score > outlier_z).
    """
    X = combined.T.values          # samples × features
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    pca = PCA(n_components=min(n_components, X.shape[0], X.shape[1]))
    coords = pca.fit_transform(X_scaled)
    var_exp = pca.explained_variance_ratio_ * 100

    colors = _batch_colors(batch_labels)
    sample_names = list(combined.columns)

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    for ax, (xi, yi) in zip(axes, [(0, 1), (1, 2)]):
        ax.scatter(
            coords[:, xi], coords[:, yi],
            c=colors, s=80,
            alpha=point_alpha,
            edgecolors="white", linewidths=0.4,
        )

        # Detect & label outliers in this 2-D projection
        coords_2d = coords[:, [xi, yi]]
        outliers = _outlier_labels(coords_2d, sample_names, z_thresh=outlier_z)
        if outliers:
            ox = [o[2] for o in outliers]
            oy = [o[3] for o in outliers]
            ax.scatter(ox, oy, s=120, facecolors="none",
                       edgecolors="#E74C3C", linewidths=1.2, zorder=5)
            _annotate_outliers(ax, outliers)

        ax.set_xlabel(f"PC{xi+1} ({var_exp[xi]:.1f}%)", fontsize=10)
        ax.set_ylabel(f"PC{yi+1} ({var_exp[yi]:.1f}%)", fontsize=10)
        ax.set_title(f"PCA  PC{xi+1} vs PC{yi+1}  ({suffix})", fontsize=11, fontweight="bold")

        patches = [mpatches.Patch(color=v, label=k) for k, v in PALETTE.items()]
        ax.legend(handles=patches, fontsize=9)

    plt.tight_layout()
    fig.savefig(OUT_DIR / f"02_pca_{suffix}.png")
    plt.close(fig)

    # Scree plot
    fig2, ax = plt.subplots(figsize=(6, 4))
    ax.bar(range(1, len(var_exp)+1), var_exp, color="#4C72B0", alpha=0.8)
    ax.plot(range(1, len(var_exp)+1), np.cumsum(var_exp),
            color="#DD8452", marker="o", linewidth=1.5, markersize=4,
            label="Cumulative variance")
    ax.set_xlabel("Principal Component", fontsize=10)
    ax.set_ylabel("Variance Explained (%)", fontsize=10)
    ax.set_title(f"PCA Scree Plot ({suffix})", fontsize=11, fontweight="bold")
    ax.legend(fontsize=9)
    plt.tight_layout()
    fig2.savefig(OUT_DIR / f"02_pca_scree_{suffix}.png")
    plt.close(fig2)
    print(f"  ✔ Saved: 02_pca_{suffix}.png, 02_pca_scree_{suffix}.png")

    return coords, var_exp


def plot_sample_correlation_heatmap(combined: pd.DataFrame, batch_labels: pd.Series,
                                     suffix: str = "before") -> None:
    """样本间 Pearson 相关性热图"""
    corr = combined.corr(method="pearson")

    # 排列颜色条
    batch_colors_map = pd.Series(
        [PALETTE[b] for b in batch_labels], index=combined.columns
    )

    fig_size = max(8, len(combined.columns) * 0.35)
    fig, ax = plt.subplots(figsize=(fig_size + 1, fig_size))

    sns.heatmap(
        corr,
        ax=ax,
        cmap="RdBu_r",
        vmin=-1, vmax=1,
        center=0,
        xticklabels=False,
        yticklabels=False,
        linewidths=0,
        cbar_kws={"shrink": 0.6, "label": "Pearson r"},
    )

    # Batch separator line
    n_pub = batch_labels.value_counts().get("Public", 0)
    ax.axhline(n_pub, color="black", linewidth=1.5)
    ax.axvline(n_pub, color="black", linewidth=1.5)

    ax.set_title(f"Sample–Sample Pearson Correlation Heatmap ({suffix})", fontsize=12, fontweight="bold")
    patches = [mpatches.Patch(color=v, label=k) for k, v in PALETTE.items()]
    ax.legend(handles=patches, bbox_to_anchor=(1.15, 1), loc="upper left", fontsize=9)

    plt.tight_layout()
    fig.savefig(OUT_DIR / f"03_sample_correlation_{suffix}.png")
    plt.close(fig)
    print(f"  ✔ Saved: 03_sample_correlation_{suffix}.png")


def plot_batch_mean_comparison(combined: pd.DataFrame, batch_labels: pd.Series,
                                suffix: str = "before") -> None:
    """
    批次均值 vs 均值散点图：
    X 轴 = 公开数据各蛋白质均值，Y 轴 = 实验室数据各蛋白质均值
    """
    pub_cols  = batch_labels[batch_labels == "Public"].index.tolist()
    lab_cols  = batch_labels[batch_labels == "Lab"].index.tolist()

    pub_mean = combined[pub_cols].mean(axis=1)
    lab_mean = combined[lab_cols].mean(axis=1)

    r, p = pearsonr(pub_mean.dropna(), lab_mean.reindex(pub_mean.dropna().index).dropna())

    fig, ax = plt.subplots(figsize=(6, 6))
    ax.scatter(pub_mean, lab_mean, s=5, alpha=0.4, color="#555555")

    lim = max(abs(pub_mean).max(), abs(lab_mean).max()) * 1.1
    ax.set_xlim(-lim, lim)
    ax.set_ylim(-lim, lim)
    ax.axhline(0, color="gray", linewidth=0.7, linestyle="--")
    ax.axvline(0, color="gray", linewidth=0.7, linestyle="--")
    ax.plot([-lim, lim], [-lim, lim], color="red", linewidth=1, linestyle="--", label="y=x")

    # 回归线
    m, b = np.polyfit(pub_mean.dropna(), lab_mean.reindex(pub_mean.dropna().index).dropna(), 1)
    xs = np.linspace(-lim, lim, 100)
    ax.plot(xs, m * xs + b, color="#4C72B0", linewidth=1.5, label=f"Linear fit  r={r:.3f}, p={p:.2e}")

    ax.set_xlabel("Public batch  mean log2FC", fontsize=10)
    ax.set_ylabel("Lab batch  mean log2FC", fontsize=10)
    ax.set_title(f"Protein-wise Mean log2FC: Public vs Lab ({suffix})", fontsize=11, fontweight="bold")
    ax.legend(fontsize=9)

    plt.tight_layout()
    fig.savefig(OUT_DIR / f"04_mean_comparison_{suffix}.png")
    plt.close(fig)
    print(f"  ✔ Saved: 04_mean_comparison_{suffix}.png")


def plot_tsne(combined: pd.DataFrame, batch_labels: pd.Series,
              suffix: str = "before") -> None:
    """t-SNE 降维可视化"""
    if combined.shape[1] < 5:
        print("  ⚠️  Too few samples for t-SNE, skipping")
        return

    X = combined.T.values
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    # 先用 PCA 降至 min(50, n_features) 维
    n_pca = min(50, X_scaled.shape[0] - 1, X_scaled.shape[1])
    pca = PCA(n_components=n_pca)
    X_pca = pca.fit_transform(X_scaled)

    perp = min(30, X.shape[0] // 2 - 1)
    perp = max(perp, 2)
    tsne = TSNE(n_components=2, perplexity=perp, random_state=42, max_iter=1000)
    coords = tsne.fit_transform(X_pca)

    colors = _batch_colors(batch_labels)
    fig, ax = plt.subplots(figsize=(7, 6))
    ax.scatter(coords[:, 0], coords[:, 1],
               c=colors, s=80, alpha=0.85, edgecolors="white", linewidths=0.5)
    ax.set_xlabel("t-SNE 1", fontsize=10)
    ax.set_ylabel("t-SNE 2", fontsize=10)
    ax.set_title(f"t-SNE Visualisation ({suffix})", fontsize=12, fontweight="bold")
    patches = [mpatches.Patch(color=v, label=k) for k, v in PALETTE.items()]
    ax.legend(handles=patches, fontsize=9)

    plt.tight_layout()
    fig.savefig(OUT_DIR / f"05_tsne_{suffix}.png")
    plt.close(fig)
    print(f"  ✔ Saved: 05_tsne_{suffix}.png")


def compute_batch_metrics(combined: pd.DataFrame, batch_labels: pd.Series) -> dict:
    """
    量化批次效应指标：
    1. 批次内 vs 批次间中位相关性差异
    2. PCA PC1 分离度（批次间 PC1 均值之差 / 总标准差）
    3. 每个蛋白质的批次效应 t 统计量分布
    """
    pub_cols = batch_labels[batch_labels == "Public"].index.tolist()
    lab_cols = batch_labels[batch_labels == "Lab"].index.tolist()

    corr = combined.corr()

    # 批次内相关
    intra_pub = corr.loc[pub_cols, pub_cols].values[np.triu_indices(len(pub_cols), k=1)]
    intra_lab = corr.loc[lab_cols, lab_cols].values[np.triu_indices(len(lab_cols), k=1)]
    inter      = corr.loc[pub_cols, lab_cols].values.flatten()

    intra_all = np.concatenate([intra_pub, intra_lab])

    # PCA 分离度
    X_scaled = StandardScaler().fit_transform(combined.T)
    pca = PCA(n_components=min(5, X_scaled.shape[0] - 1))
    pc = pca.fit_transform(X_scaled)
    pc1 = pc[:, 0]
    sep = abs(pc1[batch_labels == "Public"].mean() - pc1[batch_labels == "Lab"].mean()) / pc1.std()

    # 蛋白质水平 t 检验（批次间）
    t_stats, p_vals = [], []
    for gene in combined.index:
        g1 = combined.loc[gene, pub_cols].dropna()
        g2 = combined.loc[gene, lab_cols].dropna()
        if len(g1) >= 2 and len(g2) >= 2:
            t, p = stats.ttest_ind(g1, g2)
            t_stats.append(t)
            p_vals.append(p)

    sig_frac = np.mean(np.array(p_vals) < 0.05)

    metrics = {
        "intra_batch_median_corr": float(np.nanmedian(intra_all)),
        "inter_batch_median_corr": float(np.nanmedian(inter)),
        "corr_gap": float(np.nanmedian(intra_all) - np.nanmedian(inter)),
        "pc1_separation": float(sep),
        "pct_proteins_batch_sig": float(sig_frac * 100),
        "n_proteins": len(combined),
        "n_pub_samples": len(pub_cols),
        "n_lab_samples": len(lab_cols),
    }
    return metrics, t_stats, p_vals


def plot_batch_metrics(combined_before: pd.DataFrame, combined_after: pd.DataFrame,
                        batch_labels: pd.Series) -> None:
    """批次效应指标对比图（校正前后）"""
    m_before, t_before, p_before = compute_batch_metrics(combined_before, batch_labels)
    m_after,  t_after,  p_after  = compute_batch_metrics(combined_after,  batch_labels)

    print("\n── Batch Effect Metrics ──────────────────────────────────────")
    print(f"  {'Metric':<40} {'Before':>12} {'After':>12}")
    print(f"  {'-'*60}")
    keys_labels = {
        "intra_batch_median_corr": "Intra-batch median correlation",
        "inter_batch_median_corr": "Inter-batch median correlation",
        "corr_gap": "Correlation gap (intra – inter)",
        "pc1_separation": "PC1 batch separation score",
        "pct_proteins_batch_sig": "Proteins with sig. batch effect (%)",
    }
    for k, label in keys_labels.items():
        print(f"  {label:<35} {m_before[k]:>12.4f} {m_after[k]:>12.4f}")

    # 可视化：批次间 t 统计量分布
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    for ax, (t_vals, title, color) in zip(axes, [
        (t_before, "Batch t-statistic Distribution  (before)", "#E74C3C"),
        (t_after,  "Batch t-statistic Distribution  (after)",  "#2ECC71"),
    ]):
        ax.hist(t_vals, bins=60, color=color, alpha=0.75, edgecolor="white", linewidth=0.4)
        ax.axvline(0, color="black", linewidth=1, linestyle="--")
        ax.axvline(-2, color="gray", linewidth=1, linestyle=":", alpha=0.7, label="t = ±2")
        ax.axvline(2,  color="gray", linewidth=1, linestyle=":", alpha=0.7)
        ax.set_xlabel("t-statistic  (inter-batch t-test per protein)", fontsize=10)
        ax.set_ylabel("Number of proteins", fontsize=10)
        ax.set_title(title, fontsize=11, fontweight="bold")
        ax.legend(fontsize=9)

    plt.tight_layout()
    fig.savefig(OUT_DIR / "06_t_stat_distribution.png")
    plt.close(fig)
    print(f"  ✔ Saved: 06_t_stat_distribution.png")

    # 相关系数对比条形图
    fig2, ax = plt.subplots(figsize=(7, 5))
    labels = ["Intra-batch\n(Public)", "Intra-batch\n(Lab)", "Inter-batch"]

    pub_b = batch_labels[batch_labels == "Public"].index
    lab_b = batch_labels[batch_labels == "Lab"].index
    corr_b = combined_before.corr()
    corr_a = combined_after.corr()

    def _intra(corr, cols):
        m = corr.loc[cols, cols].values
        return float(np.nanmedian(m[np.triu_indices(len(cols), k=1)]))

    def _inter(corr, c1, c2):
        return float(np.nanmedian(corr.loc[c1, c2].values))

    vals_before = [_intra(corr_b, pub_b), _intra(corr_b, lab_b), _inter(corr_b, pub_b, lab_b)]
    vals_after  = [_intra(corr_a, pub_b), _intra(corr_a, lab_b), _inter(corr_a, pub_b, lab_b)]

    x = np.arange(len(labels))
    w = 0.35
    ax.bar(x - w/2, vals_before, w, label="Before correction", color="#E74C3C", alpha=0.8)
    ax.bar(x + w/2, vals_after,  w, label="After correction",  color="#2ECC71", alpha=0.8)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=9)
    ax.set_ylabel("Median Pearson Correlation", fontsize=10)
    ax.set_title("Sample Correlation: Before vs After Batch Correction", fontsize=11, fontweight="bold")
    ax.legend(fontsize=10)
    ax.set_ylim(min(0, min(vals_before + vals_after)) - 0.05,
                max(vals_before + vals_after) + 0.1)

    plt.tight_layout()
    fig2.savefig(OUT_DIR / "07_correlation_comparison.png")
    plt.close(fig2)
    print(f"  ✔ Saved: 07_correlation_comparison.png")

    return m_before, m_after


# ══════════════════════════════════════════════════════════════════════════════
# 4. ComBat 批次校正
# ══════════════════════════════════════════════════════════════════════════════

def apply_combat(combined: pd.DataFrame, batch_labels: pd.Series) -> pd.DataFrame:
    """
    使用 pyComBat 进行批次效应校正。
    输入: 蛋白质 × 样本矩阵（已无缺失值）
    返回: 校正后矩阵（同维度）
    """
    print("\n── ComBat Batch Correction ──────────────────────────────────")
    batch_list = batch_labels.tolist()
    batch_ids  = [0 if b == "Public" else 1 for b in batch_list]

    # Combat expects features × samples (rows=proteins, cols=samples)
    combat = Combat()
    corrected = combat.fit_transform(combined.values.T, batch_ids)   # → features × samples
    corrected_df = pd.DataFrame(corrected.T, index=combined.index, columns=combined.columns)
    print(f"  ✔ Correction complete. Matrix shape: {corrected_df.shape}")
    return corrected_df


# ══════════════════════════════════════════════════════════════════════════════
# 5. 保存结果
# ══════════════════════════════════════════════════════════════════════════════

def save_results(combined_before: pd.DataFrame, combined_after: pd.DataFrame,
                  batch_labels: pd.Series) -> None:
    """保存整合矩阵（校正前后）和批次标签"""
    combined_before.to_csv(OUT_DIR / "matrix_before_correction.csv")
    combined_after.to_csv(OUT_DIR / "matrix_after_correction.csv")
    batch_labels.to_csv(OUT_DIR / "sample_batch_labels.csv", header=True)
    print(f"\n  ✔ 数据保存至 {OUT_DIR}/")


def save_summary_report(m_before: dict, m_after: dict) -> None:
    """生成文字摘要报告"""
    report = f"""
Thermal Proteomics Batch Effect Analysis Report
================================================

Dataset Summary
---------------
  Proteins     : {m_before['n_proteins']}
  Public samples: {m_before['n_pub_samples']}
  Lab samples   : {m_before['n_lab_samples']}

Batch Effect Assessment (before correction)
-------------------------------------------
  Intra-batch median correlation : {m_before['intra_batch_median_corr']:.4f}
  Inter-batch median correlation : {m_before['inter_batch_median_corr']:.4f}
  Correlation gap (intra–inter)  : {m_before['corr_gap']:.4f}
  PC1 batch separation score     : {m_before['pc1_separation']:.4f}
  Proteins with sig. batch effect: {m_before['pct_proteins_batch_sig']:.1f}%

After ComBat Correction
-----------------------
  Intra-batch median correlation : {m_after['intra_batch_median_corr']:.4f}
  Inter-batch median correlation : {m_after['inter_batch_median_corr']:.4f}
  Correlation gap (intra–inter)  : {m_after['corr_gap']:.4f}
  PC1 batch separation score     : {m_after['pc1_separation']:.4f}
  Proteins with sig. batch effect: {m_after['pct_proteins_batch_sig']:.1f}%

Interpretation Guidelines
--------------------------
  Correlation gap > 0.2  → substantial batch effect; correction recommended
  PC1 separation  > 2    → PC1 is dominated by batch rather than biology
  Sig. proteins   > 30%  → widespread batch-driven protein differences

Output Files
------------
  01_distribution_before/after.png      – per-sample log2FC distributions
  02_pca_before/after.png               – PCA scatter with outlier labels
  02_pca_scree_before/after.png         – scree plot
  03_sample_correlation_before/after.png– sample–sample correlation heatmap
  04_mean_comparison_before/after.png   – batch mean scatter
  05_tsne_before/after.png              – t-SNE visualisation
  06_t_stat_distribution.png            – inter-batch t-statistic histograms
  07_correlation_comparison.png         – correlation summary bar chart
  matrix_before_correction.csv          – integrated matrix (raw)
  matrix_after_correction.csv           – integrated matrix (ComBat-corrected)
  sample_batch_labels.csv               – sample batch annotations
"""
    with open(OUT_DIR / "summary_report.txt", "w", encoding="utf-8") as f:
        f.write(report)
    print(report)


# ══════════════════════════════════════════════════════════════════════════════
# 主流程
# ══════════════════════════════════════════════════════════════════════════════

def main():
    # ── 路径配置 ──────────────────────────────────────────────────────────────
    SUPP1_PATH    = "data/processed/elife-95595-supp1-v1.xlsx"
    SUPP4_PATH    = "data/processed/elife-95595-supp4-v1.xlsx"
    SUMMARY_PATH  = "data/processed/compounds_summary.csv"
    TEST_DIR      = "data/processed/test"

    print("=" * 65)
    print(" 热蛋白质组学数据批次效应分析")
    print("=" * 65)

    # ── 1. 加载数据 ────────────────────────────────────────────────────────────
    print("\n[Step 1] 加载数据 ...")
    pub_compound_info, pub_expr_raw = load_public_data(SUPP1_PATH, SUPP4_PATH)
    lab_compound_info, lab_expr     = load_lab_data(SUMMARY_PATH, TEST_DIR)

    # ── 2. 解析公开数据矩阵 ────────────────────────────────────────────────────
    print("\n[Step 2] 解析公开数据矩阵（取重复实验均值）...")
    pub_expr = parse_public_matrix(pub_expr_raw)
    print(f"  化合物数（非DMSO）: {pub_expr.shape[1]}, 蛋白质数: {pub_expr.shape[0]}")

    # ── 3. 整合 ────────────────────────────────────────────────────────────────
    print("\n[Step 3] 整合两批次数据 ...")
    combined_before, batch_labels = integrate_datasets(pub_expr, lab_expr)

    # ── 4. 批次效应可视化（校正前） ────────────────────────────────────────────
    print("\n[Step 4] 绘图 - 校正前 ...")
    plot_value_distribution(combined_before, batch_labels, suffix="before")
    plot_pca(combined_before, batch_labels, suffix="before")
    plot_sample_correlation_heatmap(combined_before, batch_labels, suffix="before")
    plot_batch_mean_comparison(combined_before, batch_labels, suffix="before")
    plot_tsne(combined_before, batch_labels, suffix="before")

    # ── 5. ComBat 校正 ─────────────────────────────────────────────────────────
    print("\n[Step 5] 执行 ComBat 批次校正 ...")
    combined_after = apply_combat(combined_before, batch_labels)

    # ── 6. 批次效应可视化（校正后） ────────────────────────────────────────────
    print("\n[Step 6] 绘图 - 校正后 ...")
    plot_value_distribution(combined_after, batch_labels, suffix="after")
    plot_pca(combined_after, batch_labels, suffix="after")
    plot_sample_correlation_heatmap(combined_after, batch_labels, suffix="after")
    plot_batch_mean_comparison(combined_after, batch_labels, suffix="after")
    plot_tsne(combined_after, batch_labels, suffix="after")

    # ── 7. 综合评估 ────────────────────────────────────────────────────────────
    print("\n[Step 7] 综合评估与报告 ...")
    m_before, m_after = plot_batch_metrics(combined_before, combined_after, batch_labels)

    # ── 8. 保存 ────────────────────────────────────────────────────────────────
    print("\n[Step 8] 保存结果 ...")
    save_results(combined_before, combined_after, batch_labels)
    save_summary_report(m_before, m_after)

    print("\n✅ Analysis complete. All results saved to:", OUT_DIR)


if __name__ == "__main__":
    main()
