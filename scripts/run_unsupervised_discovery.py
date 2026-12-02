import sys
import os
import re
import glob
import argparse
import json
import random
import gc
import time
from pathlib import Path
import pandas as pd
import numpy as np

import networkx as nx
from scipy import stats
from sklearn.metrics import roc_auc_score
from tqdm import tqdm
import concurrent.futures
from collections import Counter
import warnings
warnings.filterwarnings('ignore')

# 添加项目根目录到路径
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src import check_dir
from src.tidpc.ranking import _minmax_normalize_higher_better, add_tidpc_consensus_rank_for_drug
from src.data_builder import (
    _init_worker,
    _limit_worker_threads,
    _process_single_drug_task,
    as_numpy_array,
    build_compact_kg,
    prune_disease_prior_lookup,
    resolve_max_workers,
)
from src.kg_parquet import (
    load_kg_from_parquet,
    build_disease_protein_score_lookup as build_parquet_disease_protein_score_lookup,
    get_disease_protein_score as get_parquet_disease_protein_score,
    normalize_disease_key,
    normalize_gene_key,
)
from src.unsupervised_viz import (
    plot_prediction_network,
    plot_candidate_p_dwpr_tidpc_scatter,
    plot_random_disease_control,
    plot_target_edge_ablation,
    generate_benchmark_outputs,
    generate_candidate_count_outputs,
    generate_source_qc_plots,
    generate_kg_and_subnetwork_summary,
)


SOURCE_INHOUSE = "In-house iTSA"
SOURCE_PUBLIC_LYSATE = "Public PISA lysate"
SOURCE_PUBLIC_CELL = "Public PISA cell"
SOURCE_PUBLIC = SOURCE_PUBLIC_LYSATE  # backward-compatible alias for lysate-specific outputs
PUBLIC_PISA_SOURCES = {SOURCE_PUBLIC_LYSATE, SOURCE_PUBLIC_CELL}
NULL_STRINGS = {"", "nan", "none", "null", "unknown", "na", "n/a"}


def _norm_str(x):
    if pd.isna(x):
        return ""
    return str(x).strip()


def _is_null_like(x):
    return _norm_str(x).lower() in NULL_STRINGS


def _safe_name(x, max_len=150):
    s = re.sub(r"[^A-Za-z0-9_.-]+", "_", str(x).strip())
    s = re.sub(r"_+", "_", s).strip("_")
    return (s or "NA")[:max_len]


def _source_slug(source):
    low = str(source).strip().lower()
    if low.startswith("in-house"):
        return "InHouse_iTSA"
    if low.startswith("public") and "cell" in low:
        return "Public_PISA_cell"
    if low.startswith("public") and "lysate" in low:
        return "Public_PISA_lysate"
    if low.startswith("public"):
        return "Public_PISA"
    return _safe_name(source)


def _binary_roc_auc(df, score_col, target_genes=None, label_col=None):
    """Return ROC AUC within one compound-specific candidate pool.

    Raw scores are used so ``roc_auc_score`` gives half credit to ties.  This
    is preferable to deriving AUC from integer ranks, especially for PageRank
    values where ties can be common.
    """
    if df is None or df.empty or score_col not in df.columns:
        return np.nan, 0, 0

    if label_col is not None and label_col in df.columns:
        labels = pd.to_numeric(df[label_col], errors="coerce")
    elif target_genes is not None and "Gene" in df.columns:
        targets = {normalize_gene_key(x) for x in target_genes if not _is_null_like(x)}
        labels = df["Gene"].map(normalize_gene_key).isin(targets).astype(int)
    else:
        return np.nan, 0, 0

    scores = pd.to_numeric(df[score_col], errors="coerce")
    valid = labels.notna() & scores.notna() & np.isfinite(scores)
    y = labels.loc[valid].astype(int)
    s = scores.loc[valid].astype(float)
    n_positive = int((y == 1).sum())
    n_negative = int((y == 0).sum())
    if n_positive == 0 or n_negative == 0:
        return np.nan, n_positive, n_negative
    return float(roc_auc_score(y, s)), n_positive, n_negative


def _summarize_random_disease_auc(task_df, output_dir, scope_label=None):
    """Collapse random-disease AUC draws to the compound level and test pairs."""
    if task_df is None or task_df.empty:
        return pd.DataFrame(), pd.DataFrame()

    metrics = {
        "DWPR_ROC_AUC": "Disease-weighted PageRank",
        "TIDPC_ROC_AUC": "TIDPC",
    }
    metrics = {k: v for k, v in metrics.items() if k in task_df.columns}
    if not metrics:
        return pd.DataFrame(), pd.DataFrame()

    per_compound = []
    for drug_id, group in task_df.groupby("Drug_ID", sort=True):
        true_rows = group[group["Condition"] == "True Disease"]
        random_rows = group[group["Condition"] == "Random Disease"]
        if true_rows.empty or random_rows.empty:
            continue
        rec = {
            "Drug_ID": drug_id,
            "Compound": str(true_rows.iloc[0].get("Compound", drug_id)),
            "Source": str(true_rows.iloc[0].get("Source", "")),
            "N_Random_Diseases_Requested": int(random_rows["task_id"].nunique()),
        }
        for col in metrics:
            tag = col.replace("_ROC_AUC", "")
            true_values = pd.to_numeric(true_rows[col], errors="coerce").dropna()
            random_values = pd.to_numeric(random_rows[col], errors="coerce").dropna()
            rec[f"{tag}_N_Random_Diseases_Defined"] = int(len(random_values))
            if true_values.empty or random_values.empty:
                rec[f"{tag}_True_ROC_AUC"] = np.nan
                rec[f"{tag}_Random_Median_ROC_AUC"] = np.nan
                rec[f"{tag}_Delta_ROC_AUC"] = np.nan
                rec[f"{tag}_Beats_Random_Pct"] = np.nan
                rec[f"{tag}_Empirical_P"] = np.nan
                continue
            true_auc = float(true_values.iloc[0])
            random_median = float(random_values.median())
            n_lower = int((random_values < true_auc).sum())
            n_tied = int(np.isclose(random_values, true_auc).sum())
            rec[f"{tag}_True_ROC_AUC"] = true_auc
            rec[f"{tag}_Random_Median_ROC_AUC"] = random_median
            rec[f"{tag}_Delta_ROC_AUC"] = true_auc - random_median
            rec[f"{tag}_Beats_Random_Pct"] = 100.0 * (
                n_lower + 0.5 * n_tied
            ) / len(random_values)
            rec[f"{tag}_Empirical_P"] = (
                int((random_values >= true_auc).sum()) + 1
            ) / (len(random_values) + 1)
        per_compound.append(rec)

    per_df = pd.DataFrame(per_compound)
    if per_df.empty:
        return per_df, pd.DataFrame()

    per_path = os.path.join(output_dir, "Random_Disease_Control_AUC_PerCompound.csv")
    per_df.to_csv(per_path, index=False)

    stat_rows = []
    source_levels = [
        SOURCE_PUBLIC_LYSATE,
        SOURCE_PUBLIC_CELL,
        "All scoped compounds",
    ]
    for col, label in metrics.items():
        tag = col.replace("_ROC_AUC", "")
        true_col = f"{tag}_True_ROC_AUC"
        random_col = f"{tag}_Random_Median_ROC_AUC"
        for source in source_levels:
            subset = per_df if source == "All scoped compounds" else per_df[per_df["Source"] == source]
            paired = subset[[true_col, random_col]].apply(pd.to_numeric, errors="coerce").dropna()
            if paired.empty:
                continue
            diff = paired[true_col].to_numpy(float) - paired[random_col].to_numpy(float)
            n_tied = int(np.isclose(diff, 0.0).sum())
            try:
                p_value = float(stats.wilcoxon(
                    paired[true_col], paired[random_col],
                    alternative="greater", zero_method="wilcox", method="auto",
                ).pvalue) if n_tied < len(diff) else 1.0
            except ValueError:
                p_value = np.nan
            stat_rows.append({
                "Analysis": "Random disease control",
                "Metric": col,
                "Metric_Label": label,
                "Source": source,
                "Scope": str(scope_label) if scope_label else "all",
                "Collapse": "median across random diseases within compound",
                "Test": "one-sided paired Wilcoxon signed-rank",
                "Alternative": "true-disease ROC AUC > random-disease median ROC AUC",
                "N_Compounds": int(len(paired)),
                "N_Tied_Pairs": n_tied,
                "Median_True_Disease": float(paired[true_col].median()),
                "Median_Random_Disease": float(paired[random_col].median()),
                "Median_Paired_Delta": float(np.median(diff)),
                "P_Value": p_value,
            })
    stat_df = pd.DataFrame(stat_rows)
    stat_path = os.path.join(output_dir, "Random_Disease_Control_AUC_Statistics.csv")
    stat_df.to_csv(stat_path, index=False)
    print(f"[Success] 随机疾病逐任务 ROC AUC 汇总保存至: {per_path}")
    print(f"[Success] 随机疾病 ROC AUC 配对统计保存至: {stat_path}")
    return per_df, stat_df


def is_public_pisa_source(source):
    return str(source).strip() in PUBLIC_PISA_SOURCES or str(source).strip().lower().startswith("public pisa")


def make_drug_id(compound, source):
    """统一 Drug_ID 规则。

    - In-house iTSA: 不追加任何后缀，保持原始化合物名。
    - Public PISA: 按 lysate / cell 矩阵追加不同后缀。
    """
    compound = _norm_str(compound)
    if source == SOURCE_INHOUSE:
        return compound
    return f"{compound}_{_source_slug(source)}"


def normalize_compound_key(x):
    """用于匹配 PISA supplement 1 中的化合物名与 supplement 4 的列名前缀。"""
    s = _norm_str(x).lower()
    # (+)-JQ-1 -> jq1；AS-605240 -> as605240
    return re.sub(r"[^a-z0-9]+", "", s)


def find_public_state_column(df):
    """Robustly find the public development-state column in PISA supplement 1.

    Handles exact and near-exact variants such as:
    public state, Public State, public_state, public-state, development state.
    """
    if df is None or df.empty:
        return None
    aliases = {
        "publicstate",
        "publicdevelopmentstate",
        "developmentstate",
        "clinicalstate",
        "clinicalphase",
        "phase",
        "state",
    }
    for c in df.columns:
        key = re.sub(r"[\s_\-:/()]+", "", str(c).strip().lower())
        if key in aliases:
            return c
    for c in df.columns:
        s = str(c).strip().lower()
        if ("public" in s and "state" in s) or ("development" in s and "state" in s):
            return c
    return None


def split_targets(targets_str):
    if _is_null_like(targets_str):
        return []
    # curated targets 通常为 A;B;C；兼容中文分号和逗号。
    raw = re.split(r"[;,；，]", str(targets_str))
    seen, targets = set(), []
    for t in raw:
        t = t.strip()
        if not t or t.lower() in NULL_STRINGS:
            continue
        if t not in seen:
            targets.append(t)
            seen.add(t)
    return targets


def _row_get_any(row, aliases, default=""):
    """Read a metadata field using several possible column names."""
    for col in aliases:
        try:
            if col in row.index:
                return row.get(col, default)
        except Exception:
            pass
    # Fallback: case/space insensitive match.
    def _canon(x):
        return re.sub(r"[\s_\-:/()]+", "", str(x).strip().lower())
    alias_keys = {_canon(a) for a in aliases}
    try:
        for col in row.index:
            if _canon(col) in alias_keys:
                return row.get(col, default)
    except Exception:
        pass
    return default


def parse_designed_and_off_targets(row):
    """Parse the new compounds_summary.csv target schema.

    New schema:
      Compound Name | Designed Target(s) | cas | group | Public State | Indications | Off-target(s)

    Benchmark known targets are the union of Designed Target(s) and Off-target(s).
    Older schemas using Targets / Curated Targets are still accepted as fallback.
    """
    designed_raw = _row_get_any(row, [
        "Designed Target(s)", "Designed Targets", "Designed Target", "Designed_Targets",
        "Targets", "Curated Targets", "Curated_Targets"
    ], "")
    off_raw = _row_get_any(row, [
        "Off-target(s)", "Off-targets", "Off targets", "Off Targets", "Off_Targets", "Off target(s)"
    ], "")

    designed = split_targets(designed_raw)
    off_targets = split_targets(off_raw)
    combined, seen = [], set()
    for t in designed + off_targets:
        if t and t not in seen:
            combined.append(t)
            seen.add(t)
    return _norm_str(designed_raw), _norm_str(off_raw), combined


def joined_targets(targets):
    return ";".join([_norm_str(x) for x in targets if not _is_null_like(x)])


def extract_gene_symbol(protein_id):
    """PISA supp4 行名常见格式为 GENE_UNIPROT，例如 KDM1A_O60341。"""
    s = _norm_str(protein_id)
    if not s:
        return ""
    # 只去掉最后一个下划线后的 UniProt-like accession，避免意外截断带下划线的 ID。
    if "_" in s:
        left, right = s.rsplit("_", 1)
        if re.match(r"^[A-Z0-9]{5,10}(?:-\d+)?$", right, flags=re.I):
            return left.strip()
    return s.split("_")[0].strip()


def collapse_duplicate_genes(df):
    """同一化合物内部 Gene Symbol 去重。

    规则：
      1. 若存在 "# PSMs" 列，则每个 Gene Symbol 保留 # PSMs 最高的整行；
      2. 若不存在 "# PSMs" 列但存在 mean_abundance 列，则保留 mean_abundance 最高的整行；
      3. 若两列都不存在，则保留 |log2_FC| 最大的整行。

    说明：第 3 条使用绝对 log2FC，避免去稳定化蛋白因 log2FC 为负而被低估。
    """
    if df is None or df.empty:
        return pd.DataFrame(columns=["Gene Symbol", "log2_FC", "log10_p", "log10_adjp"])

    df = df.copy()
    df["Gene Symbol"] = df["Gene Symbol"].map(_norm_str)
    df = df[df["Gene Symbol"] != ""].copy()
    if df.empty:
        return pd.DataFrame(columns=["Gene Symbol", "log2_FC", "log10_p", "log10_adjp"])

    # 必要列补齐并转为数值。log10_p 允许缺失，后续流程会根据来源决定是否有真实 p-value。
    for c in ["log2_FC", "log10_p", "log10_adjp"]:
        if c not in df.columns:
            df[c] = np.nan
        df[c] = pd.to_numeric(df[c], errors="coerce")

    def _canon_col(x):
        return re.sub(r"[^a-z0-9#]+", "", str(x).strip().lower())

    def _find_existing_col(candidates):
        candidate_keys = {_canon_col(c) for c in candidates}
        for col in df.columns:
            if _canon_col(col) in candidate_keys:
                return col
        return None

    psm_col = _find_existing_col(["# PSMs", "PSMs", "PSM"])
    abundance_col = _find_existing_col(["mean_abundance", "mean abundance", "Mean Abundance", "abundance_mean"])

    # 规则 1/2：若有可信代表性列，则保留代表性最高的整行。
    # 并列时保持原始文件中靠前的行。
    representative_col = psm_col if psm_col is not None else abundance_col
    if representative_col is not None:
        df["_row_order_for_dedup"] = np.arange(len(df))
        df["_dedup_priority_value"] = pd.to_numeric(df[representative_col], errors="coerce").fillna(-np.inf)
        out = (
            df.sort_values(["Gene Symbol", "_dedup_priority_value", "_row_order_for_dedup"], ascending=[True, False, True])
              .drop_duplicates(subset=["Gene Symbol"], keep="first")
              .drop(columns=["_row_order_for_dedup", "_dedup_priority_value"])
              .reset_index(drop=True)
        )
        out["log2_FC"] = pd.to_numeric(out["log2_FC"], errors="coerce").fillna(0.0)
        out["log10_p"] = pd.to_numeric(out["log10_p"], errors="coerce")
        out["log10_adjp"] = pd.to_numeric(out["log10_adjp"], errors="coerce")
        return out

    # 规则 3：没有 # PSMs / mean_abundance 时，保留 |log2_FC| 最大的整行。
    # 并列时保持原始文件中靠前的行。这里使用绝对 log2FC，
    # 因为稳定化和去稳定化都可能代表 compound engagement。
    df["_row_order_for_dedup"] = np.arange(len(df))
    df["_dedup_priority_abs_fc"] = pd.to_numeric(df["log2_FC"], errors="coerce").abs().fillna(-np.inf)
    out = (
        df.sort_values(["Gene Symbol", "_dedup_priority_abs_fc", "_row_order_for_dedup"], ascending=[True, False, True])
          .drop_duplicates(subset=["Gene Symbol"], keep="first")
          .drop(columns=["_row_order_for_dedup", "_dedup_priority_abs_fc"])
          .reset_index(drop=True)
    )
    out["log2_FC"] = pd.to_numeric(out["log2_FC"], errors="coerce").fillna(0.0)
    out["log10_p"] = pd.to_numeric(out["log10_p"], errors="coerce")
    out["log10_adjp"] = pd.to_numeric(out["log10_adjp"], errors="coerce")
    return out




def _format_semicolon_values(values, digits=6):
    """Format a list of replicate-level values for CSV audit columns."""
    out = []
    for v in values:
        try:
            fv = float(v)
            if np.isfinite(fv):
                out.append(f"{fv:.{digits}g}")
            else:
                out.append("")
        except Exception:
            out.append("")
    return ";".join(out)


def _format_semicolon_bools(values):
    return ";".join(["TRUE" if bool(v) else "FALSE" for v in values])


def _parse_semicolon_list(x):
    if _is_null_like(x):
        return []
    return [s.strip() for s in str(x).split(";") if s.strip()]


def _bh_adjust_pvalues(p_values):
    """Benjamini-Hochberg FDR adjustment for a 1D array-like of p-values."""
    p = np.asarray(p_values, dtype=float)
    out = np.full(p.shape, np.nan, dtype=float)
    valid = np.isfinite(p) & (p >= 0) & (p <= 1)
    if not valid.any():
        return out
    pv = p[valid]
    n = pv.size
    order = np.argsort(pv)
    ranked = pv[order]
    adj = ranked * n / (np.arange(n, dtype=float) + 1.0)
    adj = np.minimum.accumulate(adj[::-1])[::-1]
    adj = np.clip(adj, 0.0, 1.0)
    tmp = np.empty_like(adj)
    tmp[order] = adj
    out[valid] = tmp
    return out


def _compute_public_pisa_moderated_pvalues(df, rep_cols, prior_df=10.0, min_var=1e-8):
    """Compute per-protein p-values for public PISA replicate log2FC values.

    The public processed PISA tables contain two treatment-vs-control log2FC
    replicate values per protein.  A conventional per-protein t-test with n=2
    would estimate each protein variance from only one residual degree of
    freedom, which is statistically unstable.  This helper therefore uses a
    limma-like empirical-Bayes moderated one-sample t-test against log2FC=0:

      1. For each protein, calculate the mean replicate log2FC and the sample
         variance across observed replicates.
      2. Estimate a compound-level prior variance from the median of positive
         protein-wise sample variances, borrowing strength across all proteins
         measured for the same compound.
      3. Shrink each protein-wise variance toward this prior variance with a
         conservative fixed prior_df.
      4. Test mean(log2FC) != 0 using the moderated variance and
         df = residual_df + prior_df.
      5. Apply Benjamini-Hochberg correction within each compound.

    This is not a replacement for re-fitting the raw PISA intensities with limma
    when those data are available, but it is substantially more appropriate than
    an ordinary n=2 t-test on the two log2FC replicates.
    """
    if df is None or df.empty:
        return pd.DataFrame(index=df.index if df is not None else None)
    rep_cols = [c for c in rep_cols if c in df.columns]
    out = pd.DataFrame(index=df.index)
    if len(rep_cols) < 2:
        out['Public_PISA_p_value'] = 1.0
        out['Public_PISA_adj_p_value'] = 1.0
        out['log10_p'] = 0.0
        out['log10_adjp'] = 0.0
        out['Public_PISA_moderated_t'] = 0.0
        out['Public_PISA_pvalue_df'] = 0.0
        out['Public_PValue_Method'] = 'not_computed_less_than_2_replicates'
        return out

    mat = df[rep_cols].apply(pd.to_numeric, errors='coerce').to_numpy(dtype=float)
    n_obs = np.sum(np.isfinite(mat), axis=1).astype(float)
    means = np.nanmean(mat, axis=1)
    sample_vars = np.nanvar(mat, axis=1, ddof=1)
    resid_df = np.maximum(n_obs - 1.0, 0.0)

    valid_vars = sample_vars[np.isfinite(sample_vars) & (sample_vars > min_var) & (resid_df > 0)]
    if valid_vars.size >= 5:
        prior_var = float(np.nanmedian(valid_vars))
    else:
        all_vals = mat[np.isfinite(mat)]
        prior_var = float(np.nanvar(all_vals, ddof=1)) if all_vals.size >= 3 else 1.0
    if not np.isfinite(prior_var) or prior_var < min_var:
        prior_var = min_var

    # Use observed sample variance where available. Zero variances are allowed;
    # the moderated posterior variance remains non-zero due to prior_var.
    safe_sample_vars = np.where(np.isfinite(sample_vars) & (resid_df > 0), np.maximum(sample_vars, 0.0), prior_var)
    prior_df = float(prior_df)
    post_var = (prior_df * prior_var + resid_df * safe_sample_vars) / np.maximum(prior_df + resid_df, 1.0)
    se = np.sqrt(post_var / np.maximum(n_obs, 1.0))
    mod_df = prior_df + resid_df

    with np.errstate(divide='ignore', invalid='ignore'):
        t_stat = means / se
    pvals = 2.0 * stats.t.sf(np.abs(t_stat), df=mod_df)
    pvals = np.where((n_obs >= 2) & np.isfinite(pvals), pvals, 1.0)
    pvals = np.clip(pvals, np.nextafter(0.0, 1.0), 1.0)
    adj = _bh_adjust_pvalues(pvals)
    adj = np.where(np.isfinite(adj), adj, 1.0)
    adj = np.clip(adj, np.nextafter(0.0, 1.0), 1.0)

    out['Public_PISA_p_value'] = pvals
    out['Public_PISA_adj_p_value'] = adj
    out['log10_p'] = -np.log10(pvals)
    out['log10_adjp'] = -np.log10(adj)
    out['Public_PISA_moderated_t'] = np.where(np.isfinite(t_stat), t_stat, 0.0)
    out['Public_PISA_pvalue_df'] = mod_df
    out['Public_PISA_prior_var'] = prior_var
    out['Public_PISA_prior_df'] = prior_df
    out['Public_PValue_Method'] = 'empirical_bayes_moderated_one_sample_t_on_replicate_log2FC_vs_0_BH_by_compound'
    return out


def _public_rep_sort_key(col):
    """Stable order for Public PISA replicate columns."""
    s = str(col)
    for pat in [r"Rep(\d+)_Log2FC", r"_Log2FC_Rep(\d+)$", r"Rep(\d+)"]:
        m = re.search(pat, s, flags=re.I)
        if m:
            return int(m.group(1))
    return 999


def _public_rep_cols_from_df(df):
    """Return Public PISA replicate log2FC columns retained in a per-compound table.

    Supports both legacy supplement-4 names such as
    ``Compound_Log2FC_Rep1`` and processed Fig. 1 table names such as
    ``Rep1_Log2FC_Lysate``.
    """
    if df is None or df.empty:
        return []
    if "Public_Replicate_Columns" in df.columns:
        for v in df["Public_Replicate_Columns"].dropna().astype(str):
            cols = [c for c in _parse_semicolon_list(v) if c in df.columns]
            if cols:
                return sorted(cols, key=_public_rep_sort_key)
    cols = []
    for c in df.columns:
        s = str(c)
        if re.search(r"_Log2FC_Rep\d+$", s, flags=re.I) or re.search(r"^Rep\d+_Log2FC_(?:Lysate|Cell)$", s, flags=re.I):
            cols.append(c)
    return sorted(cols, key=_public_rep_sort_key)


def _public_nsd_cols_from_df(df):
    """Return Public PISA replicate nSD columns if present in processed tables."""
    if df is None or df.empty:
        return []
    if "Public_Replicate_nSD_Columns" in df.columns:
        for v in df["Public_Replicate_nSD_Columns"].dropna().astype(str):
            cols = [c for c in _parse_semicolon_list(v) if c in df.columns]
            if cols:
                return sorted(cols, key=_public_rep_sort_key)
    cols = []
    for c in df.columns:
        s = str(c)
        if re.search(r"^Rep\d+_nSD_(?:Lysate|Cell)$", s, flags=re.I):
            cols.append(c)
    return sorted(cols, key=_public_rep_sort_key)


def _public_matching_nsd_col(fc_col, df):
    """Find the replicate nSD column corresponding to a replicate log2FC column."""
    if df is None or fc_col is None:
        return None
    s = str(fc_col)
    candidates = []
    if "Log2FC" in s:
        candidates.append(s.replace("Log2FC", "nSD"))
        candidates.append(s.replace("Log2FC", "Nsd"))
    m = re.match(r"^(Rep\d+)_Log2FC_(Lysate|Cell)$", s, flags=re.I)
    if m:
        candidates.append(f"{m.group(1)}_nSD_{m.group(2)}")
    for c in candidates:
        if c in df.columns:
            return c
        for existing in df.columns:
            if str(existing).lower() == str(c).lower():
                return existing
    return None


def _collapse_public_duplicate_genes_replicate_level(df, rep_cols):
    """Collapse duplicate Gene Symbol rows for Public PISA while preserving replicates.

    Priority is consistent with the benchmark duplicate-gene policy:
      1. highest # PSMs / PSMs / PSM, if available;
      2. highest mean_abundance, if available;
      3. largest absolute replicate-level log2FC across retained replicate columns.

    The displayed log2_FC is still the replicate mean, but nSD background is
    calculated later from individual replicate observations, not from this mean.
    """
    if df is None or df.empty:
        return pd.DataFrame(columns=["Gene Symbol", "log2_FC", "log10_p", "log10_adjp"])
    df = df.copy()
    df["Gene Symbol"] = df["Gene Symbol"].map(_norm_str)
    df = df[df["Gene Symbol"] != ""].copy()
    if df.empty:
        return pd.DataFrame(columns=["Gene Symbol", "log2_FC", "log10_p", "log10_adjp"])

    rep_cols = [c for c in rep_cols if c in df.columns]
    for c in rep_cols:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    if rep_cols:
        df["log2_FC"] = df[rep_cols].mean(axis=1, skipna=True)
    elif "log2_FC" not in df.columns:
        df["log2_FC"] = np.nan
    df["log2_FC"] = pd.to_numeric(df["log2_FC"], errors="coerce")
    if "log10_p" not in df.columns:
        df["log10_p"] = np.nan
    if "log10_adjp" not in df.columns:
        df["log10_adjp"] = np.nan
    df["log10_p"] = pd.to_numeric(df["log10_p"], errors="coerce")
    df["log10_adjp"] = pd.to_numeric(df["log10_adjp"], errors="coerce")

    def _canon_col(x):
        return re.sub(r"[^a-z0-9#]+", "", str(x).strip().lower())

    def _find_existing_col(candidates):
        candidate_keys = {_canon_col(c) for c in candidates}
        for col in df.columns:
            if _canon_col(col) in candidate_keys:
                return col
        return None

    psm_col = _find_existing_col(["# PSMs", "PSMs", "PSM"])
    abundance_col = _find_existing_col(["mean_abundance", "mean abundance", "Mean Abundance", "abundance_mean"])
    representative_col = psm_col if psm_col is not None else abundance_col

    df["_row_order_for_dedup"] = np.arange(len(df))
    if representative_col is not None:
        df["_dedup_priority_value"] = pd.to_numeric(df[representative_col], errors="coerce").fillna(-np.inf)
    else:
        if rep_cols:
            df["_dedup_priority_value"] = df[rep_cols].abs().max(axis=1, skipna=True).fillna(-np.inf)
        else:
            df["_dedup_priority_value"] = df["log2_FC"].abs().fillna(-np.inf)

    out = (
        df.sort_values(["Gene Symbol", "_dedup_priority_value", "_row_order_for_dedup"], ascending=[True, False, True])
          .drop_duplicates(subset=["Gene Symbol"], keep="first")
          .drop(columns=["_row_order_for_dedup", "_dedup_priority_value"])
          .reset_index(drop=True)
    )
    out["log2_FC"] = pd.to_numeric(out["log2_FC"], errors="coerce").fillna(0.0)
    out["log10_p"] = pd.to_numeric(out["log10_p"], errors="coerce")
    out["log10_adjp"] = pd.to_numeric(out["log10_adjp"], errors="coerce")
    return out

def source_scope_enabled(source, scope):
    scope = str(scope).lower()
    source = str(source).strip()
    if scope in {"both", "all"}:
        return True
    if scope == "inhouse":
        return source == SOURCE_INHOUSE
    if scope == "public":
        return is_public_pisa_source(source)
    return True


def resolve_engagement_fc_cutoff(args):
    """Return the absolute log2FC cutoff used for compound engagement.

    The workflow uses --engagement_abs_log2fc_cutoff directly.
    """
    return float(args.engagement_abs_log2fc_cutoff)


def resolve_inhouse_fdr_cutoff(args):
    """Return the FDR cutoff used for In-house iTSA engagement."""
    return float(getattr(args, "inhouse_engagement_fdr_cutoff", 0.05))



def _safe_neglog10_cutoff(p_cutoff):
    p_cutoff = float(p_cutoff)
    if not np.isfinite(p_cutoff) or p_cutoff <= 0:
        p_cutoff = 0.1
    return float(-np.log10(p_cutoff))


def _coerce_optional_numeric_column(df, col):
    """Return a numeric Series for an optional column without creating ambiguous scalar defaults."""
    if col in df.columns:
        return pd.to_numeric(df[col], errors="coerce")
    return pd.Series(np.nan, index=df.index, dtype=float)


def load_inhouse_data(args):
    """Read compounds_summary.csv and standardized per-compound CSV files.

    Every entry in compounds_summary.csv is processed through the same in-house
    path. The loader is assay-agnostic and does not contain an assay-specific
    branch; per-compound files must already provide Gene Symbol, log2_FC,
    log10_p and log10_adjp in the standard processed format.
    """
    print("[Info] 1A. 加载 compounds_summary.csv 中的 In-house 数据...")
    if not os.path.exists(args.summary_path):
        print(f"[Warning] In-house summary 不存在: {args.summary_path}")
        return pd.DataFrame(), {}

    summary_df = pd.read_csv(args.summary_path)
    meta_records, drug_omics_dict = [], {}

    for _, row in summary_df.iterrows():
        drug_name = _norm_str(row.get("Compound Name", ""))
        if not drug_name:
            continue
        csv_path = os.path.join(args.csv_dir, f"{drug_name}.csv")
        if not os.path.exists(csv_path):
            continue

        try:
            df = pd.read_csv(csv_path)
        except Exception as e:
            print(f"[Warning] 读取失败，跳过 {csv_path}: {e}")
            continue

        if "Gene Symbol" not in df.columns or "log2_FC" not in df.columns:
            print(f"[Warning] {csv_path} 缺少 Gene Symbol 或 log2_FC，跳过。")
            continue

        df = collapse_duplicate_genes(df)
        source = SOURCE_INHOUSE
        drug_omics_dict[drug_name] = df

        indication = _norm_str(row.get("Indications", ""))
        designed_targets_str, off_targets_str, target_list = parse_designed_and_off_targets(row)
        targets_str = joined_targets(target_list)
        incubation = _norm_str(row.get("Incubation status", "lysate")) or "lysate"

        public_state = _norm_str(row.get("Public State", row.get("public state", row.get("Public_State", ""))))
        meta_records.append({
            "Drug_ID": drug_name,
            "Compound Name": drug_name,
            "Designed_Targets": designed_targets_str,
            "Off_Targets": off_targets_str,
            "Targets": targets_str,
            "Target_List": target_list,
            "Indications": indication,
            "Incubation status": incubation,
            "Source": source,
            "Is_Public": False,
            "Public_State": public_state,
        })

    meta_df = pd.DataFrame(meta_records)
    print(f"       -> In-house compounds loaded: {len(meta_df)}")
    return meta_df, drug_omics_dict


def _find_column_case_insensitive(df, aliases):
    """Find a column by case/space/underscore-insensitive aliases."""
    if df is None or df.empty:
        return None
    def _key(x):
        return re.sub(r"[^a-z0-9]+", "", str(x).strip().lower())
    alias_keys = {_key(a) for a in aliases}
    for c in df.columns:
        if _key(c) in alias_keys:
            return c
    return None


def _resolve_public_processed_table_paths(args):
    """Resolve processed eLife Fig.1 public PISA tables.

    Default files are expected in data/processed:
      - elife-95595-fig1-data2-v1.xlsx
      - elife-95595-fig1-data3-v1.xlsx
      - elife-95595-fig1-data4-v1.xlsx
    """
    raw = str(getattr(args, "public_pisa_processed_files", "") or "").strip()
    if raw:
        candidates = [x.strip() for x in re.split(r"[;,]", raw) if x.strip()]
    else:
        candidates = [
            "data/processed/elife-95595-fig1-data2-v1.xlsx",
            "data/processed/elife-95595-fig1-data3-v1.xlsx",
            "data/processed/elife-95595-fig1-data4-v1.xlsx",
        ]
    paths = []
    for item in candidates:
        matches = sorted(glob.glob(item)) if any(ch in item for ch in "*?[") else [item]
        for m in matches:
            if os.path.exists(m) and m not in paths:
                paths.append(m)
    return paths


def _yes_like(x):
    s = _norm_str(x).lower()
    return s in {"yes", "y", "true", "1", "assayed", "done"}


def _load_public_pisa_compound_info(args):
    """Load eLife supplement 1 metadata for Public PISA compounds.

    Expected columns include:
      Compound | Curated Targets | Assayed in cells | Assayed in lysates | Indications
    """
    path = str(getattr(args, "public_pisa_info_path", "") or "").strip()
    if not path or not os.path.exists(path):
        return {}, pd.DataFrame(), pd.DataFrame([{
            "File": path,
            "Loaded": False,
            "Rows": 0,
            "Reason": "public PISA supplement 1 metadata not found",
        }])
    try:
        info_df = pd.read_excel(path)
    except Exception as exc:
        return {}, pd.DataFrame(), pd.DataFrame([{"File": path, "Loaded": False, "Rows": 0, "Reason": str(exc)}])

    compound_col = _find_column_case_insensitive(info_df, ["Compound"])
    target_col = _find_column_case_insensitive(info_df, ["Curated Targets", "Curated targets", "Targets"])
    cell_col = _find_column_case_insensitive(info_df, ["Assayed in cells", "Assayed in cell", "Cells"])
    lysate_col = _find_column_case_insensitive(info_df, ["Assayed in lysates", "Assayed in lysate", "Lysates"])
    indication_col = _find_column_case_insensitive(info_df, ["Indications", "Indication", "Disease"])
    if compound_col is None:
        return {}, info_df, pd.DataFrame([{"File": path, "Loaded": False, "Rows": int(len(info_df)), "Reason": "missing Compound column"}])

    info = {}
    for _, row in info_df.iterrows():
        compound = _norm_str(row.get(compound_col, ""))
        if not compound:
            continue
        info[normalize_compound_key(compound)] = {
            "Compound": compound,
            "Curated_Targets": _norm_str(row.get(target_col, "")) if target_col else "",
            "Assayed_in_cells": _yes_like(row.get(cell_col, "")) if cell_col else None,
            "Assayed_in_lysates": _yes_like(row.get(lysate_col, "")) if lysate_col else None,
            "Indications": _norm_str(row.get(indication_col, "")) if indication_col else "",
        }
    report = pd.DataFrame([{"File": path, "Loaded": True, "Rows": int(len(info_df)), "Reason": ""}])
    return info, info_df, report


def _public_rep_cols_for_matrix(raw_df, matrix_name, measure="Log2FC"):
    pattern = rf"^Rep\d+_{re.escape(measure)}_{re.escape(matrix_name)}$"
    cols = [c for c in raw_df.columns if re.match(pattern, str(c), flags=re.I)]
    return sorted(cols, key=_public_rep_sort_key)


def load_public_pisa_data(args):
    """Read processed eLife Public PISA tables and build lysate + cell datasets.

    The Fig.1 processed tables contain both lysate and intact-cell matrices:
      Rep*_Log2FC_Lysate / Rep*_nSD_Lysate
      Rep*_Log2FC_Cell   / Rep*_nSD_Cell

    Supplement 1 supplies curated targets, matrix availability and indications.
    """
    print("[Info] 1B. 加载 Public PISA processed Fig.1 tables: lysate + cell ...")
    paths = _resolve_public_processed_table_paths(args)
    info_map, info_df, info_report = _load_public_pisa_compound_info(args)
    report_records = []
    for _, r in info_report.iterrows():
        report_records.append({"Stage": "supp1_metadata", **r.to_dict()})

    if not paths:
        print("[Warning] 未找到 Public PISA processed Fig.1 tables；请检查 --public_pisa_processed_files 或 data/processed 文件名。")
        return pd.DataFrame(), {}, pd.DataFrame(report_records)

    tables = []
    for path in paths:
        try:
            df = pd.read_excel(path)
            df["Public_Source_File"] = os.path.basename(path)
            tables.append(df)
            report_records.append({"Stage": "fig1_processed", "File": path, "Loaded": True, "Rows": int(len(df)), "Reason": ""})
        except Exception as exc:
            print(f"[Warning] 读取 Public PISA processed table 失败，跳过 {path}: {exc}")
            report_records.append({"Stage": "fig1_processed", "File": path, "Loaded": False, "Rows": 0, "Reason": str(exc)})

    if not tables:
        return pd.DataFrame(), {}, pd.DataFrame(report_records)

    raw_df = pd.concat(tables, ignore_index=True)
    compound_col = _find_column_case_insensitive(raw_df, ["Compound"])
    target_col = _find_column_case_insensitive(raw_df, ["Curated targets", "Curated Targets", "Targets"])
    protein_col = _find_column_case_insensitive(raw_df, ["Protein", "Gene Symbol", "Gene"])
    uniprot_col = _find_column_case_insensitive(raw_df, ["Uniprot ID", "UniProt ID", "Uniprot", "UniProt"])

    required = {"Compound": compound_col, "Curated targets": target_col, "Protein": protein_col}
    missing = [name for name, col in required.items() if col is None]
    if missing:
        raise ValueError(f"Public PISA processed tables 缺少必要列: {missing}")

    raw_df = raw_df.copy()
    raw_df[compound_col] = raw_df[compound_col].map(_norm_str)
    raw_df = raw_df[raw_df[compound_col] != ""].copy()
    raw_df[protein_col] = raw_df[protein_col].map(_norm_str)
    raw_df = raw_df[raw_df[protein_col] != ""].copy()

    matrix_specs = [
        ("Lysate", SOURCE_PUBLIC_LYSATE, "lysate", "Assayed_in_lysates"),
        ("Cell", SOURCE_PUBLIC_CELL, "intact cells", "Assayed_in_cells"),
    ]

    meta_records, drug_omics_dict = [], {}
    compound_groups = raw_df.groupby(compound_col, sort=False, dropna=False)
    for compound, g in compound_groups:
        compound = _norm_str(compound)
        if not compound:
            continue
        info = info_map.get(normalize_compound_key(compound), {})
        target_values = []
        if info.get("Curated_Targets"):
            target_values.append(info.get("Curated_Targets"))
        if target_col in g.columns:
            target_values.extend([_norm_str(x) for x in g[target_col].dropna().tolist()])
        targets_str = joined_targets([t for v in target_values for t in split_targets(v)])
        public_target_list = split_targets(targets_str)
        indication = _norm_str(info.get("Indications", "")) or _norm_str(getattr(args, "public_pisa_default_indication", ""))

        for matrix_name, source, incubation, assayed_key in matrix_specs:
            assayed_flag = info.get(assayed_key, None)
            if assayed_flag is False:
                report_records.append({
                    "Stage": "matrix_build", "Compound": compound, "Matched": False,
                    "Matched_Matrix_Name": f"processed_eLife_Fig1_{matrix_name}",
                    "Reason": f"supp1 marks {matrix_name} as not assayed",
                })
                continue

            fc_cols = _public_rep_cols_for_matrix(raw_df, matrix_name, "Log2FC")
            nsd_cols = _public_rep_cols_for_matrix(raw_df, matrix_name, "nSD")
            if not fc_cols:
                report_records.append({
                    "Stage": "matrix_build", "Compound": compound, "Matched": False,
                    "Matched_Matrix_Name": f"processed_eLife_Fig1_{matrix_name}",
                    "Reason": f"missing Rep*_Log2FC_{matrix_name} columns",
                })
                continue
            if not nsd_cols:
                report_records.append({
                    "Stage": "matrix_build", "Compound": compound, "Matched": False,
                    "Matched_Matrix_Name": f"processed_eLife_Fig1_{matrix_name}",
                    "Reason": f"missing Rep*_nSD_{matrix_name} columns",
                })
                continue

            tmp = g.copy()
            tmp["Gene Symbol"] = tmp[protein_col].map(_norm_str)
            tmp["Uniprot ID"] = tmp[uniprot_col].map(_norm_str) if uniprot_col is not None else ""
            for c in fc_cols + nsd_cols:
                tmp[c] = pd.to_numeric(tmp[c], errors="coerce")
            tmp = tmp.dropna(subset=fc_cols, how="all")
            if tmp.empty:
                report_records.append({
                    "Stage": "matrix_build", "Compound": compound, "Matched": False,
                    "Matched_Matrix_Name": f"processed_eLife_Fig1_{matrix_name}",
                    "Reason": f"no {matrix_name} log2FC values",
                })
                continue

            keep_cols = []
            for c in ["Gene Symbol", "Uniprot ID", compound_col, target_col, "Public_Source_File"] + fc_cols + nsd_cols:
                if c in tmp.columns and c not in keep_cols:
                    keep_cols.append(c)
            tmp = tmp[keep_cols].copy()

            public_p_stats = _compute_public_pisa_moderated_pvalues(tmp, fc_cols)
            for _col in public_p_stats.columns:
                tmp[_col] = public_p_stats[_col].values

            tmp = _collapse_public_duplicate_genes_replicate_level(tmp, fc_cols)
            tmp["Public_Replicate_Columns"] = ";".join(map(str, fc_cols))
            tmp["Public_Replicate_nSD_Columns"] = ";".join(map(str, nsd_cols))
            tmp["Public_Replicate_Count"] = int(len(fc_cols))
            tmp["Public_Matrix"] = matrix_name
            tmp["Public_nSD_Source"] = f"processed_eLife_Fig1_{matrix_name}"

            drug_id = make_drug_id(compound, source)
            drug_omics_dict[drug_id] = tmp
            meta_records.append({
                "Drug_ID": drug_id,
                "Compound Name": compound,
                "Designed_Targets": targets_str,
                "Off_Targets": "",
                "Targets": joined_targets(public_target_list),
                "Target_List": public_target_list,
                "Indications": indication,
                "Incubation status": incubation,
                "Source": source,
                "Is_Public": True,
                "Public_State": "",
                "PISA_Matrix_Name": f"processed_eLife_Fig1_{matrix_name}",
                "PISA_Replicate_Columns": ";".join(map(str, fc_cols)),
                "PISA_nSD_Columns": ";".join(map(str, nsd_cols)),
                "PISA_Source_Files": ";".join(sorted(set(tmp.get("Public_Source_File", pd.Series(dtype=str)).dropna().astype(str).tolist()))),
                "Assayed_in_cells": info.get("Assayed_in_cells", np.nan),
                "Assayed_in_lysates": info.get("Assayed_in_lysates", np.nan),
            })
            report_records.append({
                "Stage": "matrix_build", "Compound": compound, "Matched": True,
                "Matched_Matrix_Name": f"processed_eLife_Fig1_{matrix_name}",
                "Reason": "", "Replicate_Columns": ";".join(map(str, fc_cols)),
                "nSD_Columns": ";".join(map(str, nsd_cols)),
                "Rows_After_Dedup": int(len(tmp)),
            })

    meta_df = pd.DataFrame(meta_records)
    report_df = pd.DataFrame(report_records)
    n_lysate = int((meta_df.get("Source", pd.Series(dtype=str)) == SOURCE_PUBLIC_LYSATE).sum()) if not meta_df.empty else 0
    n_cell = int((meta_df.get("Source", pd.Series(dtype=str)) == SOURCE_PUBLIC_CELL).sum()) if not meta_df.empty else 0
    print(f"       -> Public PISA lysate compounds loaded: {n_lysate}")
    print(f"       -> Public PISA cell compounds loaded: {n_cell}")
    print(f"       -> Public PISA processed files: {len(paths)} file(s), rows={sum(len(x) for x in tables)}")
    return meta_df, drug_omics_dict, report_df


# Compatibility wrapper for older callers.
def load_public_pisa_lysate(args):
    return load_public_pisa_data(args)


def normalize_inputs_before_engagement(metadata_df, drug_omics_dict, output_dir=None):
    """Normalize metadata and omics tables before nSD/engagement calculation.

    This is the earliest safe point after all sources have been loaded. It
    guarantees:
      1. metadata has one row per Drug_ID;
      2. every per-drug omics table has one row per Gene Symbol.

    The second guarantee makes nSD/engagement computation operate on unique
    Gene Symbols, rather than fixing duplicated Drug_ID/Gene pairs only after
    engagement has already been calculated.
    """
    if metadata_df is None or metadata_df.empty:
        return pd.DataFrame(), drug_omics_dict or {}

    output_dir = output_dir or "."
    check_dir(output_dir)

    meta = metadata_df.copy()
    if "Drug_ID" not in meta.columns:
        return meta, drug_omics_dict or {}

    # 1. Collapse duplicate metadata rows for the same Drug_ID.
    meta_dup_mask = meta.duplicated(subset=["Drug_ID"], keep=False)
    if meta_dup_mask.any():
        audit_path = os.path.join(output_dir, "PreEngagement_Duplicate_Drug_ID_Metadata_Audit.csv")
        try:
            meta.loc[meta_dup_mask].sort_values("Drug_ID").to_csv(audit_path, index=False)
            print(f"[Warning] metadata_df contains duplicated Drug_ID rows. Audit saved to: {audit_path}")
        except Exception as exc:
            print(f"[Warning] Failed to save duplicated Drug_ID metadata audit: {exc}")

        def _first_nonempty(series):
            for v in series:
                if isinstance(v, (list, tuple, set)):
                    if len(v) > 0:
                        return v
                elif not _is_null_like(v):
                    return v
            return series.iloc[0] if len(series) else ""

        rows = []
        for drug_id, g in meta.groupby("Drug_ID", sort=False, dropna=False):
            row = {}
            for col in meta.columns:
                if col == "Drug_ID":
                    row[col] = drug_id
                elif col == "Target_List":
                    targets = []
                    for v in g[col] if col in g.columns else []:
                        if isinstance(v, (list, tuple, set)):
                            targets.extend([_norm_str(x) for x in v if not _is_null_like(x)])
                        else:
                            targets.extend(split_targets(v))
                    row[col] = sorted(set([x for x in targets if x]))
                elif col in {"Targets", "Designed_Targets", "Off_Targets"}:
                    targets = []
                    if col == "Targets" and "Target_List" in g.columns:
                        for v in g["Target_List"]:
                            if isinstance(v, (list, tuple, set)):
                                targets.extend([_norm_str(x) for x in v if not _is_null_like(x)])
                            else:
                                targets.extend(split_targets(v))
                    for v in g[col]:
                        targets.extend(split_targets(v))
                    row[col] = joined_targets(sorted(set([x for x in targets if x])))
                else:
                    row[col] = _first_nonempty(g[col])
            rows.append(row)
        meta = pd.DataFrame(rows)
        print(f"       -> metadata_df deduplicated by Drug_ID: {len(metadata_df)} -> {len(meta)} rows")

    # 2. Collapse duplicate Gene Symbol rows before nSD/engagement calculation.
    omics = dict(drug_omics_dict or {})
    audit_rows = []
    for drug_id, df in list(omics.items()):
        if df is None or df.empty or "Gene Symbol" not in df.columns:
            continue
        tmp = df.copy()
        tmp["Gene Symbol"] = tmp["Gene Symbol"].map(_norm_str)
        dup_mask = tmp.duplicated(subset=["Gene Symbol"], keep=False) & tmp["Gene Symbol"].ne("")
        if dup_mask.any():
            audit = tmp.loc[dup_mask].copy()
            audit.insert(0, "Drug_ID", drug_id)
            audit_rows.append(audit)
            omics[drug_id] = collapse_duplicate_genes(tmp)
            print(f"[Warning] {drug_id}: duplicate Gene Symbol rows collapsed before nSD/engagement calculation.")
        else:
            omics[drug_id] = tmp

    if audit_rows:
        audit_df = pd.concat(audit_rows, ignore_index=True)
        audit_path = os.path.join(output_dir, "PreEngagement_Duplicate_GeneSymbol_Audit.csv")
        try:
            audit_df.to_csv(audit_path, index=False)
            print(f"       -> Duplicate Gene Symbol audit saved to: {audit_path}")
        except Exception as exc:
            print(f"[Warning] Failed to save duplicate Gene Symbol audit table: {exc}")

    # Keep omics dict aligned with the final metadata table.
    valid_ids = set(meta["Drug_ID"].astype(str))
    omics = {k: v for k, v in omics.items() if str(k) in valid_ids}
    return meta.reset_index(drop=True), omics


def deduplicate_engagement_df(engagement_df, audit_path=None):
    """Ensure one engagement record per (Drug_ID, Gene).

    Duplicate pairs can occur when metadata contains repeated Drug_ID rows or
    when an upstream input table still carries duplicate Gene Symbol entries.
    For benchmark lookup, each drug-gene pair must be unique.

    Representative selection priority:
      1. engaged=True
      2. larger abs_nSD
      3. larger abs(log2_FC)
      4. larger P_Val
      5. earlier original row order
    """
    if engagement_df is None or engagement_df.empty:
        return pd.DataFrame() if engagement_df is None else engagement_df

    required = {"Drug_ID", "Gene"}
    if not required.issubset(set(engagement_df.columns)):
        return engagement_df

    key_cols = ["Drug_ID", "Gene"]
    dup_mask = engagement_df.duplicated(subset=key_cols, keep=False)
    if not dup_mask.any():
        return engagement_df

    n_dup_rows = int(dup_mask.sum())
    n_dup_pairs = int(engagement_df.loc[dup_mask, key_cols].drop_duplicates().shape[0])
    print(
        f"[Warning] Compound engagement contains duplicated (Drug_ID, Gene) pairs: "
        f"{n_dup_pairs} pairs / {n_dup_rows} rows. Keeping one representative row per pair."
    )

    if audit_path:
        try:
            check_dir(os.path.dirname(audit_path))
            engagement_df.loc[dup_mask].sort_values(key_cols).to_csv(audit_path, index=False)
            print(f"          Duplicate audit saved to: {audit_path}")
        except Exception as exc:
            print(f"[Warning] Failed to save duplicate engagement audit table: {exc}")

    df = engagement_df.copy()
    df["_original_order_for_dedup"] = np.arange(len(df))
    df["_engaged_priority_for_dedup"] = df.get("Engaged", False)
    if df["_engaged_priority_for_dedup"].dtype == object:
        df["_engaged_priority_for_dedup"] = (
            df["_engaged_priority_for_dedup"].astype(str).str.lower().isin(["true", "1", "yes", "y"])
        )
    df["_engaged_priority_for_dedup"] = df["_engaged_priority_for_dedup"].fillna(False).astype(bool).astype(int)

    df["_abs_nsd_priority_for_dedup"] = pd.to_numeric(df.get("abs_nSD", 0.0), errors="coerce").fillna(0.0)
    df["_abs_fc_priority_for_dedup"] = pd.to_numeric(df.get("log2_FC", 0.0), errors="coerce").abs().fillna(0.0)
    df["_p_priority_for_dedup"] = pd.to_numeric(df.get("P_Val", 0.0), errors="coerce").fillna(0.0)

    df = df.sort_values(
        key_cols + [
            "_engaged_priority_for_dedup",
            "_abs_nsd_priority_for_dedup",
            "_abs_fc_priority_for_dedup",
            "_p_priority_for_dedup",
            "_original_order_for_dedup",
        ],
        ascending=[True, True, False, False, False, False, True],
    )
    out = df.drop_duplicates(subset=key_cols, keep="first").copy()
    out = out.sort_values("_original_order_for_dedup")
    helper_cols = [c for c in out.columns if c.endswith("_for_dedup")]
    out = out.drop(columns=helper_cols).reset_index(drop=True)
    return out


def annotate_compound_engagement(metadata_df, drug_omics_dict, args):
    """按统一规则计算 compound engagement。

    In-house iTSA 与 Public PISA lysate/cell 使用同一套候选蛋白筛选标准：
        abs(gene-level log2_FC) > cutoff and FDR < cutoff
        i.e. log10_adjp > -log10(FDR cutoff).

    对 Public PISA：
        - gene-level log2_FC 使用对应矩阵 replicate log2FC 的均值；
        - p-value / adjusted p-value 来自对应矩阵 replicate log2FC 的 moderated one-sample test；
        - replicate-level nSD 保留为审计字段，但不参与候选蛋白筛选。
    """
    print("[Info] 1C. 计算 Compound engagement: unified |log2FC| + FDR cutoff for In-house and Public PISA lysate/cell ...")
    fc_cutoff = resolve_engagement_fc_cutoff(args)
    inhouse_fdr_cutoff = resolve_inhouse_fdr_cutoff(args)
    inhouse_log10adjp_cutoff = _safe_neglog10_cutoff(inhouse_fdr_cutoff)

    print(
        "       -> Unified engagement rule for In-house iTSA and Public PISA: "
        f"abs(gene-level log2_FC) > {fc_cutoff:.4f} and log10_adjp > {inhouse_log10adjp_cutoff:.4f} "
        f"(FDR < {inhouse_fdr_cutoff:g})"
    )
    print(
        "       -> Public PISA note: replicate-level nSD columns are retained for audit, "
        "but are not used for candidate protein selection."
    )

    all_long = []
    source_map = metadata_df.set_index("Drug_ID")["Source"].to_dict() if not metadata_df.empty else {}
    for _, meta in metadata_df.iterrows():
        drug_id = meta["Drug_ID"]
        source = meta["Source"]
        df = drug_omics_dict.get(drug_id)
        if df is None or df.empty:
            continue

        if is_public_pisa_source(source):
            rep_cols = _public_rep_cols_from_df(df)
            if rep_cols:
                for rep_idx, rep_col in enumerate(rep_cols, start=1):
                    tmp = df[["Gene Symbol", rep_col]].copy()
                    tmp = tmp.rename(columns={rep_col: "log2_FC"})
                    tmp["log2_FC"] = pd.to_numeric(tmp["log2_FC"], errors="coerce")
                    tmp = tmp.dropna(subset=["log2_FC"])
                    if tmp.empty:
                        continue
                    tmp["Drug_ID"] = drug_id
                    tmp["Source"] = source
                    tmp["Replicate"] = f"Rep{rep_idx}"
                    tmp["Replicate_Column"] = str(rep_col)
                    tmp["Observation_ID"] = f"{drug_id}__Rep{rep_idx}"
                    all_long.append(tmp)
                continue

        tmp = df[["Gene Symbol", "log2_FC"]].copy()
        tmp["Drug_ID"] = drug_id
        tmp["Source"] = source
        tmp["Replicate"] = ""
        tmp["Replicate_Column"] = ""
        tmp["Observation_ID"] = drug_id
        all_long.append(tmp)

    if not all_long:
        return drug_omics_dict, pd.DataFrame()

    long_df = pd.concat(all_long, ignore_index=True)
    long_df["log2_FC"] = pd.to_numeric(long_df["log2_FC"], errors="coerce")
    long_df = long_df.dropna(subset=["log2_FC"])
    # nSD background rule:
    # - data_source_scope == "both": Public replicate observations + In-house compound observations
    #   jointly form the protein-wise background.
    # - data_source_scope == "public": all Public replicate observations form the Public-only background.
    # - data_source_scope == "inhouse": In-house compound observations form the In-house-only background.
    z_background_mode = "Both" if str(args.data_source_scope).lower() == "both" else str(args.data_source_scope)

    pivot = long_df.pivot_table(index="Observation_ID", columns="Gene Symbol", values="log2_FC", aggfunc="mean")
    mean = pivot.mean(axis=0, skipna=True)
    std = pivot.std(axis=0, skipna=True, ddof=1).replace(0, np.nan)
    zmat = (pivot - mean) / std
    zmat = zmat.replace([np.inf, -np.inf], np.nan).fillna(0.0)
    z_df = zmat.reset_index().melt(id_vars="Observation_ID", var_name="Gene Symbol", value_name="nSD")
    obs_meta = long_df[["Observation_ID", "Drug_ID", "Source", "Replicate", "Replicate_Column"]].drop_duplicates()
    z_df = z_df.merge(obs_meta, on="Observation_ID", how="left")
    z_df["Source"] = z_df["Source"].fillna(z_df["Drug_ID"].map(source_map)).fillna("")
    z_df["nSD_Background"] = z_background_mode

    z_lookup = z_df.set_index(["Drug_ID", "Gene Symbol", "Replicate_Column"])["nSD"].to_dict() if not z_df.empty else {}
    z_lookup_no_rep = z_df[z_df["Replicate_Column"].fillna("").eq("")].set_index(["Drug_ID", "Gene Symbol"])["nSD"].to_dict() if not z_df.empty else {}

    engagement_records = []
    for _, meta in metadata_df.iterrows():
        drug_id = meta["Drug_ID"]
        source = meta["Source"]
        df = drug_omics_dict.get(drug_id)
        if df is None or df.empty:
            continue
        df = df.copy()

        # p-value / adjusted p-value 与 nSD 严格分离。
        df["log10_p"] = _coerce_optional_numeric_column(df, "log10_p")
        df["has_original_log10_p"] = df["log10_p"].notna()
        df["log10_p"] = df["log10_p"].fillna(0.0)

        df["log10_adjp"] = _coerce_optional_numeric_column(df, "log10_adjp")
        df["has_original_log10_adjp"] = df["log10_adjp"].notna()
        df["log10_adjp"] = df["log10_adjp"].fillna(0.0)

        if is_public_pisa_source(source):
            rep_cols = _public_rep_cols_from_df(df)
            rep_log2fc_strings, rep_nsd_strings, rep_pass_fc_strings = [], [], []
            gene_nsd_values, gene_abs_nsd_values, gene_engaged_values, gene_log2fc_mean_values = [], [], [], []
            gene_pass_fc_values, gene_pass_fdr_values = [], []
            gene_rep_count_values = []
            gene_max_abs_rep_nsd_values = []
            gene_max_abs_rep_fc_values = []

            for _, row in df.iterrows():
                gene = row["Gene Symbol"]
                rep_fc_vals, rep_nsd_vals, rep_pass_fc = [], [], []
                for rep_col in rep_cols:
                    fc_val = pd.to_numeric(row.get(rep_col, np.nan), errors="coerce")
                    if pd.isna(fc_val):
                        continue
                    nsd_col = _public_matching_nsd_col(rep_col, df)
                    if nsd_col is not None and pd.notna(row.get(nsd_col, np.nan)):
                        nsd_val = float(pd.to_numeric(row.get(nsd_col, np.nan), errors="coerce"))
                    else:
                        # Fallback for legacy public inputs without source-provided nSD.
                        nsd_val = float(z_lookup.get((drug_id, gene, str(rep_col)), 0.0))
                    pass_fc = bool(abs(float(fc_val)) > fc_cutoff)
                    rep_fc_vals.append(float(fc_val))
                    rep_nsd_vals.append(float(nsd_val))
                    rep_pass_fc.append(pass_fc)

                if len(rep_fc_vals) == 0:
                    # Defensive fallback for legacy public tables without replicate columns.
                    fc_val = float(pd.to_numeric(row.get("log2_FC", 0.0), errors="coerce"))
                    nsd_val = float(z_lookup_no_rep.get((drug_id, gene), 0.0))
                    rep_fc_vals = [fc_val]
                    rep_nsd_vals = [nsd_val]
                    rep_pass_fc = [abs(fc_val) > fc_cutoff]

                mean_fc = float(np.nanmean(rep_fc_vals)) if len(rep_fc_vals) else 0.0
                mean_nsd = float(np.nanmean(rep_nsd_vals)) if len(rep_nsd_vals) else 0.0
                # Unified Public PISA candidate rule: same as In-house iTSA.
                # Replicate-level nSD is retained only for audit; it no longer determines
                # whether a Public PISA protein is selected as engaged/candidate.
                gene_pass_fc = bool(abs(mean_fc) > fc_cutoff)
                gene_pass_fdr = bool(
                    row.get("has_original_log10_adjp", False) and
                    float(row.get("log10_adjp", 0.0)) > inhouse_log10adjp_cutoff
                )
                any_engaged = bool(gene_pass_fc and gene_pass_fdr)
                gene_log2fc_mean_values.append(mean_fc)
                gene_nsd_values.append(mean_nsd)
                gene_abs_nsd_values.append(abs(mean_nsd))
                gene_max_abs_rep_nsd_values.append(float(np.nanmax(np.abs(rep_nsd_vals))) if len(rep_nsd_vals) else 0.0)
                gene_max_abs_rep_fc_values.append(float(np.nanmax(np.abs(rep_fc_vals))) if len(rep_fc_vals) else 0.0)
                gene_pass_fc_values.append(gene_pass_fc)
                gene_pass_fdr_values.append(gene_pass_fdr)
                gene_engaged_values.append(any_engaged)
                gene_rep_count_values.append(int(len(rep_fc_vals)))
                rep_log2fc_strings.append(_format_semicolon_values(rep_fc_vals))
                rep_nsd_strings.append(_format_semicolon_values(rep_nsd_vals))
                rep_pass_fc_strings.append(_format_semicolon_bools(rep_pass_fc))

            df["log2_FC"] = gene_log2fc_mean_values
            df["nSD"] = gene_nsd_values
            df["abs_nSD"] = gene_abs_nsd_values
            df["Max_abs_Replicate_nSD"] = gene_max_abs_rep_nsd_values
            df["Max_abs_Replicate_log2FC"] = gene_max_abs_rep_fc_values
            df["Public_Replicate_Log2FCs"] = rep_log2fc_strings
            df["Public_Replicate_nSDs"] = rep_nsd_strings
            df["Public_Replicate_Pass_FC"] = rep_pass_fc_strings
            df["Public_Gene_Pass_FC"] = gene_pass_fc_values
            df["Public_Gene_Pass_FDR"] = gene_pass_fdr_values
            df["Public_Replicate_Observed_Count"] = gene_rep_count_values
            df["engaged"] = gene_engaged_values
            df["nSD_Background"] = np.where(
                df.get("Public_nSD_Source", "").astype(str).str.contains("processed_eLife_Fig1", na=False),
                df.get("Public_nSD_Source", "").astype(str) + "_replicate_nSD",
                z_background_mode,
            ) if "Public_nSD_Source" in df.columns else z_background_mode
            df["Engagement_Rule"] = f"Public PISA: |mean log2FC|>{fc_cutoff:.4g} & FDR<{inhouse_fdr_cutoff:g}; replicate nSD retained for audit only"

        else:
            df["nSD"] = [float(z_lookup_no_rep.get((drug_id, g), 0.0)) for g in df["Gene Symbol"]]
            df["abs_nSD"] = df["nSD"].abs()
            pass_fc = pd.to_numeric(df["log2_FC"], errors="coerce").abs() > fc_cutoff
            if source == SOURCE_INHOUSE:
                pass_stat = df["has_original_log10_adjp"] & (df["log10_adjp"] > inhouse_log10adjp_cutoff)
                df["engaged"] = pass_fc & pass_stat
                df["Engagement_Rule"] = f"In-house: |log2FC|>{fc_cutoff:.4g} & FDR<{inhouse_fdr_cutoff:g}"
            else:
                has_adj = df["has_original_log10_adjp"].any()
                if has_adj:
                    df["engaged"] = pass_fc & df["has_original_log10_adjp"] & (df["log10_adjp"] > inhouse_log10adjp_cutoff)
                    df["Engagement_Rule"] = f"Other/FDR: |log2FC|>{fc_cutoff:.4g} & FDR<{inhouse_fdr_cutoff:g}"
                else:
                    df["engaged"] = pass_fc
                    df["Engagement_Rule"] = f"Other/no-FDR: |log2FC|>{fc_cutoff:.4g}"

        # 与旧版 data_builder 兼容：significant 字段现在代表 source-aware engagement。
        df["significant"] = df["engaged"]
        drug_omics_dict[drug_id] = df

        known_targets = set(meta.get("Target_List", []))
        for _, r in df.iterrows():
            engagement_records.append({
                "Drug_ID": drug_id,
                "Compound": meta["Compound Name"],
                "Source": source,
                "Gene": r["Gene Symbol"],
                "log2_FC": float(r["log2_FC"]),
                "nSD": float(r["nSD"]),
                "abs_nSD": float(r["abs_nSD"]),
                "Max_abs_Replicate_nSD": float(r.get("Max_abs_Replicate_nSD", np.nan)) if pd.notna(r.get("Max_abs_Replicate_nSD", np.nan)) else np.nan,
                "Max_abs_Replicate_log2FC": float(r.get("Max_abs_Replicate_log2FC", np.nan)) if pd.notna(r.get("Max_abs_Replicate_log2FC", np.nan)) else np.nan,
                "nSD_Background": r.get("nSD_Background", z_background_mode),
                "Has_PValue": bool(r.get("has_original_log10_p", False)),
                "P_Val": float(r.get("log10_p", 0.0)),
                "Has_Adjusted_PValue": bool(r.get("has_original_log10_adjp", False)),
                "log10_adjp": float(r.get("log10_adjp", 0.0)),
                "Public_Replicate_Columns": r.get("Public_Replicate_Columns", ""),
                "Public_Replicate_Log2FCs": r.get("Public_Replicate_Log2FCs", ""),
                "Public_Replicate_nSDs": r.get("Public_Replicate_nSDs", ""),
                "Public_Replicate_Pass_FC": r.get("Public_Replicate_Pass_FC", ""),
                "Public_Gene_Pass_FC": bool(r.get("Public_Gene_Pass_FC", False)),
                "Public_Gene_Pass_FDR": bool(r.get("Public_Gene_Pass_FDR", False)),
                "Public_Replicate_Observed_Count": int(r.get("Public_Replicate_Observed_Count", 0)) if pd.notna(r.get("Public_Replicate_Observed_Count", np.nan)) else 0,
                "Engagement_Rule": r.get("Engagement_Rule", ""),
                "Engaged": bool(r["engaged"]),
                "Is_Curated_Target": r["Gene Symbol"] in known_targets,
            })

    engagement_df = pd.DataFrame(engagement_records)
    engagement_df = deduplicate_engagement_df(
        engagement_df,
        audit_path=os.path.join(getattr(args, "output_dir", "."), "Compound_Engagement_Duplicate_Drug_Gene_Audit.csv")
    )
    return drug_omics_dict, engagement_df

def build_expression_matrices(metadata_df, drug_omics_dict):
    records = []
    for _, meta in metadata_df.iterrows():
        drug_id = meta["Drug_ID"]
        df = drug_omics_dict.get(drug_id)
        if df is None or df.empty:
            continue
        for _, r in df.iterrows():
            records.append({
                "Drug_ID": drug_id,
                "Gene": r["Gene Symbol"],
                "log2FC": float(r["log2_FC"]),
                "log10_p": float(r.get("log10_p", 0.0)),
            })
    if not records:
        return pd.DataFrame(), pd.DataFrame(), pd.DataFrame()
    df_all = pd.DataFrame(records)
    fc_matrix = df_all.pivot_table(index="Drug_ID", columns="Gene", values="log2FC", fill_value=0.0, aggfunc="mean")
    p_matrix = df_all.pivot_table(index="Drug_ID", columns="Gene", values="log10_p", fill_value=0.0, aggfunc="mean")
    return df_all, fc_matrix, p_matrix




def _matrix_scope_key(scope):
    scope = str(scope or "both").strip().lower()
    if scope == "all":
        scope = "both"
    if scope not in {"both", "inhouse", "public"}:
        scope = "both"
    return scope


def matrix_cache_paths(args, scope=None):
    """Return cache paths for concatenated log2FC/log10_p matrices."""
    scope_key = _matrix_scope_key(scope or getattr(args, "data_source_scope", "both"))
    cache_dir = getattr(args, "matrix_cache_dir", "data/processed/matrix_cache")
    check_dir(cache_dir)
    return {
        "scope": scope_key,
        "fc": os.path.join(cache_dir, f"Combined_Log2FC_Matrix_{scope_key}.csv"),
        "p": os.path.join(cache_dir, f"Combined_Log10P_Matrix_{scope_key}.csv"),
        "long": os.path.join(cache_dir, f"Combined_Long_Table_{scope_key}.csv"),
    }


def _read_matrix_csv(path):
    if not os.path.exists(path):
        return pd.DataFrame()
    df = pd.read_csv(path, index_col=0)
    df.index = df.index.astype(str)
    df.columns = df.columns.astype(str)
    return df.apply(pd.to_numeric, errors="coerce").fillna(0.0)


def get_or_build_background_matrices(args, metadata_df=None, drug_omics_dict=None, scope=None, force_rebuild=False):
    """Load or build concatenated log2FC/log10_p matrices.

    The cache is shared by batch benchmark and single-compound API mode. When
    metadata_df/drug_omics_dict are supplied, the matrices are built from the
    already-loaded data; otherwise the function loads compounds_summary In-house
    and/or Public PISA data according to `scope`.
    """
    scope_key = _matrix_scope_key(scope or getattr(args, "data_source_scope", "both"))
    paths = matrix_cache_paths(args, scope_key)
    rebuild = bool(force_rebuild or getattr(args, "rebuild_matrix_cache", False))

    if (not rebuild) and os.path.exists(paths["fc"]) and os.path.exists(paths["p"]):
        print(f"[Info] 读取缓存矩阵: {paths['fc']} / {paths['p']}")
        fc_matrix = _read_matrix_csv(paths["fc"])
        p_matrix = _read_matrix_csv(paths["p"])
        df_all = pd.DataFrame()
        if os.path.exists(paths["long"]):
            try:
                df_all = pd.read_csv(paths["long"])
            except Exception:
                df_all = pd.DataFrame()
        return df_all, fc_matrix, p_matrix

    print(f"[Info] 构建并缓存 log2FC/log10_p 矩阵: scope={scope_key}")
    if metadata_df is None or drug_omics_dict is None:
        meta_parts, omics_parts = [], {}
        if source_scope_enabled(SOURCE_INHOUSE, scope_key):
            in_meta, in_omics = load_inhouse_data(args)
            meta_parts.append(in_meta)
            omics_parts.update(in_omics)
        if source_scope_enabled(SOURCE_PUBLIC, scope_key):
            pub_meta, pub_omics, _ = load_public_pisa_data(args)
            meta_parts.append(pub_meta)
            omics_parts.update(pub_omics)
        metadata_df = pd.concat([x for x in meta_parts if x is not None and not x.empty], ignore_index=True) if meta_parts else pd.DataFrame()
        drug_omics_dict = omics_parts

    df_all, fc_matrix, p_matrix = build_expression_matrices(metadata_df, drug_omics_dict)
    if fc_matrix.empty:
        print("[Warning] 背景矩阵为空，未写入 cache。")
        return df_all, fc_matrix, p_matrix

    fc_matrix.to_csv(paths["fc"])
    p_matrix.to_csv(paths["p"])
    if not df_all.empty:
        df_all.to_csv(paths["long"], index=False)
    print(f"       -> log2FC matrix saved: {paths['fc']}")
    print(f"       -> log10_p matrix saved: {paths['p']}")
    return df_all, fc_matrix, p_matrix


def compute_single_nsd_from_background(df_single, fc_background, drug_id):
    """Compute nSD for a single input by appending it to the background matrix."""
    if fc_background is None:
        fc_background = pd.DataFrame()
    df = df_single.copy()
    df["Gene Symbol"] = df["Gene Symbol"].astype(str).str.strip()
    single_fc = pd.Series(
        pd.to_numeric(df["log2_FC"], errors="coerce").fillna(0.0).values,
        index=df["Gene Symbol"].values,
        name=drug_id,
        dtype=float,
    )
    single_matrix = single_fc.to_frame().T
    if fc_background.empty:
        combined = single_matrix.copy()
    else:
        combined = pd.concat([fc_background, single_matrix], axis=0, sort=True).fillna(0.0)
    mean = combined.mean(axis=0, skipna=True)
    std = combined.std(axis=0, skipna=True, ddof=1).replace(0, np.nan)
    nsd = ((combined.loc[drug_id] - mean) / std).replace([np.inf, -np.inf], np.nan).fillna(0.0)
    df["nSD"] = df["Gene Symbol"].map(nsd.to_dict()).fillna(0.0).astype(float)
    df["abs_nSD"] = df["nSD"].abs()
    return df, combined


def append_single_to_p_matrix(df_single, p_background, drug_id):
    df = df_single.copy()
    single_p = pd.Series(
        pd.to_numeric(df["log10_p"], errors="coerce").fillna(0.0).values,
        index=df["Gene Symbol"].astype(str).str.strip().values,
        name=drug_id,
        dtype=float,
    )
    single_matrix = single_p.to_frame().T
    if p_background is None or p_background.empty:
        return single_matrix.copy()
    return pd.concat([p_background, single_matrix], axis=0, sort=True).fillna(0.0)


def drop_ablation_score_columns(df):
    """Remove Ablation_xxx_Score columns from user-facing candidate CSVs."""
    if df is None or df.empty:
        return df
    score_cols = [c for c in df.columns if re.match(r"^Ablation_.*_Score$", str(c))]
    if not score_cols:
        return df
    return df.drop(columns=score_cols)


def _has_real_pvalue_for_rank(df_res):
    """Return True if this candidate table has real p-value inputs."""
    if df_res is None or df_res.empty or "Has_PValue" not in df_res.columns:
        return False
    s = df_res["Has_PValue"]
    if s.dtype == object:
        s = s.astype(str).str.lower().isin(["true", "1", "yes", "y"])
    else:
        s = s.fillna(False).astype(bool)
    return bool(s.any())


def _source_aware_omics_rank_col_for_drug(df_res):
    """Select the omics representative rank for one compound."""
    if 'P_Rank' in df_res.columns:
        return 'P_Rank'
    if 'FC_Rank' in df_res.columns:
        return 'FC_Rank'
    return None


def kg_disease_nodes(df_kg):
    """Return canonical diseases with at least one positive Parquet prior edge."""
    if df_kg is None or getattr(df_kg, "empty", True):
        return []
    required = {"x_name", "relation", "evidence_score"}
    if required.issubset(df_kg.columns):
        score = pd.to_numeric(df_kg["evidence_score"], errors="coerce")
        sub = df_kg[
            df_kg["relation"].astype(str).eq("disease_protein")
            & score.notna()
            & np.isfinite(score)
            & score.gt(0)
        ]
        names = sorted(set(sub["x_name"].dropna().astype(str).str.strip()) - {""})
        if names:
            return names
    names = list(getattr(df_kg, "attrs", {}).get("disease_names", ()))
    return sorted(set(str(x).strip() for x in names if str(x).strip()))



def build_kg_disease_protein_score_lookup(df_kg, disease_nodes=None):
    """Build disease priors strictly from Parquet edge ``properties.evidence_score``.

    Disease names and synonyms are normalized case-insensitively. If several
    ontology disease nodes or duplicate DIS-GEN rows map to the same disease
    alias and gene symbol, the maximum positive evidence score is retained.
    No kg.csv, generic score-column, or 0.01 fallback is used.
    """
    del disease_nodes  # aliases are already carried by the normalized Parquet table
    return build_parquet_disease_protein_score_lookup(df_kg)


def get_kg_disease_protein_score(score_lookup, disease_name, gene):
    """Return the direct native-Parquet disease-gene evidence score."""
    return get_parquet_disease_protein_score(score_lookup, disease_name, gene)



def export_subnetwork_tables(data, ranks_df, output_prefix):
    """Export complete node and edge tables for downstream custom visualization.

    Files written:
      - <output_prefix>_Subnetwork_Nodes.csv
      - <output_prefix>_Subnetwork_Edges.csv
      - <output_prefix>_Subnetwork_Cluster_Summary.csv
    """
    if data is None:
        return
    node_names = list(getattr(data, 'node_names', []))
    if not node_names:
        return
    try:
        x_feats = data.x.detach().cpu().numpy() if hasattr(data.x, 'detach') else np.asarray(data.x)
    except Exception:
        x_feats = np.asarray(data.x)

    feature_names = list(getattr(data, 'feature_names', []))
    node_roles = list(getattr(data, 'node_roles', []))
    if len(node_roles) != len(node_names):
        node_roles = []
        for i, n in enumerate(node_names):
            if x_feats.shape[1] > 4 and x_feats[i, 4] == 1.0:
                node_roles.append('disease')
            elif x_feats.shape[1] > 3 and x_feats[i, 3] == 1.0:
                signed_fc = float(x_feats[i, 0] - x_feats[i, 1]) if x_feats.shape[1] > 1 else 0.0
                node_roles.append('candidate_protein_stabilized' if signed_fc >= 0 else 'candidate_protein_destabilized')
            else:
                node_roles.append('other')

    # Unique, undirected edge records from data_builder.py when available.
    edge_records = list(getattr(data, 'edge_records', []))
    if not edge_records:
        try:
            edge_index = data.edge_index.detach().cpu().numpy() if hasattr(data.edge_index, 'detach') else np.asarray(data.edge_index)
            edge_attr = data.edge_attr.detach().cpu().numpy() if getattr(data, 'edge_attr', None) is not None and hasattr(data.edge_attr, 'detach') else getattr(data, 'edge_attr', None)
        except Exception:
            edge_index, edge_attr = None, None
        seen = set()
        if edge_index is not None and edge_index.size:
            for k in range(edge_index.shape[1]):
                i, j = int(edge_index[0, k]), int(edge_index[1, k])
                key = tuple(sorted((i, j)))
                if i == j or key in seen:
                    continue
                seen.add(key)
                score = np.nan
                if edge_attr is not None:
                    try:
                        score = float(np.asarray(edge_attr)[k].ravel()[0])
                    except Exception:
                        score = np.nan
                edge_records.append({
                    'source': node_names[i],
                    'target': node_names[j],
                    'source_index': i,
                    'target_index': j,
                    'relation': '',
                    'score': score,
                    'distance': np.nan,
                })

    # Topology communities / clusters from the complete exported subnetwork.
    cluster_map = {n: -1 for n in node_names}
    try:
        G = nx.Graph()
        G.add_nodes_from(node_names)
        for e in edge_records:
            G.add_edge(str(e.get('source')), str(e.get('target')), weight=float(e.get('score', 1.0) or 1.0))
        if G.number_of_edges() > 0:
            try:
                communities = list(nx.algorithms.community.greedy_modularity_communities(G, weight='weight'))
            except Exception:
                communities = list(nx.connected_components(G))
            communities = sorted(communities, key=lambda c: (-len(c), sorted(map(str, c))[0] if c else ''))
            for cid, comm in enumerate(communities, start=1):
                for n in comm:
                    cluster_map[str(n)] = cid
    except Exception:
        pass

    disease_association_scores = dict(getattr(data, 'disease_association_scores', {}) or {})
    disease_pagerank_status = str(getattr(data, 'disease_pagerank_status', '') or '')

    rank_lookup = {}
    if ranks_df is not None and isinstance(ranks_df, pd.DataFrame) and not ranks_df.empty:
        gene_col = 'Gene' if 'Gene' in ranks_df.columns else ('Gene Symbol' if 'Gene Symbol' in ranks_df.columns else None)
        if gene_col:
            rank_lookup = ranks_df.set_index(gene_col).to_dict('index')

    rows = []
    for i, n in enumerate(node_names):
        x = x_feats[i]
        signed_fc = float(x[0] - x[1]) if x_feats.shape[1] > 1 else np.nan
        row = {
            'Node_ID': int(i),
            'Node_Name': n,
            'Node_Role': node_roles[i],
            'Topology_Cluster': int(cluster_map.get(n, -1)),
            'Is_Candidate': bool(x_feats.shape[1] > 3 and x[3] == 1.0),
            'Is_Disease': bool(x_feats.shape[1] > 4 and x[4] == 1.0),
            'Signed_log2FC': signed_fc,
            'Abs_FC': abs(signed_fc) if np.isfinite(signed_fc) else np.nan,
            'Thermal_Statistical_Evidence': float(x[2]) if x_feats.shape[1] > 2 else np.nan,
            'Disease_Association_Score': float(disease_association_scores.get(n, 0.0)),
            'Disease_Association_Source': 'edges.parquet::properties.evidence_score',
            'Disease_Indication': str(getattr(data, 'disease_name', '') or ''),
            'DiseaseWeighted_PageRank': float(x[6]) if x_feats.shape[1] > 6 else np.nan,
            'DWPR_Algorithm': 'weighted_pagerank_with_retained_disease_node',
            'DWPR_Status': disease_pagerank_status,
            'Degree_Normalized': float(x[7]) if x_feats.shape[1] > 7 else np.nan,
            'HitPPI_PageRank': float(x[8]) if x_feats.shape[1] > 8 else np.nan,
        }
        extra = rank_lookup.get(n, {})
        for c in [
            'FC_Rank', 'P_Rank', 'Degree_Rank', 'DWPR_Rank',
            'TIDPC_Rank', 'TIDPC_RankSum', 'TIDPC_NormalizedMean', 'TIDPC_P_Norm', 'TIDPC_DWPR_Norm', 'TIDPC_Score', 'TIDPC_Component_Ranks', 'TIDPC_Method',
            'Is_True_Target', 'Total_Candidates'
        ]:
            if c in extra:
                row[c] = extra[c]
        rows.append(row)
    df_nodes = pd.DataFrame(rows)
    df_nodes.to_csv(f'{output_prefix}_Subnetwork_Nodes.csv', index=False)

    edge_rows = []
    for e in edge_records:
        src = str(e.get('source'))
        tgt = str(e.get('target'))
        edge_rows.append({
            'Source': src,
            'Target': tgt,
            'Source_ID': int(e.get('source_index', node_names.index(src) if src in node_names else -1)),
            'Target_ID': int(e.get('target_index', node_names.index(tgt) if tgt in node_names else -1)),
            'Source_Role': node_roles[node_names.index(src)] if src in node_names else '',
            'Target_Role': node_roles[node_names.index(tgt)] if tgt in node_names else '',
            'Source_Cluster': int(cluster_map.get(src, -1)),
            'Target_Cluster': int(cluster_map.get(tgt, -1)),
            'Relation': e.get('relation', ''),
            'Score': e.get('score', np.nan),
            'Distance': e.get('distance', np.nan),
        })
    pd.DataFrame(edge_rows).to_csv(f'{output_prefix}_Subnetwork_Edges.csv', index=False)

    if not df_nodes.empty:
        summary = (
            df_nodes.groupby('Topology_Cluster')
            .agg(
                N_Nodes=('Node_Name', 'count'),
                N_Candidates=('Is_Candidate', 'sum'),
                N_Disease=('Is_Disease', 'sum'),
                N_Disease_Prior_Seeds=('Disease_Association_Score', lambda x: int((pd.to_numeric(x, errors='coerce').fillna(0) > 0).sum())),
                Median_DWPR=('DiseaseWeighted_PageRank', 'median'),
                Nodes=('Node_Name', lambda x: ';'.join(map(str, x)))
            )
            .reset_index()
            .sort_values(['N_Nodes', 'Topology_Cluster'], ascending=[False, True])
        )
        summary.to_csv(f'{output_prefix}_Subnetwork_Cluster_Summary.csv', index=False)


def save_known_target_engagement_tables(metadata_df, engagement_df, output_dir):
    """Save known-target quantification and engagement audit tables.

    Each row corresponds to one compound-known-target pair. For In-house iTSA,
    statistical evidence is reported as p-value/log10_adjp when available. For
    Public PISA lysate, replicate-level log2FC, nSD and replicate engagement
    flags are reported, while gene-level nSD is the mean replicate nSD.
    """
    records = []
    if metadata_df.empty:
        return pd.DataFrame()
    engagement_lookup = {}
    if not engagement_df.empty:
        engagement_df = deduplicate_engagement_df(
            engagement_df,
            audit_path=os.path.join(output_dir, "Compound_Engagement_Duplicate_Drug_Gene_Audit.csv")
        )
        engagement_lookup = engagement_df.set_index(["Drug_ID", "Gene"]).to_dict("index")

    for _, meta in metadata_df.iterrows():
        for t in meta.get("Target_List", []):
            hit = engagement_lookup.get((meta["Drug_ID"], t), {})
            source = meta["Source"]
            detected = bool(hit)
            engaged = bool(hit.get("Engaged", False)) if hit else False
            if is_public_pisa_source(source):
                stat_type = "nSD"
                stat_value = hit.get("nSD", np.nan)
                stat_label = "mean replicate nSD"
            elif bool(hit.get("Has_Adjusted_PValue", False)):
                stat_type = "log10_adjp"
                stat_value = hit.get("log10_adjp", np.nan)
                stat_label = "-log10(FDR)"
            elif bool(hit.get("Has_PValue", False)):
                stat_type = "P_Val"
                stat_value = hit.get("P_Val", np.nan)
                stat_label = "-log10(p)"
            else:
                stat_type = "nSD"
                stat_value = hit.get("nSD", np.nan)
                stat_label = "nSD"

            records.append({
                "Drug_ID": meta["Drug_ID"],
                "Compound": meta["Compound Name"],
                "Source": source,
                "Target": t,
                "Quantified": detected,
                "Detected": detected,  # backward-compatible alias
                "Engaged": engaged,
                "log2_FC": hit.get("log2_FC", np.nan),
                "abs_log2_FC": abs(hit.get("log2_FC", np.nan)) if hit else np.nan,
                "Statistic_Type": stat_type,
                "Statistic_Label": stat_label,
                "Statistic_Value": stat_value,
                "nSD": hit.get("nSD", np.nan),
                "abs_nSD": hit.get("abs_nSD", np.nan),
                "Max_abs_Replicate_nSD": hit.get("Max_abs_Replicate_nSD", np.nan),
                "Max_abs_Replicate_log2FC": hit.get("Max_abs_Replicate_log2FC", np.nan),
                "P_Val": hit.get("P_Val", np.nan),
                "log10_adjp": hit.get("log10_adjp", np.nan),
                "Public_Replicate_Columns": hit.get("Public_Replicate_Columns", ""),
                "Public_Replicate_Log2FCs": hit.get("Public_Replicate_Log2FCs", ""),
                "Public_Replicate_nSDs": hit.get("Public_Replicate_nSDs", ""),
                "Public_Replicate_Pass_FC": hit.get("Public_Replicate_Pass_FC", ""),
                "Public_Replicate_Observed_Count": hit.get("Public_Replicate_Observed_Count", np.nan),
                "Engagement_Rule": hit.get("Engagement_Rule", ""),
            })
    out = pd.DataFrame(records)
    if out.empty:
        return out

    # New publication-facing audit table requested by the user.
    out.to_csv(os.path.join(output_dir, "Known_Target_Quantification_Engagement_Details.csv"), index=False)

    # Backward-compatible filenames used by previous benchmark workflow.
    out.to_csv(os.path.join(output_dir, "Known_Target_Engagement_Filter_All_Sources.csv"), index=False)
    public_all = out[out["Source"].map(is_public_pisa_source)].copy()
    public_all[public_all["Engaged"]].to_csv(os.path.join(output_dir, "Public_PISA_All_Known_Targets_In_Engagement.csv"), index=False)
    public_all.to_csv(os.path.join(output_dir, "Public_PISA_All_Known_Target_Quantification_Engagement_Details.csv"), index=False)
    for source_name, sub in public_all.groupby("Source"):
        source_slug = _source_slug(source_name)
        sub[sub["Engaged"]].to_csv(os.path.join(output_dir, f"{source_slug}_Known_Targets_In_Engagement.csv"), index=False)
        sub.to_csv(os.path.join(output_dir, f"{source_slug}_Known_Target_Quantification_Engagement_Details.csv"), index=False)

    summary = out.groupby("Source").agg(
        Total_Target_Pairs=("Target", "count"),
        Detected_Target_Pairs=("Detected", "sum"),
        Engaged_Target_Pairs=("Engaged", "sum"),
        Compounds_With_Targets=("Compound", "nunique"),
    ).reset_index()
    summary.to_csv(os.path.join(output_dir, "Known_Target_Engagement_Filter_Summary_By_Source.csv"), index=False)
    return out

def prepare_weighted_kg_edges(df_kg, ppi_default_weight=1.0, min_edge_weight=0.01):
    """Prepare weighted protein-protein and disease-protein KG edges.

    Weight policy:
      - protein_protein: keep an existing finite positive ``score`` when present;
        otherwise use ``ppi_default_weight``.
      - disease_protein: retain only rows with a finite positive
        ``edges.properties.evidence_score``. Invalid/non-positive rows are
        dropped and never receive an artificial fallback weight.

    The resulting PPI ``score`` is consumed by Hit-PPI PageRank and by the
    protein-protein portion of DWPR. Positive disease-protein ``score`` values
    are inserted as weighted edges between the retained disease node and the
    current protein subnetwork during DWPR calculation. ``distance = 1 / score``
    is retained for audit and graph-distance utilities.
    """
    if df_kg is None or df_kg.empty:
        return pd.DataFrame(columns=['x_name', 'y_name', 'relation', 'score', 'weight', 'distance'])

    try:
        ppi_default_weight = float(ppi_default_weight)
    except Exception as exc:
        raise ValueError(f"Invalid --ppi_default_weight: {ppi_default_weight}") from exc
    if not np.isfinite(ppi_default_weight) or ppi_default_weight <= 0:
        raise ValueError("--ppi_default_weight must be a finite positive number.")

    try:
        min_edge_weight = float(min_edge_weight)
    except Exception:
        min_edge_weight = 0.01
    if not np.isfinite(min_edge_weight) or min_edge_weight <= 0:
        min_edge_weight = 0.01

    df_filtered = df_kg[df_kg['relation'].isin(['protein_protein', 'disease_protein'])].copy()
    if df_filtered.empty:
        return df_filtered

    if 'score' in df_filtered.columns:
        raw_score = pd.to_numeric(df_filtered['score'], errors='coerce')
    else:
        raw_score = pd.Series(np.nan, index=df_filtered.index, dtype=float)

    valid_positive = raw_score.notna() & np.isfinite(raw_score) & (raw_score > 0)
    is_ppi = df_filtered['relation'].astype(str).eq('protein_protein')

    final_score = raw_score.astype(float).copy()
    # Restore an explicit default weight for PPI edges lacking a usable score.
    final_score.loc[is_ppi & ~valid_positive] = ppi_default_weight
    # Disease-gene priors must come from a real positive evidence_score.
    # Drop malformed/missing rows rather than fabricating a minimum score.
    invalid_disease = (~is_ppi) & (~valid_positive)
    df_filtered = df_filtered.loc[~invalid_disease].copy()
    final_score = final_score.loc[df_filtered.index]

    df_filtered['score'] = final_score.astype(float)
    df_filtered['weight'] = df_filtered['score']
    df_filtered['distance'] = 1.0 / df_filtered['score']

    n_ppi = int(is_ppi.sum())
    n_ppi_defaulted = int((is_ppi & ~valid_positive).sum())
    n_dg = int((~is_ppi).sum())
    n_dg_dropped = int(invalid_disease.sum())
    print(
        f"[Info] KG edge weighting: PPI edges={n_ppi}, "
        f"PPI defaulted={n_ppi_defaulted} at weight={ppi_default_weight:g}; "
        f"disease-protein edges={n_dg}, invalid disease priors dropped={n_dg_dropped}."
    )
    return df_filtered


def run_batch_analysis(args):
    check_dir(args.output_dir)
    # ==============================================================
    # 1. 读取并统一 compounds_summary In-house + Public PISA 数据
    # ==============================================================
    meta_parts, omics_parts = [], {}

    if source_scope_enabled(SOURCE_INHOUSE, args.data_source_scope):
        in_meta, in_omics = load_inhouse_data(args)
        meta_parts.append(in_meta)
        omics_parts.update(in_omics)

    pisa_report = pd.DataFrame()
    if source_scope_enabled(SOURCE_PUBLIC, args.data_source_scope):
        pub_meta, pub_omics, pisa_report = load_public_pisa_data(args)
        meta_parts.append(pub_meta)
        omics_parts.update(pub_omics)


    metadata_df = pd.concat([x for x in meta_parts if x is not None and not x.empty], ignore_index=True) if meta_parts else pd.DataFrame()
    if metadata_df.empty:
        print("[Error] 没有加载到任何化合物数据。")
        return

    # Before calculating nSD/engagement, enforce one metadata row per Drug_ID and
    # one row per Gene Symbol inside each compound-specific omics table.
    metadata_df, omics_parts = normalize_inputs_before_engagement(metadata_df, omics_parts, args.output_dir)

    metadata_df.to_csv(os.path.join(args.output_dir, "Unified_Compound_Metadata.csv"), index=False)
    if not pisa_report.empty:
        pisa_report.to_csv(os.path.join(args.output_dir, "Public_PISA_Loading_Report.csv"), index=False)

    drug_omics_dict, engagement_df = annotate_compound_engagement(metadata_df, omics_parts, args)
    obsolete_all_engagement = os.path.join(args.output_dir, "Compound_Engagement_All_Proteins.csv")
    if os.path.exists(obsolete_all_engagement):
        try:
            os.remove(obsolete_all_engagement)
            print(f"[Info] Removed obsolete large export: {obsolete_all_engagement}")
        except OSError as exc:
            print(f"[Warning] Could not remove obsolete large export {obsolete_all_engagement}: {exc}")
    if not engagement_df.empty:
        # Intentionally do not export Compound_Engagement_All_Proteins.csv.
        # The all-protein table can be extremely large and is not required by
        # downstream benchmark calculations. Keep only the much smaller positive table.
        engagement_df.loc[engagement_df["Engaged"]].to_csv(
            os.path.join(args.output_dir, "Compound_Engagement_Positive_Proteins.csv"), index=False
        )

    save_known_target_engagement_tables(metadata_df, engagement_df, args.output_dir)

    # ==============================================================
    # 1.5. Source-level QC: protein coverage and log2FC distribution
    # ==============================================================
    generate_source_qc_plots(metadata_df, drug_omics_dict, engagement_df, args.output_dir)

    # The full engagement table is no longer needed after QC/known-target audit.
    # Release it before graph construction and benchmark ranking to reduce peak RAM.
    del engagement_df
    del omics_parts
    gc.collect()

    df_all, fc_matrix, _p_matrix = get_or_build_background_matrices(
        args, metadata_df=metadata_df, drug_omics_dict=drug_omics_dict, scope=args.data_source_scope
    )
    if fc_matrix.empty:
        print("[Error] 表达矩阵为空。")
        return

    # ==============================================================
    # 2. Publication-facing metric set: no VIP calculation
    # ==============================================================
    print("[Info] 2. 使用发表指标体系：Thermal effect、Thermal statistical evidence、Subnetwork degree、TIDPC；DWPR保留为内部组件/消融指标；跳过 VIP。")
    vip_dict = {}

    # ==============================================================
    # 3. 加载生物学知识图谱
    # ============================================================== 
    print("[Info] 3. 直接加载 native Parquet KG（nodes.parquet + edges.parquet）...")
    df_kg = load_kg_from_parquet(
        nodes_path=args.kg_nodes_path,
        edges_path=args.kg_edges_path,
    )

    df_filtered = prepare_weighted_kg_edges(
        df_kg,
        ppi_default_weight=args.ppi_default_weight,
        min_edge_weight=0.01,
    )
    # Hit-PPI uses this protein-only PPI graph. During each compound task, the
    # current disease node and its Parquet evidence_score edges are added back
    # to a separate graph used only for DWPR.
    df_prot = df_filtered[df_filtered["relation"].eq("protein_protein")].copy()
    G_kg = nx.from_pandas_edgelist(
        df_prot, source="x_name", target="y_name",
        edge_attr=["relation", "score", "distance"]
    )
    G_kg.add_nodes_from(df_kg.attrs.get("protein_nodes", ()))
    node_to_idx = {node: i for i, node in enumerate(G_kg.nodes())}
    protein_degree_dict = dict(G_kg.degree())

    all_diseases_in_kg = kg_disease_nodes(df_kg)
    disease_prior_lookup = build_kg_disease_protein_score_lookup(df_kg)

    # ==============================================================
    # 4. 构建多进程图谱特征提取任务
    # ============================================================== 
    print("\n[Info] 4. 构建图谱特征提取任务...")
    tasks, drug_metadata, drug_cetsa_dicts_global = [], {}, {}
    skipped_no_indication = 0
    skipped_missing_disease = 0

    drug_to_indication, indication_to_drugs = {}, {}
    for _, row in metadata_df.iterrows():
        drug_id = row["Drug_ID"]
        indication = _norm_str(row.get("Indications", ""))
        if not _is_null_like(indication):
            drug_to_indication[drug_id] = indication
            indication_to_drugs.setdefault(indication, []).append(drug_id)

    for _, row in metadata_df.iterrows():
        drug_id = row["Drug_ID"]
        if drug_id not in drug_omics_dict:
            continue

        compound = row["Compound Name"]
        source = row["Source"]
        indication = _norm_str(row.get("Indications", ""))
        if _is_null_like(indication):
            skipped_no_indication += 1
            continue
        if normalize_disease_key(indication) not in disease_prior_lookup:
            skipped_missing_disease += 1
            print(
                f"[Warning] 在 Parquet DIS-GEN evidence_score 中未找到疾病/适应症，"
                f"跳过图构建: {drug_id} -> {indication}"
            )
            continue

        original_targets = row.get("Target_List", [])
        incubation = _norm_str(row.get("Incubation status", "lysate")) or "lysate"
        df_omics = drug_omics_dict[drug_id]

        engaged_genes = set(df_omics.loc[df_omics["engaged"], "Gene Symbol"].astype(str))
        # Benchmark 靶点筛选逻辑：Designed Target(s) ∪ Off-target(s) 中，只纳入已经 engaged 的 known targets。
        # 如果任意 known/off-target engaged，则该化合物的所有 engaged known/off-target pairs 均进入 benchmark。
        valid_true_targets = [t for t in original_targets if t in engaged_genes]

        df_cetsa_dict = {
            str(r["Gene Symbol"]).strip(): {
                "log2_FC": float(r["log2_FC"]),
                "log10_p": float(r.get("log10_p", 0.0)),
                "log10_adjp": float(r.get("log10_adjp", 0.0)),
                "nSD": float(r.get("nSD", 0.0)),
                "abs_nSD": float(r.get("abs_nSD", 0.0)),
                "has_original_log10_p": bool(r.get("has_original_log10_p", False)),
                "has_original_log10_adjp": bool(r.get("has_original_log10_adjp", False)),
                "Public_PISA_p_value": float(r.get("Public_PISA_p_value", np.nan)) if pd.notna(r.get("Public_PISA_p_value", np.nan)) else np.nan,
                "Public_PISA_adj_p_value": float(r.get("Public_PISA_adj_p_value", np.nan)) if pd.notna(r.get("Public_PISA_adj_p_value", np.nan)) else np.nan,
                "Public_PValue_Method": r.get("Public_PValue_Method", ""),
                "engaged": bool(r.get("engaged", False)),
                "significant": bool(r.get("engaged", False)),
            }
            for _, r in df_omics.iterrows()
        }

        tasks.append((drug_id, valid_true_targets, indication, incubation, df_cetsa_dict))
        drug_metadata[drug_id] = {
            "compound": compound,
            "source": source,
            "valid_targets": valid_true_targets,
            "all_targets": original_targets,
            "indication": indication,
            "incubation": incubation,
        }
        drug_cetsa_dicts_global[drug_id] = df_cetsa_dict

    print(f"       -> 已跳过 {skipped_no_indication} 个无 Indication 的化合物。")
    print(f"       -> 已跳过 {skipped_missing_disease} 个 Indication 不在 KG 中的化合物。")
    if len(tasks) == 0:
        print("[Error] 没有可用于图构建的化合物。若只跑 Public PISA，请检查 --public_pisa_default_indication 是否存在于 KG。")
        return

    max_workers = min(len(tasks), args.max_workers if args.max_workers > 0 else resolve_max_workers())
    print(f"       -> 开启多进程并行计算 (进程数: {max_workers}; os.cpu_count()={os.cpu_count()}) ...")
    # Windows uses spawn, so worker_initargs is pickled once per worker. The
    # NetworkX graph is converted to CSR NumPy buffers here, in the parent, so
    # each worker receives a compact payload instead of a full graph copy.
    compact_kg_start = time.perf_counter()
    compact_kg = build_compact_kg(G_kg)
    print(
        f"       -> KG 已转换为 CompactKG ({compact_kg.number_of_nodes} nodes, "
        f"{compact_kg.indices.size} half-edges, {time.perf_counter() - compact_kg_start:.2f}s)。"
    )
    # The full disease-prior lookup covers every disease in the KG and is by
    # far the largest initarg; these tasks only ever read their own indication.
    task_disease_prior = prune_disease_prior_lookup(disease_prior_lookup, tasks)
    print(
        f"       -> disease_prior_lookup 已按本批任务裁剪: "
        f"{len(disease_prior_lookup)} -> {len(task_disease_prior)} diseases。"
    )
    # Inherited by the spawned children, which is where it actually takes
    # effect: the child imports NumPy after reading these.
    _limit_worker_threads()
    worker_initargs = (
        compact_kg, node_to_idx, vip_dict,
        protein_degree_dict, args.max_diff_nodes,
        task_disease_prior,
    )
    try:
        with concurrent.futures.ProcessPoolExecutor(
            max_workers=max_workers,
            initializer=_init_worker,
            initargs=worker_initargs
        ) as executor:
            results = list(tqdm(executor.map(_process_single_drug_task, tasks, chunksize=1), total=len(tasks), desc="Building Main Graphs"))
    except (concurrent.futures.process.BrokenProcessPool, RuntimeError) as e:
        msg = str(e)
        if "ancdata" not in msg and not isinstance(e, concurrent.futures.process.BrokenProcessPool):
            raise
        print("[Warning] 多进程图构建遇到 multiprocessing / shared-memory 传输错误，自动回退到单进程模式重新计算。")
        print(f"[Warning] 原始错误: {e}")
        _init_worker(*worker_initargs)
        results = [_process_single_drug_task(t) for t in tqdm(tasks, total=len(tasks), desc="Building Main Graphs (serial fallback)")]

    # Two topology baselines, deliberately kept distinct. Hit-PPI PageRank is
    # disease-agnostic centrality on the protein-only interaction network (the
    # network-pharmacology default). Normalized degree is plain connectivity on
    # the same disease-containing graph DWPR runs on, so degree vs DWPR isolates
    # the algorithm rather than the graph.

    print(f"\n[Info] 5. 基于 Thermal effect、Thermal statistical evidence、Hit-PPI PageRank、Subnetwork degree 与 TIDPC 执行主 benchmark；DWPR 保留用于 disease-prior ablation... TIDPC mode={args.tidpc_consensus_mode}")
    print(f"       -> Batch plot mode: {args.batch_plot_mode}; compound ROC plots: {bool(args.plot_compound_rocs)}; repeated benchmark candidate tables: {bool(args.export_benchmark_candidate_tables)}")
    benchmark_records, cached_omics_ranks, all_candidate_tables = [], {}, []

    for data in tqdm(results, total=len(results), desc="Ranking candidates / exporting tables"):
        if data is None:
            continue

        drug_id = data.drug_name
        meta = drug_metadata[drug_id]
        compound = meta["compound"]
        source = meta["source"]
        valid_true_targets = meta["valid_targets"]
        x_feats, node_names = as_numpy_array(data.x), data.node_names

        candidate_indices = np.where((x_feats[:, 3] == 1.0) & (~(x_feats[:, 4] == 1.0)))[0]
        total_candidates = len(candidate_indices)
        drug_metadata[drug_id]["total_candidates"] = total_candidates

        if total_candidates == 0:
            continue

        cetsa_lookup = drug_cetsa_dicts_global.get(drug_id, {})

        res_list = []
        for idx in candidate_indices:
            gene = node_names[idx]
            cinfo = cetsa_lookup.get(gene, {})
            res_list.append({
                "Drug_ID": drug_id,
                "Compound": compound,
                "Source": source,
                "Gene": gene,
                "Abs_FC": float(x_feats[idx, 0] + x_feats[idx, 1]),
                "Signed_log2FC": float(cinfo.get("log2_FC", x_feats[idx, 0] - x_feats[idx, 1])),
                "P_Val": float(x_feats[idx, 2]),
                "Has_PValue": bool(cinfo.get("has_original_log10_p", False)),
                "log10_adjp": float(cinfo.get("log10_adjp", 0.0)),
                "Has_Adjusted_PValue": bool(cinfo.get("has_original_log10_adjp", False)),
                "DiseaseWeighted_PageRank": float(x_feats[idx, 6]),
                "Degree_Normalized": float(x_feats[idx, 7]) if x_feats.shape[1] > 7 else 0.0,
                "HitPPI_PageRank": float(x_feats[idx, 8]) if x_feats.shape[1] > 8 else 0.0,
                "Is_True_Target": int(gene in valid_true_targets),
                "Total_Candidates": int(total_candidates),
            })

        df_res = pd.DataFrame(res_list)
        # Component metric ranks use competition ranking (method="min") for clearer top-k interpretation.
        for m, c in zip(
            ["FC", "P", "HitPPI", "Degree", "DWPR"],
            ["Abs_FC", "P_Val", "HitPPI_PageRank", "Degree_Normalized",
             "DiseaseWeighted_PageRank"]
        ):
            if c in df_res.columns:
                df_res[f"{m}_Rank"] = df_res[c].rank(ascending=False, method="min")

        df_res = add_tidpc_consensus_rank_for_drug(df_res, mode=args.tidpc_consensus_mode, thermal_basis=args.thermal_basis)
        sort_col = "TIDPC_Rank" if "TIDPC_Rank" in df_res.columns else "DWPR_Rank"
        df_res = df_res.sort_values(sort_col).reset_index(drop=True)

        if args.run_random_disease_control:
            # Carry both evidence columns so random contexts use the selected basis.
            cached_cols = [c for c in [
                "Gene", "P_Val", "log10_adjp", "Thermal_Evidence_Basis", "FC_Rank", "P_Rank", "HitPPI_Rank", "Degree_Rank", "DWPR_Rank",
                "TIDPC_Rank", "TIDPC_Rank_Change_From_P", "TIDPC_RankSum", "TIDPC_NormalizedMean", "TIDPC_P_Norm", "TIDPC_DWPR_Norm", "TIDPC_Score", "TIDPC_Component_Ranks", "TIDPC_Method"
            ] if c in df_res.columns]
            cached_omics_ranks[drug_id] = df_res[cached_cols].copy()
        # df_res is no longer mutated after this point; avoid an unnecessary full copy.
        all_candidate_tables.append(df_res)

        drug_out_dir = os.path.join(args.output_dir, _safe_name(drug_id))
        check_dir(drug_out_dir)
        drop_ablation_score_columns(df_res).to_csv(os.path.join(drug_out_dir, f"{_safe_name(drug_id)}_Candidates_Rank.csv"), index=False)

        subnetwork_prefix = os.path.join(drug_out_dir, f"{_safe_name(drug_id)}")
        # Complete node/edge tables are retained for downstream publication plotting.
        export_subnetwork_tables(data, df_res, subnetwork_prefix)

        # Network/scatter rendering is the dominant serial cost for large benchmarks.
        # Default "benchmark" mode plots only compounds that contribute at least
        # one engaged known target; "all" preserves the legacy behavior; "none" skips.
        should_plot_compound = (
            args.batch_plot_mode == "all" or
            (args.batch_plot_mode == "benchmark" and len(valid_true_targets) > 0)
        )
        if should_plot_compound:
            plot_prediction_network(
                data, df_res,
                os.path.join(drug_out_dir, f"{_safe_name(drug_id)}_Subnetwork.pdf"),
                drug_id, valid_true_targets
            )
            plot_candidate_p_dwpr_tidpc_scatter(
                df_res,
                os.path.join(drug_out_dir, f"{_safe_name(drug_id)}_P_vs_DWPR_TIDPC_Top10.png"),
                drug_id,
                top_k=10,
            )
        for t in valid_true_targets:
            if t in df_res["Gene"].values:
                row = df_res[df_res["Gene"] == t].iloc[0]
                benchmark_records.append({
                    "Drug_ID": drug_id,
                    "Compound": compound,
                    "Source": source,
                    "True_Target": t,
                    "Total_Candidates": total_candidates,
                    **{k: row[k] for k in [
                        "FC_Rank", "P_Rank", "HitPPI_Rank", "Degree_Rank", "DWPR_Rank",
                        "TIDPC_Rank", "TIDPC_Rank_Change_From_P", "TIDPC_RankSum", "TIDPC_NormalizedMean", "TIDPC_P_Norm", "TIDPC_DWPR_Norm", "TIDPC_Score", "TIDPC_Component_Ranks", "TIDPC_Method",
                        "Abs_FC", "P_Val", "Has_PValue", "Thermal_Evidence_Basis",
                        "log10_adjp", "Has_Adjusted_PValue",
                        "DiseaseWeighted_PageRank", "Degree_Normalized",
                        "HitPPI_PageRank"
                    ] if k in row.index}
                })

    # Concatenate once for benchmark calculations. Repeated large aggregate CSV
    # exports are optional because per-compound candidate tables are already saved.
    df_candidates_all = pd.concat(all_candidate_tables, ignore_index=True, copy=False) if all_candidate_tables else pd.DataFrame()
    if not df_candidates_all.empty and args.export_all_candidate_tables:
        export_df = drop_ablation_score_columns(df_candidates_all)
        export_df.to_csv(os.path.join(args.output_dir, "All_Candidates_Rank_All_Sources.csv"), index=False)
        for source, sub in export_df.groupby("Source", sort=False):
            sub.to_csv(os.path.join(args.output_dir, f"All_Candidates_Rank_{_source_slug(source)}.csv"), index=False)

    # ==============================================================
    # 6. Benchmark Summary + source-specific benchmark / ROC / Hit-MRR / Heatmap
    # ============================================================== 
    if benchmark_records:
        df_bench = pd.DataFrame(benchmark_records)
        df_bench.to_csv(os.path.join(args.output_dir, "Known_Target_Benchmark_Summary.csv"), index=False)
        for source, sub in df_bench.groupby("Source"):
            sub.to_csv(os.path.join(args.output_dir, f"Known_Target_Benchmark_Summary_{_source_slug(source)}.csv"), index=False)
        public_bench = df_bench[df_bench["Source"].map(is_public_pisa_source)]
        public_bench.to_csv(os.path.join(args.output_dir, "External_Public_PISA_Benchmark_Summary.csv"), index=False)

    if not df_candidates_all.empty:
        benchmark_drug_ids = set(df_candidates_all['Drug_ID'].astype(str))
        known_target_df = pd.DataFrame([
            {
                "Drug_ID": drug_id,
                "Compound": meta["compound"],
                "Source": meta["source"],
                "True_Target": target,
                "Is_True_Target": 1,
            }
            for drug_id, meta in drug_metadata.items()
            for target in dict.fromkeys(meta["valid_targets"])
            if str(drug_id) in benchmark_drug_ids
        ])
        generate_candidate_count_outputs(df_candidates_all, args.output_dir)
        generate_benchmark_outputs(
            df_candidates_all,
            args.output_dir,
            plot_compound_rocs=bool(args.plot_compound_rocs),
            export_candidate_tables=bool(args.export_benchmark_candidate_tables),
            known_target_df=known_target_df,
        )

    # ==============================================================
    # 6b. Ablation A: jointly remove known-target disease edges by indication
    # ==============================================================
    # Disease edges are sourced *only* from disease_prior_lookup
    # (data_builder._build_drug_graph reads _SHARED_CONTEXT['disease_prior_lookup']
    # and adds one disease->protein edge per positive score), so the ablation is
    # achieved by pruning that lookup. No graph-construction code is touched,
    # which keeps the ablated run identical to the main run in every other
    # respect: same thermal input, same PPI edges, same parameters.
    #
    # Note on shared indications: the lookup is keyed by disease, not by drug,
    # so when two benchmark compounds share an indication the union of their
    # known targets is removed for both. That over-ablates slightly and can only
    # make the test harder, never easier, so it is reported as-is.
    if benchmark_records and args.run_target_edge_ablation:
        print("\n[Info] 6b. 执行 Ablation A (剔除靶点自身疾病边)...")

        def _in_ablation_scope(source):
            scope = args.target_edge_ablation_scope
            src = str(source).strip()
            if scope == "all":
                return True
            if scope == "pisa":
                return is_public_pisa_source(src)
            if scope == "pisa_lysate":
                return src == SOURCE_PUBLIC_LYSATE
            if scope == "pisa_cell":
                return src == SOURCE_PUBLIC_CELL
            if scope == "inhouse":
                return src == SOURCE_INHOUSE
            return True

        ab_drug_ids = [
            d for d in sorted(set(r["Drug_ID"] for r in benchmark_records))
            if _in_ablation_scope(drug_metadata[d].get("source", ""))
        ]
        print(f"       -> scope='{args.target_edge_ablation_scope}': {len(ab_drug_ids)} 个化合物纳入消融")

        if ab_drug_ids:
            ab_tasks = [
                (
                    drug_id,
                    drug_metadata[drug_id]["valid_targets"],
                    drug_metadata[drug_id]["indication"],
                    drug_metadata[drug_id]["incubation"],
                    drug_cetsa_dicts_global[drug_id],
                )
                for drug_id in ab_drug_ids
            ]

            # Build the ablated prior: copy, record each target's original edge
            # membership, then drop the known targets of every scoped compound
            # from its own indication's gene map. Membership must be captured
            # before any deletion because compounds can share an indication and
            # target.
            ab_prior = {
                dis_key: dict(gene_map)
                for dis_key, gene_map in prune_disease_prior_lookup(
                    disease_prior_lookup, ab_tasks).items()
            }
            direct_disease_edge = {}
            for drug_id in ab_drug_ids:
                dis_key = normalize_disease_key(drug_metadata[drug_id]["indication"])
                gene_map = ab_prior.get(dis_key, {})
                for target in drug_metadata[drug_id]["valid_targets"]:
                    target_key = normalize_gene_key(target)
                    direct_disease_edge[(drug_id, target_key)] = target_key in gene_map

            n_removed = 0
            for drug_id in ab_drug_ids:
                dis_key = normalize_disease_key(drug_metadata[drug_id]["indication"])
                gene_map = ab_prior.get(dis_key)
                if not gene_map:
                    continue
                for target in drug_metadata[drug_id]["valid_targets"]:
                    if gene_map.pop(normalize_gene_key(target), None) is not None:
                        n_removed += 1
            print(f"       -> 已从疾病先验中剔除 {n_removed} 条 disease->target 边")
            if n_removed == 0:
                print("       -> [Warn] 未剔除任何边：说明这些已知靶点本来就没有直接疾病边，"
                      "消融结果与主结果应当完全一致（这本身也是一个可报告的发现）。")

            _limit_worker_threads()
            ab_initargs = (
                compact_kg, node_to_idx, vip_dict,
                protein_degree_dict, args.max_diff_nodes,
                ab_prior,
            )
            try:
                with concurrent.futures.ProcessPoolExecutor(
                    max_workers=max_workers,
                    initializer=_init_worker,
                    initargs=ab_initargs
                ) as executor:
                    ab_results = list(tqdm(
                        executor.map(_process_single_drug_task, ab_tasks, chunksize=1),
                        total=len(ab_tasks), desc="Ablation A graphs"))
            except (concurrent.futures.process.BrokenProcessPool, RuntimeError) as e:
                if "ancdata" not in str(e) and not isinstance(
                        e, concurrent.futures.process.BrokenProcessPool):
                    raise
                print("[Warning] Ablation A 多进程失败，回退单进程。")
                _init_worker(*ab_initargs)
                ab_results = [_process_single_drug_task(t)
                              for t in tqdm(ab_tasks, desc="Ablation A (serial)")]

            ab_records = []
            for data in ab_results:
                if data is None:
                    continue
                drug_id = data.drug_name
                meta = drug_metadata[drug_id]
                x_feats, node_names = as_numpy_array(data.x), data.node_names
                cand_idx = np.where((x_feats[:, 3] == 1.0) & (~(x_feats[:, 4] == 1.0)))[0]
                if len(cand_idx) == 0:
                    continue

                rows = [{
                    "Gene": str(node_names[i]),
                    "P_Val": float(x_feats[i, 2]),
                    "log10_adjp": float(drug_cetsa_dicts_global[drug_id][str(node_names[i])]["log10_adjp"]),
                    "DiseaseWeighted_PageRank": float(x_feats[i, 6]),
                } for i in cand_idx]
                df_ab = pd.DataFrame(rows)
                df_ab["DWPR_Rank"] = df_ab["DiseaseWeighted_PageRank"].rank(
                    ascending=False, method="min")
                df_ab["P_Rank"] = df_ab["P_Val"].rank(ascending=False, method="min")
                df_ab = add_tidpc_consensus_rank_for_drug(
                    df_ab, mode=args.tidpc_consensus_mode, thermal_basis=args.thermal_basis)
                n_cand = len(df_ab)

                rank_col = "TIDPC_Rank" if "TIDPC_Rank" in df_ab.columns else "DWPR_Rank"
                for t in meta["valid_targets"]:
                    hit = df_ab[df_ab["Gene"] == t]
                    if hit.empty:
                        continue
                    ab_records.append({
                        "Drug_ID": drug_id,
                        "Compound": meta["compound"],
                        "Source": meta["source"],
                        "Indication": meta["indication"],
                        "True_Target": t,
                        "Has_Direct_Disease_Edge_PreAblation": bool(direct_disease_edge.get(
                            (drug_id, normalize_gene_key(t)), False)),
                        "Total_Candidates_Ablated": n_cand,
                        "TIDPC_Rank_Ablated": float(hit.iloc[0][rank_col]),
                        "DWPR_Rank_Ablated": float(hit.iloc[0]["DWPR_Rank"]),
                        "Rank_Pct_Ablated": float(hit.iloc[0][rank_col]) / max(n_cand, 1),
                    })

            if ab_records:
                df_ab_all = pd.DataFrame(ab_records)
                full_ranks = pd.DataFrame([{
                    "Drug_ID": r["Drug_ID"],
                    "True_Target": r["True_Target"],
                    "TIDPC_Rank_Full": r.get("TIDPC_Rank", np.nan),
                    "DWPR_Rank_Full": r.get("DWPR_Rank", np.nan),
                    "Total_Candidates_Full": r.get("Total_Candidates", np.nan),
                } for r in benchmark_records])
                full_ranks["Rank_Pct_Full"] = (
                    full_ranks["TIDPC_Rank_Full"] /
                    full_ranks["Total_Candidates_Full"].replace(0, np.nan))
                df_ab_all = df_ab_all.merge(
                    full_ranks, on=["Drug_ID", "True_Target"], how="inner")
                df_ab_all["Rank_Pct_Delta"] = (
                    df_ab_all["Rank_Pct_Ablated"] - df_ab_all["Rank_Pct_Full"])

                ab_path = os.path.join(args.output_dir, "Ablation_Target_Disease_Edge_Summary.csv")
                df_ab_all.to_csv(ab_path, index=False)
                print(f"[Success] 靶点疾病边消融明细保存至: {ab_path}")
                plot_target_edge_ablation(df_ab_all, args.output_dir)
            else:
                print("       -> [Warn] 消融后无可比较记录，跳过绘图。")

    # ==============================================================
    # 7. 随机疾病对照检验（保留旧功能，默认可关闭以减少 Public PISA 70 compounds 开销）
    # ============================================================== 
    if benchmark_records and args.run_random_disease_control and len(all_diseases_in_kg) > 0:
        print("\n[Info] 7. 执行 Random-Disease Control (随机疾病网络置信度检验)...")
        # Seeded locally so the sampled diseases are reproducible without
        # perturbing the global random module used elsewhere.
        rng = random.Random(args.random_disease_seed)

        def _in_random_disease_scope(source):
            scope = args.random_disease_scope
            src = str(source).strip()
            if scope == "all":
                return True
            if scope == "pisa":
                return is_public_pisa_source(src)
            if scope == "pisa_lysate":
                return src == SOURCE_PUBLIC_LYSATE
            if scope == "pisa_cell":
                return src == SOURCE_PUBLIC_CELL
            if scope == "inhouse":
                return src == SOURCE_INHOUSE
            return True

        bench_drug_ids = sorted(set(r["Drug_ID"] for r in benchmark_records))
        scoped_drug_ids = [
            d for d in bench_drug_ids
            if _in_random_disease_scope(drug_metadata[d].get("source", ""))
        ]

        # Funnel diagnostics: the compound count reaching this point is the
        # result of four upstream filters (disease matched in KG -> non-empty
        # candidate pool -> at least one annotated target detected -> scope),
        # so print it rather than letting a small N pass silently.
        scope_counts = Counter(
            str(drug_metadata[d].get("source", "")) for d in bench_drug_ids
        )
        print(
            f"       -> [Funnel] benchmark 化合物 {len(bench_drug_ids)} 个 "
            f"({dict(scope_counts)}) -> scope='{args.random_disease_scope}' "
            f"保留 {len(scoped_drug_ids)} 个"
        )
        if not scoped_drug_ids:
            print(
                f"       -> [Warn] scope='{args.random_disease_scope}' 未匹配到任何化合物，"
                f"跳过随机疾病对照。可用 --random_disease_scope all 放开范围。"
            )

        random_tasks = []
        for drug_id in scoped_drug_ids:
            avail_dis = [d for d in all_diseases_in_kg if d != drug_metadata[drug_id]["indication"]]
            if len(avail_dis) == 0:
                continue
            n_sample = int(args.random_disease_samples)
            sampled_dis = (
                rng.choices(avail_dis, k=n_sample) if len(avail_dis) < n_sample
                else rng.sample(avail_dis, k=n_sample)
            )

            for i, rdm_dis in enumerate(sampled_dis):
                random_tasks.append((
                    f"{drug_id}::RDM::{i}",
                    drug_metadata[drug_id]["valid_targets"],
                    rdm_dis,
                    drug_metadata[drug_id]["incubation"],
                    drug_cetsa_dicts_global[drug_id]
                ))

        # Same pattern as the main pool, but the disease-prior lookup must be
        # re-pruned: these tasks sample diseases the main pool never saw, and
        # reusing the main lookup would silently hand them empty priors.
        rdm_disease_prior = prune_disease_prior_lookup(disease_prior_lookup, random_tasks)
        rdm_initargs = (
            compact_kg, node_to_idx, vip_dict,
            protein_degree_dict, args.max_diff_nodes,
            rdm_disease_prior,
        )
        rdm_max_workers = max(1, min(len(random_tasks), max_workers)) if random_tasks else 1
        n_drugs = len(scoped_drug_ids)
        print(
            f"       -> [Cost] {n_drugs} compounds x {args.random_disease_samples} random "
            f"diseases = {len(random_tasks)} subnetwork builds (seed={args.random_disease_seed}). "
            f"This dominates the runtime; use --random_disease_samples 10 for a quick check."
        )
        print(
            f"       -> 随机疾病对照多进程 (进程数: {rdm_max_workers}; "
            f"os.cpu_count()={os.cpu_count()}; "
            f"disease_prior_lookup: {len(disease_prior_lookup)} -> {len(rdm_disease_prior)} diseases) ..."
        )
        _limit_worker_threads()
        try:
            with concurrent.futures.ProcessPoolExecutor(
                max_workers=rdm_max_workers,
                initializer=_init_worker,
                initargs=rdm_initargs
            ) as executor:
                rdm_results = list(tqdm(executor.map(_process_single_drug_task, random_tasks, chunksize=1), total=len(random_tasks), desc="Simulating Random Controls"))
        except (concurrent.futures.process.BrokenProcessPool, RuntimeError) as e:
            msg = str(e)
            if "ancdata" not in msg and not isinstance(e, concurrent.futures.process.BrokenProcessPool):
                raise
            print("[Warning] 随机疾病对照的多进程传输失败，自动回退到单进程模式。")
            print(f"[Warning] 原始错误: {e}")
            _init_worker(*rdm_initargs)
            rdm_results = [_process_single_drug_task(t) for t in tqdm(random_tasks, total=len(random_tasks), desc="Simulating Random Controls (serial fallback)")]

        random_control_records = []
        random_auc_records = []
        for data in rdm_results:
            if data is None:
                continue
            task_id = data.drug_name
            drug_id = task_id.split("::RDM::")[0]
            disease_context = getattr(data, "disease_name", "")
            valid_targets = drug_metadata[drug_id]["valid_targets"]
            total_cands = drug_metadata[drug_id].get("total_candidates", 0)
            x_feats, node_names = as_numpy_array(data.x), data.node_names

            cand_idx = np.where((x_feats[:, 3] == 1.0) & (~(x_feats[:, 4] == 1.0)))[0]
            if len(cand_idx) == 0:
                continue

            df_rdm = pd.DataFrame([
                {
                    "Gene": node_names[i],
                    "DiseaseWeighted_PageRank": float(x_feats[i, 6]),
                }
                for i in cand_idx
            ])
            omics_ranks = cached_omics_ranks.get(drug_id)
            if omics_ranks is None:
                continue

            # Re-run the full TIDPC fusion under the random disease. Only the
            # disease input differs: the thermal evidence (P_Val/P_Rank) is
            # identical by construction, because the candidate set is derived
            # from the compound's CETSA data and does not depend on the disease.
            # Without this the random rows would carry no TIDPC at all and the
            # ablation would compare the DWPR layer only.
            carry_cols = [c for c in ["Gene", "P_Val", "log10_adjp", "P_Rank"] if c in omics_ranks.columns]
            df_merged = pd.merge(df_rdm, omics_ranks[carry_cols], on="Gene", how="inner")
            if df_merged.empty:
                continue
            # Rank after the merge so DWPR_Rank, TIDPC_Rank and the percentile
            # denominator all come from the same candidate pool.
            df_merged["DWPR_Rank"] = df_merged["DiseaseWeighted_PageRank"].rank(
                ascending=False, method="min"
            )
            df_merged = add_tidpc_consensus_rank_for_drug(
                df_merged, mode=args.tidpc_consensus_mode, thermal_basis=args.thermal_basis
            )

            # ROC AUC requires the complete candidate pool, so calculate it
            # here before the random-network table is reduced to target rows.
            # Raw scores preserve tie handling and make this an exact
            # per-compound discrimination metric rather than a rank proxy.
            dwpr_auc, n_pos, n_neg = _binary_roc_auc(
                df_merged, "DiseaseWeighted_PageRank", target_genes=valid_targets
            )
            tidpc_auc, n_pos_tidpc, n_neg_tidpc = _binary_roc_auc(
                df_merged, "TIDPC_Score", target_genes=valid_targets
            )
            random_auc_records.append({
                "task_id": task_id,
                "Drug_ID": drug_id,
                "Compound": drug_metadata[drug_id]["compound"],
                "Source": drug_metadata[drug_id]["source"],
                "Condition": "Random Disease",
                "Disease_Context": disease_context,
                "N_Candidates": int(len(df_merged)),
                "N_Positive": int(max(n_pos, n_pos_tidpc)),
                "N_Negative": int(max(n_neg, n_neg_tidpc)),
                "DWPR_ROC_AUC": dwpr_auc,
                "TIDPC_ROC_AUC": tidpc_auc,
            })

            # Raw PageRank is not comparable across conditions: the true and
            # random subnetworks are different graphs, and PageRank normalizes
            # to sum 1, so a larger graph shifts every score down. Rank
            # percentile within the compound's own candidate pool is
            # scale-free and therefore comparable. Lower is better.
            n_cand = len(df_merged)
            for rank_col in ["DWPR_Rank", "TIDPC_Rank"]:
                if rank_col in df_merged.columns:
                    df_merged[f"{rank_col}_Pct"] = (
                        pd.to_numeric(df_merged[rank_col], errors="coerce") / n_cand
                    )

            for t in valid_targets:
                if t in df_merged["Gene"].values:
                    t_row = df_merged[df_merged["Gene"] == t].iloc[0]
                    random_control_records.append({
                        "task_id": task_id,
                        "Drug_ID": drug_id,
                        "Compound": drug_metadata[drug_id]["compound"],
                        "Source": drug_metadata[drug_id]["source"],
                        "Condition": "Random Disease",
                        "Disease_Context": disease_context,
                        "Total_Candidates": total_cands,
                        "DWPR_Rank": t_row["DWPR_Rank"],
                        "DWPR_Rank_Pct": t_row.get("DWPR_Rank_Pct", np.nan),
                        "DiseaseWeighted_PageRank": t_row["DiseaseWeighted_PageRank"],
                        "TIDPC_Rank": t_row.get("TIDPC_Rank", np.nan),
                        "TIDPC_Rank_Pct": t_row.get("TIDPC_Rank_Pct", np.nan),
                        "TIDPC_Score": t_row.get("TIDPC_Score", np.nan),
                    })

        # True-disease rows need the same percentile columns so the two
        # conditions are compared on identical, scale-free quantities.
        # They must also honour --random_disease_scope: without this filter the
        # true group would carry every benchmark compound while the random group
        # only carries the scoped ones, silently misaligning the paired test.
        scoped_set = set(scoped_drug_ids)
        if not df_candidates_all.empty:
            for drug_id, candidate_group in df_candidates_all[
                df_candidates_all["Drug_ID"].astype(str).isin(scoped_set)
            ].groupby("Drug_ID", sort=True):
                dwpr_auc, n_pos, n_neg = _binary_roc_auc(
                    candidate_group,
                    "DiseaseWeighted_PageRank",
                    label_col="Is_True_Target",
                )
                tidpc_auc, n_pos_tidpc, n_neg_tidpc = _binary_roc_auc(
                    candidate_group,
                    "TIDPC_Score",
                    label_col="Is_True_Target",
                )
                meta = drug_metadata.get(drug_id, {})
                random_auc_records.append({
                    "task_id": f"{drug_id}::TRUE",
                    "Drug_ID": drug_id,
                    "Compound": meta.get("compound", drug_id),
                    "Source": meta.get("source", ""),
                    "Condition": "True Disease",
                    "Disease_Context": meta.get("indication", ""),
                    "N_Candidates": int(len(candidate_group)),
                    "N_Positive": int(max(n_pos, n_pos_tidpc)),
                    "N_Negative": int(max(n_neg, n_neg_tidpc)),
                    "DWPR_ROC_AUC": dwpr_auc,
                    "TIDPC_ROC_AUC": tidpc_auc,
                })

        for r in benchmark_records:
            if r["Drug_ID"] not in scoped_set:
                continue
            rec = {"task_id": f"{r['Drug_ID']}::TRUE", "Condition": "True Disease", **r}
            denom = pd.to_numeric(r.get("Total_Candidates"), errors="coerce")
            for rank_col in ["DWPR_Rank", "TIDPC_Rank"]:
                value = pd.to_numeric(r.get(rank_col), errors="coerce")
                rec[f"{rank_col}_Pct"] = (
                    value / denom if pd.notna(value) and pd.notna(denom) and denom else np.nan
                )
            random_control_records.append(rec)

        df_rdm_summary = pd.DataFrame(random_control_records)
        df_rdm_summary.to_csv(os.path.join(args.output_dir, "Random_Disease_Control_Summary.csv"), index=False)
        df_rdm_auc = pd.DataFrame(random_auc_records)
        auc_task_path = os.path.join(args.output_dir, "Random_Disease_Control_AUC_ByTask.csv")
        df_rdm_auc.to_csv(auc_task_path, index=False)
        _summarize_random_disease_auc(
            df_rdm_auc,
            args.output_dir,
            scope_label=args.random_disease_scope,
        )
        print(f"[Success] 随机疾病逐任务 ROC AUC 保存至: {auc_task_path}")
        plot_random_disease_control(
            df_rdm_summary, args.output_dir,
            scope_label=args.random_disease_scope,
        )

    print(f"\n{'=' * 60}\n[Success] 无监督靶点探索架构执行完毕！\n{'=' * 60}")


# =====================================================================
# Modular API layer for platform integration / single-compound calls
# =====================================================================

def load_kg_context(args):
    """Load native Parquet KG context for protein-only Hit-PPI and disease-node DWPR."""
    print("[Info] 加载 native Parquet 生物医学知识图谱上下文...")
    df_kg = load_kg_from_parquet(
        nodes_path=args.kg_nodes_path,
        edges_path=args.kg_edges_path,
    )
    df_filtered = prepare_weighted_kg_edges(
        df_kg,
        ppi_default_weight=args.ppi_default_weight,
        min_edge_weight=0.01,
    )
    df_prot = df_filtered[df_filtered["relation"].eq("protein_protein")].copy()
    G_kg = nx.from_pandas_edgelist(
        df_prot, source="x_name", target="y_name",
        edge_attr=["relation", "score", "distance"]
    )
    G_kg.add_nodes_from(df_kg.attrs.get("protein_nodes", ()))
    node_to_idx = {node: i for i, node in enumerate(G_kg.nodes())}
    protein_degree_dict = dict(G_kg.degree())
    all_diseases_in_kg = kg_disease_nodes(df_kg)
    disease_prior_lookup = build_kg_disease_protein_score_lookup(df_kg)
    return {
        "df_kg": df_kg,
        "G_kg": G_kg,
        "node_to_idx": node_to_idx,
        "protein_degree_dict": protein_degree_dict,
        "all_diseases_in_kg": all_diseases_in_kg,
        "disease_prior_lookup": disease_prior_lookup,
    }


def load_single_compound_omics(single_input_csv):
    """Read a single-compound omics table.

    Required columns: Gene Symbol, log2_FC, log10_p.
    Optional column: log10_adjp, used for FDR-based engagement when available.
    nSD is not required; it is computed by appending this compound to the cached
    Public + In-house background log2FC matrix.
    """
    df = pd.read_csv(single_input_csv)
    required_cols = ["Gene Symbol", "log2_FC", "log10_p"]
    missing = [c for c in required_cols if c not in df.columns]
    if missing:
        raise ValueError(f"single input CSV must contain columns: {required_cols}. Missing: {missing}")

    df = collapse_duplicate_genes(df)
    df["log2_FC"] = pd.to_numeric(df["log2_FC"], errors="coerce").fillna(0.0)
    df["log10_p"] = pd.to_numeric(df["log10_p"], errors="coerce")
    df["has_original_log10_p"] = df["log10_p"].notna()
    df["log10_p"] = df["log10_p"].fillna(0.0)
    df["log10_adjp"] = _coerce_optional_numeric_column(df, "log10_adjp")
    df["has_original_log10_adjp"] = df["log10_adjp"].notna()
    df["log10_adjp"] = df["log10_adjp"].fillna(0.0)
    # nSD is computed later with background matrices.
    return df


def prepare_single_compound_metadata(args, drug_id):
    targets_str = _norm_str(args.single_targets)
    target_list = split_targets(targets_str)
    return pd.DataFrame([{
        "Drug_ID": drug_id,
        "Compound Name": drug_id,
        "Designed_Targets": targets_str,
        "Off_Targets": "",
        "Targets": joined_targets(target_list),
        "Target_List": target_list,
        "Indications": _norm_str(args.single_disease_name),
        "Incubation status": _norm_str(args.single_incubation_status) or "lysate",
        "Source": SOURCE_INHOUSE,
        "Is_Public": False,
        "Public_State": _norm_str(getattr(args, "single_public_state", "")),
    }])


def apply_single_compound_engagement(df_omics, args):
    """Apply the In-house source-aware engagement rule to a single-compound table."""
    fc_cutoff = resolve_engagement_fc_cutoff(args)
    inhouse_fdr_cutoff = resolve_inhouse_fdr_cutoff(args)
    inhouse_log10adjp_cutoff = _safe_neglog10_cutoff(inhouse_fdr_cutoff)
    df = df_omics.copy()
    df["log10_adjp"] = _coerce_optional_numeric_column(df, "log10_adjp").fillna(0.0)
    if "has_original_log10_adjp" not in df.columns:
        df["has_original_log10_adjp"] = False
    df["engaged"] = (
        (df["log2_FC"].abs() > fc_cutoff)
        & df["has_original_log10_adjp"].fillna(False).astype(bool)
        & (df["log10_adjp"] > inhouse_log10adjp_cutoff)
    )
    df["Engagement_Rule"] = f"Single/In-house: |log2FC|>{fc_cutoff:.4g} & FDR<{inhouse_fdr_cutoff:g}"
    df["significant"] = df["engaged"]
    return df


def build_cetsa_dict(df_omics):
    return {
        str(r["Gene Symbol"]).strip(): {
            "log2_FC": float(r.get("log2_FC", 0.0)),
            "log10_p": float(r.get("log10_p", 0.0)),
            "log10_adjp": float(r.get("log10_adjp", 0.0)),
            "nSD": float(r.get("nSD", 0.0)),
            "abs_nSD": float(r.get("abs_nSD", 0.0)),
            "has_original_log10_p": bool(r.get("has_original_log10_p", False)),
            "has_original_log10_adjp": bool(r.get("has_original_log10_adjp", False)),
            "engaged": bool(r.get("engaged", False)),
            "significant": bool(r.get("engaged", False)),
        }
        for _, r in df_omics.iterrows()
    }


def rank_candidates_from_graph(data, drug_id, compound, source, valid_true_targets, cetsa_lookup, kg_score_map=None, itsa_only_pr_map=None, tidpc_consensus_mode='normalized_mean', thermal_basis='adjusted'):
    """Convert a PyG subnetwork object to the publication-facing candidate table.

    Scoring uses the shared ranking function; defaults match the CLI: adjusted
    P evidence and equal-weight normalized fusion.
    """
    x_feats, node_names = as_numpy_array(data.x), data.node_names
    candidate_indices = np.where((x_feats[:, 3] == 1.0) & (~(x_feats[:, 4] == 1.0)))[0]
    res_list = []
    for idx in candidate_indices:
        gene = node_names[idx]
        cinfo = cetsa_lookup.get(gene, {})
        res_list.append({
            "Drug_ID": drug_id,
            "Compound": compound,
            "Source": source,
            "Gene": gene,
            "Abs_FC": float(x_feats[idx, 0] + x_feats[idx, 1]),
            "Signed_log2FC": float(cinfo.get("log2_FC", x_feats[idx, 0] - x_feats[idx, 1])),
            "P_Val": float(x_feats[idx, 2]),
            "Has_PValue": bool(cinfo.get("has_original_log10_p", False)),
            "log10_adjp": float(cinfo.get("log10_adjp", 0.0)),
            "Has_Adjusted_PValue": bool(cinfo.get("has_original_log10_adjp", False)),
            "DiseaseWeighted_PageRank": float(x_feats[idx, 6]),
            "Degree_Normalized": float(x_feats[idx, 7]) if x_feats.shape[1] > 7 else 0.0,
            "HitPPI_PageRank": float(x_feats[idx, 8]) if x_feats.shape[1] > 8 else 0.0,
            "Is_True_Target": int(gene in valid_true_targets),
            "Total_Candidates": int(len(candidate_indices)),
        })
    df_res = pd.DataFrame(res_list)
    if df_res.empty:
        return df_res
    for m, c in zip(
        ["FC", "P", "HitPPI", "Degree", "DWPR"],
        ["Abs_FC", "P_Val", "HitPPI_PageRank", "Degree_Normalized", "DiseaseWeighted_PageRank"]
    ):
        if c in df_res.columns:
            df_res[f"{m}_Rank"] = df_res[c].rank(ascending=False, method="min")
    df_res = add_tidpc_consensus_rank_for_drug(df_res, mode=tidpc_consensus_mode, thermal_basis=thermal_basis)
    sort_col = "TIDPC_Rank" if "TIDPC_Rank" in df_res.columns else "DWPR_Rank"
    return df_res.sort_values(sort_col).reset_index(drop=True)


def run_single_compound_analysis(args):
    """Run the same target-prioritization analysis for one compound and one disease prior.

    Outputs under <output_dir>/<compound>/:
      - <compound>_Candidates_Rank.csv
      - <compound>_Subnetwork.pdf / <compound>_Subnetwork.png
    """
    if not args.single_input_csv:
        raise ValueError("--single_input_csv is required for single-compound mode.")
    if not args.single_disease_name:
        raise ValueError("--single_disease_name is required for single-compound mode.")

    check_dir(args.output_dir)
    drug_id = _safe_name(args.single_compound_name or Path(args.single_input_csv).stem)
    compound = drug_id
    drug_out_dir = os.path.join(args.output_dir, drug_id)
    check_dir(drug_out_dir)

    df_omics = load_single_compound_omics(args.single_input_csv)

    # Build/read Public + In-house background matrices, append the single input,
    # then compute nSD for every protein in the single input.
    _, fc_background, p_background = get_or_build_background_matrices(args, scope="both")
    df_omics, fc_matrix_with_single = compute_single_nsd_from_background(df_omics, fc_background, drug_id)
    _p_matrix_with_single = append_single_to_p_matrix(df_omics, p_background, drug_id)

    # Save single+background matrices for audit/reuse by downstream platform code.
    fc_matrix_with_single_path = os.path.join(drug_out_dir, f"{_safe_name(drug_id)}_Log2FC_Matrix_With_Background.csv")
    p_matrix_with_single_path = os.path.join(drug_out_dir, f"{_safe_name(drug_id)}_Log10P_Matrix_With_Background.csv")
    fc_matrix_with_single.to_csv(fc_matrix_with_single_path)
    _p_matrix_with_single.to_csv(p_matrix_with_single_path)

    df_omics = apply_single_compound_engagement(df_omics, args)
    metadata_df = prepare_single_compound_metadata(args, drug_id)
    drug_omics_dict = {drug_id: df_omics}

    # Audit engagement table for platform use.
    engagement_df = pd.DataFrame([{
        "Drug_ID": drug_id,
        "Compound": compound,
        "Source": SOURCE_INHOUSE,
        "Gene": r["Gene Symbol"],
        "log2_FC": float(r["log2_FC"]),
        "nSD": float(r.get("nSD", 0.0)),
        "abs_nSD": float(r.get("abs_nSD", 0.0)),
        "nSD_Background": "single_input",
        "Has_PValue": bool(r.get("has_original_log10_p", False)),
        "P_Val": float(r.get("log10_p", 0.0)),
        "Has_Adjusted_PValue": bool(r.get("has_original_log10_adjp", False)),
        "log10_adjp": float(r.get("log10_adjp", 0.0)),
        "Engagement_Rule": r.get("Engagement_Rule", ""),
        "Engaged": bool(r.get("engaged", False)),
        "Is_Curated_Target": str(r["Gene Symbol"]).strip() in set(metadata_df.iloc[0]["Target_List"]),
    } for _, r in df_omics.iterrows()])
    # Do not export the all-protein engagement table; it is large and redundant.
    obsolete_all_engagement = os.path.join(drug_out_dir, "Compound_Engagement_All_Proteins.csv")
    if os.path.exists(obsolete_all_engagement):
        try:
            os.remove(obsolete_all_engagement)
        except OSError:
            pass
    engagement_df.loc[engagement_df["Engaged"]].to_csv(
        os.path.join(drug_out_dir, "Compound_Engagement_Positive_Proteins.csv"), index=False
    )

    # Publication-facing metric set excludes VIP.
    vip_dict = {}

    kg_ctx = load_kg_context(args)
    if normalize_disease_key(args.single_disease_name) not in kg_ctx["disease_prior_lookup"]:
        raise ValueError(
            "Disease/indication was not found in native Parquet DIS-GEN "
            f"evidence_score records: {args.single_disease_name}"
        )

    original_targets = metadata_df.iloc[0]["Target_List"]
    engaged_genes = set(df_omics.loc[df_omics["engaged"], "Gene Symbol"].astype(str))
    valid_true_targets = [t for t in original_targets if t in engaged_genes]
    df_cetsa_dict = build_cetsa_dict(df_omics)

    _init_worker(
        kg_ctx["G_kg"],
        kg_ctx["node_to_idx"],
        vip_dict,
        kg_ctx["protein_degree_dict"],
        args.max_diff_nodes,
        kg_ctx["disease_prior_lookup"],
    )
    data = _process_single_drug_task((drug_id, valid_true_targets, args.single_disease_name, args.single_incubation_status, df_cetsa_dict))
    if data is None:
        raise RuntimeError("Subnetwork construction returned None. Check engagement thresholds, PPI coverage, and disease name/evidence_score coverage.")

    df_res = rank_candidates_from_graph(
        data, drug_id, compound, SOURCE_INHOUSE, valid_true_targets, df_cetsa_dict,
        tidpc_consensus_mode=args.tidpc_consensus_mode, thermal_basis=args.thermal_basis,
    )
    rank_path = os.path.join(drug_out_dir, f"{_safe_name(drug_id)}_Candidates_Rank.csv")
    drop_ablation_score_columns(df_res).to_csv(rank_path, index=False)

    # Network plot and complete subnetwork tables are always generated.
    subnetwork_prefix = os.path.join(drug_out_dir, f"{_safe_name(drug_id)}")
    export_subnetwork_tables(data, df_res, subnetwork_prefix)
    plot_prediction_network(data, df_res, os.path.join(drug_out_dir, f"{_safe_name(drug_id)}_Subnetwork.pdf"), drug_id, valid_true_targets)
    plot_candidate_p_dwpr_tidpc_scatter(
        df_res,
        os.path.join(drug_out_dir, f"{_safe_name(drug_id)}_P_vs_DWPR_TIDPC_Top10.png"),
        drug_id,
        top_k=10,
    )

    print(f"[Success] Single-compound analysis completed: {drug_out_dir}")
    return {
        "drug_id": drug_id,
        "output_dir": drug_out_dir,
        "candidates_rank": rank_path,
        "subnetwork_pdf": os.path.join(drug_out_dir, f"{_safe_name(drug_id)}_Subnetwork.pdf"),
        "subnetwork_png": os.path.join(drug_out_dir, f"{_safe_name(drug_id)}_Subnetwork.png"),
        "log2fc_matrix_with_background": fc_matrix_with_single_path,
        "log10p_matrix_with_background": p_matrix_with_single_path,
    }


def main(args):
    """Run batch or single-compound analysis with an explicit scoring basis."""
    output = Path(args.output_dir)
    output.mkdir(parents=True, exist_ok=True)
    (output / "Analysis_Parameters.json").write_text(json.dumps(vars(args), indent=2, default=str), encoding="utf-8")
    if getattr(args, "single_input_csv", None):
        return run_single_compound_analysis(args)
    return run_batch_analysis(args)


def build_parser() -> argparse.ArgumentParser:
    """Build the benchmark runner parser with the project's default settings.

    These defaults mirror the compute/export wrapper configuration supplied by
    the user.  Wrapper-only options (runner path, plot-data directory and raw
    extra arguments) live in ``scripts/run_benchmark_compute_only.py``; all
    benchmark-analysis defaults are defined here as well so direct execution
    and wrapper execution stay consistent.
    """
    parser = argparse.ArgumentParser(
        description="Run thermal-proteome/KG target-prioritization benchmark analysis."
    )

    # ==================================================================
    # Input/output paths
    # ==================================================================
    parser.add_argument("--summary_path", type=str, default="data/processed/compounds_summary.csv")
    parser.add_argument("--csv_dir", type=str, default="data/processed/test")
    parser.add_argument(
        "--kg_edges_path", type=str, default="datasets/edges.parquet",
        help="Native knowledge-graph edges Parquet (from/to/label/relation/properties).",
    )
    parser.add_argument(
        "--kg_nodes_path", type=str, default="datasets/nodes.parquet",
        help="Native knowledge-graph nodes Parquet (id/label/properties).",
    )
    parser.add_argument("--output_dir", type=str, default="results/unsupervised_analysis")
    parser.add_argument("--nodes_annotated_path", type=str, default="datasets/nodes_annotated_with_ncbi.csv")

    # ==================================================================
    # Public PISA input
    # ==================================================================
    parser.add_argument(
        "--public_pisa_processed_files",
        type=str,
        default=(
            "data/processed/elife-95595-fig1-data2-v1.xlsx;"
            "data/processed/elife-95595-fig1-data3-v1.xlsx;"
            "data/processed/elife-95595-fig1-data4-v1.xlsx"
        ),
        help=(
            "Semicolon/comma-separated processed eLife Fig.1 public PISA tables "
            "containing Compound, Curated targets, Protein, replicate log2FC and nSD columns."
        ),
    )
    parser.add_argument(
        "--public_pisa_info_path",
        type=str,
        default="data/processed/elife-95595-supp1-v1.xlsx",
        help="eLife supplement metadata table.",
    )
    parser.add_argument("--public_pisa_default_indication", type=str, default="cancer")

    # ==================================================================
    # Scope and engagement rules
    # ==================================================================
    parser.add_argument(
        "--data_source_scope",
        type=str,
        default="both",
        choices=["both", "inhouse", "public"],
    )
    parser.add_argument("--engagement_abs_log2fc_cutoff", type=float, default=0)
    parser.add_argument("--inhouse_engagement_fdr_cutoff", type=float, default=0.05)

    # ==================================================================
    # Graph, ranking and compute settings
    # ==================================================================
    parser.add_argument(
        "--ppi_default_weight", "--default_ppi_weight",
        dest="ppi_default_weight",
        type=float,
        default=0.01,
    )
    parser.add_argument(
        "--tidpc_consensus_mode",
        type=str,
        default="normalized_mean",
        choices=["borda_rank", "normalized_mean"],
    )
    parser.add_argument("--thermal_basis", choices=["adjusted", "raw"], default="adjusted",
                        help="Thermal ranking and TIDPC evidence basis; raw reproduces legacy scoring.")
    parser.add_argument("--max_diff_nodes", type=int, default=500)
    parser.add_argument("--max_workers", type=int, default=resolve_max_workers())

    # ==================================================================
    # Matrix cache
    # ==================================================================
    parser.add_argument("--matrix_cache_dir", type=str, default="data/processed/matrix_cache")
    parser.add_argument("--rebuild_matrix_cache", action="store_true", default=False)

    # ==================================================================
    # Single-compound API mode
    # ==================================================================
    parser.add_argument("--single_input_csv", type=str, default=None)
    parser.add_argument("--single_compound_name", type=str, default=None)
    parser.add_argument("--single_disease_name", type=str, default=None)
    parser.add_argument("--single_targets", type=str, default="")
    parser.add_argument("--single_incubation_status", type=str, default="lysate")
    parser.add_argument("--single_public_state", type=str, default="")

    # ==================================================================
    # Export/control settings
    # ==================================================================
    parser.add_argument(
        "--batch_plot_mode",
        type=str,
        default="all",
        choices=["benchmark", "all", "none"],
    )
    parser.add_argument("--plot_compound_rocs", action="store_true", default=True)
    parser.add_argument("--export_benchmark_candidate_tables", action="store_true", default=True)
    parser.add_argument("--export_all_candidate_tables", action="store_true", default=True)
    # Positive switch. The previous --skip_random_disease_control combined
    # action="store_true" with default=True, so it was True whether or not it
    # was passed and the control block could never run.
    parser.add_argument("--run_random_disease_control", action="store_true", default=False)
    parser.add_argument("--random_disease_samples", type=int, default=50)
    parser.add_argument("--random_disease_seed", type=int, default=42)
    # Scope control. Cost is n_compounds x n_samples subnetwork builds, so the
    # default restricts the ablation to the public PISA benchmark, which is the
    # defensible large-N set. Use 'all' to include in-house iTSA as well.
    # Ablation A: jointly delete known-target disease edges, then re-rank.
    # Separates "the graph already contained the answer" from "the neighbourhood
    # structure recovered the answer", which the topology baselines cannot do.
    parser.add_argument("--run_target_edge_ablation", action="store_true", default=False)
    parser.add_argument(
        "--target_edge_ablation_scope",
        choices=["pisa", "pisa_lysate", "pisa_cell", "inhouse", "all"],
        default="pisa",
        help="Which compounds enter Ablation A (default: pisa).",
    )
    parser.add_argument(
        "--random_disease_scope",
        choices=["pisa", "pisa_lysate", "pisa_cell", "inhouse", "all"],
        default="pisa",
        help="Which compounds enter the random-disease control (default: pisa).",
    )

    return parser


if __name__ == "__main__":
    main(build_parser().parse_args())

