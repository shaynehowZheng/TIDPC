# 迁移自论文运行器，数值行为由回归测试验证。
from __future__ import annotations
import os, re, glob
from pathlib import Path
from collections import Counter
import numpy as np
import pandas as pd
from scipy import stats
from .kg import normalize_gene_key, normalize_disease_key
SOURCE_INHOUSE = "In-house iTSA"
SOURCE_PUBLIC_LYSATE = "Public PISA lysate"
SOURCE_PUBLIC_CELL = "Public PISA cell"
SOURCE_PUBLIC = SOURCE_PUBLIC_LYSATE
PUBLIC_PISA_SOURCES = {SOURCE_PUBLIC_LYSATE, SOURCE_PUBLIC_CELL}
NULL_STRINGS = {"", "nan", "none", "null", "unknown", "na", "n/a"}
def check_dir(path):
    Path(path).mkdir(parents=True, exist_ok=True)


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

def split_targets(targets_str):
    if _is_null_like(targets_str):
        return []
    # 已知靶点通常为 A;B;C；兼容中文分号和逗号。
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

def joined_targets(targets):
    return ";".join([_norm_str(x) for x in targets if not _is_null_like(x)])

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
    # 因为稳定化和去稳定化都可能代表化合物命中。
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
    """将重复测量值格式化为 CSV 审计列。"""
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
    """对一维 P 值数组执行 Benjamini-Hochberg FDR 校正。"""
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
    """使用公开 PISA 重复 log2FC 测量计算蛋白 P 值。

    每个蛋白通常只有两次重复，普通单样本 t 检验的残差自由度仅为 1，方差估计不稳定。因此采用类似 limma 的经验贝叶斯调节单样本 t 检验：
    1. 计算重复 log2FC 的均值和样本方差。
    2. 以同一化合物内正样本方差的中位数估计先验方差。
    3. 使用固定 prior_df 将每个蛋白方差向先验收缩。
    4. 以调节后方差及 residual_df + prior_df 自由度检验均值是否偏离零。
    5. 在化合物内执行 Benjamini-Hochberg 校正。
    该近似不能替代对原始强度数据重新拟合 limma。"""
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

    # 有观测方差时使用观测值，允许零方差；先验方差使调节后的后验方差仍非零。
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
    """为公开 PISA 重复测量列提供稳定顺序。"""
    s = str(col)
    for pat in [r"Rep(\d+)_Log2FC", r"_Log2FC_Rep(\d+)$", r"Rep(\d+)"]:
        m = re.search(pat, s, flags=re.I)
        if m:
            return int(m.group(1))
    return 999

def _public_rep_cols_from_df(df):
    """返回单化合物表内保留的重复 log2FC 列。
    支持 Compound_Log2FC_Rep1 和 Rep1_Log2FC_Lysate 等既有列名。"""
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

def _public_matching_nsd_col(fc_col, df):
    """查找与重复 log2FC 列对应的 nSD 列。"""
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
    """合并公开 PISA 重复基因行并保留重复测量。

    优先选择最高 PSM 数，其次最高 mean_abundance，最后选择重复 log2FC 绝对值最大行。展示 log2_FC 仍为重复均值；nSD 背景随后按各次测量计算，不使用该均值代替。"""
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

def resolve_engagement_fc_cutoff(args):
    """返回命中筛选的绝对 log2FC 阈值，直接使用 engagement_abs_log2fc_cutoff。"""
    return float(args.engagement_abs_log2fc_cutoff)

def resolve_inhouse_fdr_cutoff(args):
    """返回内部 iTSA 命中筛选的 FDR 阈值。"""
    return float(getattr(args, "inhouse_engagement_fdr_cutoff", 0.05))

def _safe_neglog10_cutoff(p_cutoff):
    p_cutoff = float(p_cutoff)
    if not np.isfinite(p_cutoff) or p_cutoff <= 0:
        p_cutoff = 0.1
    return float(-np.log10(p_cutoff))

def _coerce_optional_numeric_column(df, col):
    """将可选列转换为数值序列，避免含糊的标量默认值。"""
    if col in df.columns:
        return pd.to_numeric(df[col], errors="coerce")
    return pd.Series(np.nan, index=df.index, dtype=float)

def _find_column_case_insensitive(df, aliases):
    """按忽略大小写、空格及下划线的别名查找列。"""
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
    """解析 eLife 图 1 公开 PISA 处理表路径。
    默认读取 data/processed 下 elife-95595-fig1-data2-v1.xlsx、data3-v1.xlsx 和 data4-v1.xlsx。"""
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
    """从 eLife 补充材料 1 读取化合物元数据。
    使用 Compound、Curated Targets、Assayed in cells、Assayed in lysates、Indications 原始列。"""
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
    """读取 eLife 处理后的 PISA 裂解液及完整细胞数据。
    使用 Rep*_Log2FC_Lysate、Rep*_nSD_Lysate、Rep*_Log2FC_Cell 和 Rep*_nSD_Cell。补充材料 1 提供已知靶点、实验基质及适应证。"""
    print("[信息] 1B. 加载 公开 PISA 图 1 处理表: 裂解液与细胞数据…")
    paths = _resolve_public_processed_table_paths(args)
    info_map, info_df, info_report = _load_public_pisa_compound_info(args)
    report_records = []
    for _, r in info_report.iterrows():
        report_records.append({"Stage": "supp1_metadata", **r.to_dict()})

    if not paths:
        print("[警告] 未找到 公开 PISA 图 1 处理表；请检查 --public_pisa_processed_files 或 data/processed 文件名。")
        return pd.DataFrame(), {}, pd.DataFrame(report_records)

    tables = []
    for path in paths:
        try:
            df = pd.read_excel(path)
            df["Public_Source_File"] = os.path.basename(path)
            tables.append(df)
            report_records.append({"Stage": "fig1_processed", "File": path, "Loaded": True, "Rows": int(len(df)), "Reason": ""})
        except Exception as exc:
            print(f"[警告] 读取 公开 PISA 处理表 失败，跳过 {path}: {exc}")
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
        raise ValueError(f"公开 PISA 处理表 缺少必要列: {missing}")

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
    print(f"       -> 已加载公开 PISA 裂解液化合物数：{n_lysate}")
    print(f"       -> 已加载公开 PISA 细胞化合物数：{n_cell}")
    print(f"       -> 公开 PISA 处理文件：{len(paths)} 个文件，行数={sum(len(x) for x in tables)}")
    return meta_df, drug_omics_dict, report_df

def normalize_inputs_before_engagement(metadata_df, drug_omics_dict, output_dir=None):
    """在 nSD 和命中计算前规范化元数据及组学表。

    所有来源加载完成后，保证每个 Drug_ID 一行元数据、每个化合物内每个 Gene Symbol 一行测量；避免在命中计算完成后才处理重复键。"""
    if metadata_df is None or metadata_df.empty:
        return pd.DataFrame(), drug_omics_dict or {}

    output_dir = output_dir or "."
    check_dir(output_dir)

    meta = metadata_df.copy()
    if "Drug_ID" not in meta.columns:
        return meta, drug_omics_dict or {}

    # 1. 合并同一 Drug_ID 的重复元数据行。
    meta_dup_mask = meta.duplicated(subset=["Drug_ID"], keep=False)
    if meta_dup_mask.any():
        audit_path = os.path.join(output_dir, "PreEngagement_Duplicate_Drug_ID_Metadata_Audit.csv")
        try:
            meta.loc[meta_dup_mask].sort_values("Drug_ID").to_csv(audit_path, index=False)
            print(f"[警告] 元数据包含重复 Drug_ID，审计已保存至：{audit_path}")
        except Exception as exc:
            print(f"[警告] 保存重复 Drug_ID 元数据审计失败：{exc}")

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
        print(f"       -> 元数据按 Drug_ID 去重：{len(metadata_df)} -> {len(meta)} 行")

    # 2. 在 nSD 和命中计算前合并重复基因行。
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
            print(f"[警告] {drug_id}: 已在 nSD 和命中计算前合并重复基因行。")
        else:
            omics[drug_id] = tmp

    if audit_rows:
        audit_df = pd.concat(audit_rows, ignore_index=True)
        audit_path = os.path.join(output_dir, "PreEngagement_Duplicate_GeneSymbol_Audit.csv")
        try:
            audit_df.to_csv(audit_path, index=False)
            print(f"       -> 重复基因审计已保存至：{audit_path}")
        except Exception as exc:
            print(f"[警告] 保存重复基因审计表失败：{exc}")

    # 使组学字典与最终元数据表一致。
    valid_ids = set(meta["Drug_ID"].astype(str))
    omics = {k: v for k, v in omics.items() if str(k) in valid_ids}
    return meta.reset_index(drop=True), omics

def deduplicate_engagement_df(engagement_df, audit_path=None):
    """保证每个 (Drug_ID, Gene) 只有一条命中记录。

    重复元数据或上游基因重复可能导致重复键。代表行依次优先：engaged=True、较大 abs_nSD、较大绝对 log2_FC、较大 P_Val、较早原始行。"""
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
        f"[警告] 命中数据包含重复 (Drug_ID, Gene) 组合："
        f"{n_dup_pairs} 个组合 / {n_dup_rows} 行，每个组合保留一条代表行。"
    )

    if audit_path:
        try:
            check_dir(os.path.dirname(audit_path))
            engagement_df.loc[dup_mask].sort_values(key_cols).to_csv(audit_path, index=False)
            print(f"          重复项审计已保存至：{audit_path}")
        except Exception as exc:
            print(f"[警告] 保存重复命中审计表失败：{exc}")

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
        基因绝对 log2_FC > cutoff and FDR < cutoff
        i.e. log10_adjp > -log10(FDR cutoff).

    对 Public PISA：
        - gene-level log2_FC 使用对应矩阵 replicate log2FC 的均值；
        - p-value / adjusted p-value 来自对应矩阵 replicate log2FC 的 moderated one-sample test；
        - replicate-level nSD 保留为审计字段，但不参与候选蛋白筛选。
    """
    print("[信息] 1C. 计算 化合物命中：内部和公开 PISA 裂解液/细胞数据统一采用 |log2FC| 与 FDR 阈值…")
    fc_cutoff = resolve_engagement_fc_cutoff(args)
    inhouse_fdr_cutoff = resolve_inhouse_fdr_cutoff(args)
    inhouse_log10adjp_cutoff = _safe_neglog10_cutoff(inhouse_fdr_cutoff)

    print(
        "       -> 内部 iTSA 与公开 PISA 统一命中规则："
        f"基因绝对 log2_FC > {fc_cutoff:.4f} 且 log10_adjp > {inhouse_log10adjp_cutoff:.4f} "
        f"(FDR < {inhouse_fdr_cutoff:g})"
    )
    print(
        "       -> 公开 PISA 说明：重复测量 nSD 列仅保留作审计，"
        "不用于候选蛋白筛选。"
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
    # nSD 背景规则：both 使用公开重复测量与内部化合物测量共同构建逐蛋白背景；public 仅使用全部公开重复测量；inhouse 仅使用内部化合物测量。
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
                        # 兼容缺少来源 nSD 的旧版公开输入。
                        nsd_val = float(z_lookup.get((drug_id, gene, str(rep_col)), 0.0))
                    pass_fc = bool(abs(float(fc_val)) > fc_cutoff)
                    rep_fc_vals.append(float(fc_val))
                    rep_nsd_vals.append(float(nsd_val))
                    rep_pass_fc.append(pass_fc)

                if len(rep_fc_vals) == 0:
                    # 兼容缺少重复测量列的旧版公开表。
                    fc_val = float(pd.to_numeric(row.get("log2_FC", 0.0), errors="coerce"))
                    nsd_val = float(z_lookup_no_rep.get((drug_id, gene), 0.0))
                    rep_fc_vals = [fc_val]
                    rep_nsd_vals = [nsd_val]
                    rep_pass_fc = [abs(fc_val) > fc_cutoff]

                mean_fc = float(np.nanmean(rep_fc_vals)) if len(rep_fc_vals) else 0.0
                mean_nsd = float(np.nanmean(rep_nsd_vals)) if len(rep_nsd_vals) else 0.0
                # 公开 PISA 与内部 iTSA 使用统一候选规则；重复测量 nSD 仅供审计，不再决定命中或候选选择。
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

        # 与旧版 data_builder 兼容：significant 字段现在代表按数据来源定义的命中。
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
