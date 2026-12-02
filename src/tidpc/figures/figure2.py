"""生成公开基准性能图 2。

读取基准目录和直接对比结果。主要指标为单化合物 ROC AUC，以保留配对结构并避免混合不同候选池大小。总体 AUC 仅作描述。原始分数可用时以平均并列排名重算，防止大量同分使拓扑方法受益。DWPR 属于 TIDPC 组成部分，放入消融分析。靶点排名百分位以每化合物最佳注释靶点为一个独立观测。直接对比统一使用校正 P < 0.01；覆盖与性能分别报告，配对推断仅使用两种流程均有定义 AUC 的化合物。原始绘图函数保留，补充工作簿不属于新架构复现范围。"""

from __future__ import annotations

import argparse

import warnings

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt

import numpy as np

import pandas as pd

import seaborn as sns

from matplotlib.colors import LinearSegmentedColormap

from matplotlib.lines import Line2D

from scipy.stats import rankdata, wilcoxon

from . import figure_palette as colors

warnings.filterwarnings("ignore", category=FutureWarning)

warnings.filterwarnings("ignore", category=RuntimeWarning)

FONT_FAMILY = ["Arial", "Liberation Sans", "DejaVu Sans", "sans-serif"]

BASE, LABEL, TICK, LEGEND, TITLE, SUPTITLE = 12, 12, 12, 12, 14, 16

DPI = 300

MAIN_DPI = 600

FONT_SCALE = 1.35

MM_TO_IN = 1.0 / 25.4

MAIN_WIDTH_MM = 183

MAIN_HEIGHT_MM = 220

M_BASE, M_LABEL, M_TICK, M_LEGEND, M_TITLE, M_ROW, M_PANEL = (
    6.2, 6.2, 5.7, 5.8, 7.0, 7.5, 8.5
)

M_SIG_Y = 0.955

M_SIG_MARKER_Y = 0.965

METHODS = [
    ("FC_Rank", "Thermal effect", "Thermal effect magnitude"),
    ("P_Rank", "Thermal p-value", "Thermal statistical evidence (-log10 p)"),
    ("HitPPI_Rank", "Hit-PPI PageRank", "Hit-PPI PageRank"),
    ("Degree_Rank", "Subnetwork degree", "Subnetwork degree"),
    ("TIDPC_Rank", "TIDPC", "Thermal-Interactome-Disease Prior Consensus (TIDPC)"),
]

REFERENCE_METHOD = "TIDPC"

RAW_SCORE = {
    "FC_Rank": ("Abs_FC", False),                      # (column, lower_is_better)
    "P_Rank": ("P_Val", False),
    "HitPPI_Rank": ("HitPPI_PageRank", False),
    "Degree_Rank": ("Degree_Normalized", False),
    "TIDPC_Rank": ("TIDPC_Score", False),
}

PALETTE = colors.METHOD_COLORS.copy()

XTICK_LABELS = {
    "Thermal effect": "Thermal\neffect",
    "Thermal p-value": "Thermal\np-value",
    "Hit-PPI PageRank": "PPI\nPageRank",
    "Subnetwork degree": "Network\ndegree",
    "TIDPC": "TIDPC",
}

C_REF = colors.PUBLISHED_WORKFLOW

C_SHARED = colors.SHARED

C_LOSS = colors.NOT_BETTER

C_GRID = "#D7DDE1"

REF_LABEL = "Combined Cell Painting + PISA"

REFERENCE_AUC_SOURCE = (
    "Cell Painting paper, Appendix S14-S17; values visually read from "
    "two-decimal labels in the original figures"
)

REFERENCE_UNDEFINED_REASON = "Reported as NA in the original Appendix figure"

REFERENCE_ONLY_REASON = (
    "Known target was not quantified or did not meet the thermal-engagement criterion"
)

TARGET_ANNOTATION_SOURCE = (
    "PISA paper Supplementary Table 1 (supp1-v1.xlsx); no manual adjustment"
)

BENCHMARK_ADJP_THRESHOLD = 0.05

H2H_ADJP_THRESHOLD = 0.01

TOPK_VALUES = [1, 2, 3, 5, 10, 15, 20, 30, 40, 50]

N_BOOT = 2000

RNG_SEED = 42

def set_theme(compact=False):
    if compact:
        base, label, tick, legend, title, suptitle, scale = (
            M_BASE, M_LABEL, M_TICK, M_LEGEND, M_TITLE, M_ROW, 1.0
        )
    else:
        base, label, tick, legend, title, suptitle, scale = (
            BASE, LABEL, TICK, LEGEND, TITLE, SUPTITLE, FONT_SCALE
        )
    rc = {
        "font.family": "sans-serif", "font.sans-serif": FONT_FAMILY,
        "font.size": base * scale, "axes.titlesize": title * scale,
        "axes.labelsize": label * scale, "xtick.labelsize": tick * scale,
        "ytick.labelsize": tick * scale, "legend.fontsize": legend * scale,
        "legend.title_fontsize": legend * scale,
        "figure.titlesize": suptitle * scale,
        "axes.linewidth": 0.7 if compact else 1.0,
        "lines.linewidth": 1.1 if compact else 2.0,
        "savefig.dpi": DPI, "savefig.facecolor": "white",
        "figure.facecolor": "white", "axes.facecolor": "white",
        "pdf.fonttype": 42, "ps.fonttype": 42, "svg.fonttype": "none",
    }
    sns.set_theme(style="ticks", context="paper", rc=rc)
    matplotlib.rcParams.update(rc)

def fmt_p(p):
    if not np.isfinite(p):
        return "n.s."
    if p < 1e-4:
        return f"p = {p:.0e}".replace("e-0", "e-")
    if p < 1e-3:
        return f"p = {p:.1e}"
    return f"p = {p:.3f}"

def star(p):
    if not np.isfinite(p):
        return "n.s."
    return "***" if p < 1e-3 else "**" if p < 1e-2 else "*" if p < 0.05 else "n.s."

def bh_adjust(p_values):
    """执行 Benjamini-Hochberg 校正，保留缺失值及顺序。"""
    p = np.asarray(p_values, dtype=float)
    out = np.full(len(p), np.nan, dtype=float)
    valid = np.flatnonzero(np.isfinite(p))
    if not len(valid):
        return out
    order = valid[np.argsort(p[valid])]
    ranked = p[order] * len(valid) / np.arange(1, len(valid) + 1)
    ranked = np.minimum.accumulate(ranked[::-1])[::-1]
    out[order] = np.minimum(ranked, 1.0)
    return out

def load_group(bench_dir: Path) -> dict:
    cand_path = bench_dir / "Benchmark_Candidates_With_Consensus_Metrics.csv"
    if not cand_path.exists():
        raise FileNotFoundError(f"缺少必需文件：{cand_path}")
    cand = pd.read_csv(cand_path)
    if "Is_True_Target" not in cand.columns:
        raise ValueError(f"{cand_path} 缺少 Is_True_Target 列")
    cand["Is_True_Target"] = (
        cand["Is_True_Target"].astype(str).str.upper()
        .isin(["1", "TRUE", "T", "YES"]).astype(int)
    )

    group = str(cand["Source"].dropna().iloc[0]) if "Source" in cand.columns \
        else bench_dir.name.replace("Benchmark_", "").replace("_", " ")

    optional = {}
    for key, name in [
        ("rank_long", "Benchmark_True_Target_Rank_Long.csv"),
        ("auc_summary", "Benchmark_AUC_Summary.csv"),
        ("mrr", "Benchmark_Hit_MRR_Summary.csv"),
        ("compound_roc", "Compound_ROC_AUC_Summary.csv"),
    ]:
        p = bench_dir / name
        optional[key] = pd.read_csv(p) if p.exists() else None

    return {"dir": bench_dir, "group": group, "cand": cand, **optional}

def recompute_ranks(cand: pd.DataFrame) -> pd.DataFrame:
    """以平均并列名次重算化合物内排名。
    大量并列时最小排名会偏向拓扑基准，平均名次使并列区间得到中性处理。"""
    out = cand.copy()
    for rank_col, _, _ in METHODS:
        raw_col, lower_better = RAW_SCORE.get(rank_col, (None, False))
        if raw_col and raw_col in out.columns:
            vals = pd.to_numeric(out[raw_col], errors="coerce")
            sign = 1.0 if lower_better else -1.0
            out[rank_col + "_avg"] = (
                out.assign(_v=sign * vals)
                .groupby("Drug_ID")["_v"]
                .rank(method="average")
            )
        elif rank_col in out.columns:
            out[rank_col + "_avg"] = pd.to_numeric(out[rank_col], errors="coerce")
    return out

def auc_from_scores(scores: np.ndarray, labels: np.ndarray) -> float:
    """计算 Mann-Whitney AUC，并列计为 0.5。"""
    labels = np.asarray(labels)
    n1 = int(labels.sum())
    n0 = int(len(labels) - n1)
    if n1 == 0 or n0 == 0:
        return np.nan
    r = rankdata(np.asarray(scores, dtype=float))
    return (r[labels == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)

def per_compound_auc(cand: pd.DataFrame, rank_suffix="_avg") -> pd.DataFrame:
    rows = []
    for drug, g in cand.groupby("Drug_ID"):
        y = g["Is_True_Target"].values
        if y.sum() == 0 or y.sum() == len(y):
            continue
        rec = {
            "Drug_ID": drug,
            "Compound": str(g["Compound"].iloc[0]) if "Compound" in g else drug,
            "N_Positive": int(y.sum()),
            "N_Candidates": int(len(g)),
        }
        for rank_col, short, _ in METHODS:
            col = rank_col + rank_suffix
            if col not in g.columns:
                continue
            rec[short] = auc_from_scores(-pd.to_numeric(g[col], errors="coerce").values, y)
        rows.append(rec)
    return pd.DataFrame(rows)

def pooled_auc(cand: pd.DataFrame, rank_suffix="_avg") -> dict:
    y = cand["Is_True_Target"].values
    out = {}
    for rank_col, short, _ in METHODS:
        col = rank_col + rank_suffix
        if col in cand.columns:
            out[short] = auc_from_scores(
                -pd.to_numeric(cand[col], errors="coerce").values, y)
    return out

def topk_recovery(cand: pd.DataFrame, ks, rank_suffix="_avg") -> pd.DataFrame:
    """计算前 K 名内恢复至少一个注释靶点的化合物比例。"""
    rows = []
    for rank_col, short, _ in METHODS:
        col = rank_col + rank_suffix
        if col not in cand.columns:
            continue
        best = (cand[cand["Is_True_Target"] == 1]
                .groupby("Drug_ID")[col].min())
        for k in ks:
            rows.append({"Method": short, "K": k,
                         "Recovery": float((best <= k).mean()),
                         "N_Compounds": int(len(best))})
    return pd.DataFrame(rows)

def bootstrap_topk_ci(cand: pd.DataFrame, ks, rank_suffix="_avg",
                      n_boot=N_BOOT, seed=RNG_SEED) -> pd.DataFrame:
    """对化合物二元召回矩阵重采样计算置信区间。
    等价于重建重采样候选表，但避免生成大量冗余行。"""
    random_state = np.random.RandomState(seed)
    rows = []
    for rank_col, short, _ in METHODS:
        col = rank_col + rank_suffix
        if col not in cand.columns:
            continue
        best_series = (cand[cand["Is_True_Target"] == 1]
                       .groupby("Drug_ID")[col].min())
        n_before = len(best_series)
        best_series = best_series.dropna()
        excluded_count = n_before - len(best_series)
        if excluded_count:
            print(f"[信息] {short}: 已排除 {excluded_count} 个化合物，其"
                  "最佳靶点排名缺失，不纳入前 K 名重采样")
        best = best_series.astype(float).values
        if not len(best):
            continue
        sample_idx = random_state.randint(0, len(best), size=(n_boot, len(best)))
        sampled = best[sample_idx]
        for k in ks:
            vals = (sampled <= k).mean(axis=1)
            rows.append({
                "Method": short,
                "K": int(k),
                "Lo": float(np.percentile(vals, 2.5)),
                "Hi": float(np.percentile(vals, 97.5)),
            })
    return pd.DataFrame(rows)

def paired_tests(auc_df: pd.DataFrame, reference=REFERENCE_METHOD) -> pd.DataFrame:
    rows = []
    ref = auc_df[reference].astype(float)
    for _, short, _ in METHODS:
        if short == reference or short not in auc_df.columns:
            continue
        other = auc_df[short].astype(float)
        ok = np.isfinite(ref) & np.isfinite(other)
        d = (ref[ok] - other[ok]).values
        n_tied = int((d == 0).sum())
        n_tested = int(len(d) - n_tied)
        p = np.nan
        if n_tested >= 3:
            try:
                _, p = wilcoxon(ref[ok], other[ok], alternative="greater")
            except ValueError:
                p = np.nan
        rows.append({
            "Method": short, "Reference": reference,
            "Median_AUC": float(np.nanmedian(other)),
            "Median_AUC_Reference": float(np.nanmedian(ref)),
            "Median_Delta": float(np.nanmedian(d)),
            "N_Compounds": int(ok.sum()), "N_Tested_Pairs": n_tested,
            "N_Tied_Excluded": n_tied,
            "N_Reference_Better": int((d > 0).sum()),
            "P_Value": p, "P_Value_Sci": f"{p:.3e}" if np.isfinite(p) else "",
        })
    out = pd.DataFrame(rows)
    out["Q_Value_BH"] = bh_adjust(out["P_Value"].values)
    out["Significance"] = out["Q_Value_BH"].map(star)
    return out

def compound_rank_percentiles(cand: pd.DataFrame) -> pd.DataFrame:
    """计算每种方法在每个化合物内的最佳注释靶点排名百分位。"""
    tt = cand[cand["Is_True_Target"] == 1].copy()
    out = {}
    for rank_col, short, _ in METHODS:
        col = rank_col + "_avg"
        if col not in tt.columns:
            continue
        pct = (pd.to_numeric(tt[col], errors="coerce")
               / pd.to_numeric(tt["Total_Candidates"], errors="coerce") * 100)
        pct = pct.replace([np.inf, -np.inf], np.nan)
        out[short] = pct.groupby(tt["Drug_ID"]).min()
    return pd.DataFrame(out)

def paired_rank_tests(rank_pct: pd.DataFrame,
                      reference=REFERENCE_METHOD) -> pd.DataFrame:
    """配对检验 TIDPC 是否改善注释靶点排名。"""
    rows = []
    ref = rank_pct[reference].astype(float)
    for _, short, _ in METHODS:
        if short == reference or short not in rank_pct.columns:
            continue
        other = rank_pct[short].astype(float)
        ok = np.isfinite(ref) & np.isfinite(other)
        d = (other[ok] - ref[ok]).values
        n_tied = int((d == 0).sum())
        n_tested = int(len(d) - n_tied)
        p = np.nan
        if n_tested >= 3:
            try:
                _, p = wilcoxon(ref[ok], other[ok], alternative="less")
            except ValueError:
                p = np.nan
        rows.append({
            "Method": short,
            "Reference": reference,
            "Median_Rank_Percentile": float(np.nanmedian(other)),
            "Median_Rank_Percentile_Reference": float(np.nanmedian(ref)),
            "Median_Improvement": float(np.nanmedian(d)),
            "N_Compounds": int(ok.sum()),
            "N_Tested_Pairs": n_tested,
            "N_Tied_Excluded": n_tied,
            "N_Reference_Better": int((d > 0).sum()),
            "P_Value": p,
            "P_Value_Sci": f"{p:.3e}" if np.isfinite(p) else "",
        })
    out = pd.DataFrame(rows)
    out["Q_Value_BH"] = bh_adjust(out["P_Value"].values)
    out["Significance"] = out["Q_Value_BH"].map(star)
    return out

def paired_head_to_head(ours, theirs) -> dict:
    ours = np.asarray(ours, dtype=float)
    theirs = np.asarray(theirs, dtype=float)
    d = ours - theirs
    n_tied = int((d == 0).sum())
    n_tested = int(len(d) - n_tied)
    p = np.nan
    test_method = "not tested"
    if n_tested >= 3:
        try:
            test_method = "exact" if n_tied == 0 and n_tested <= 50 else "auto"
            _, p = wilcoxon(
                ours, theirs, alternative="greater", method=test_method)
        except ValueError:
            p = np.nan
    return {
        "N": int(len(d)),
        "N_Tested": n_tested,
        "N_Tied": n_tied,
        "N_TIDPC_Higher": int((d > 0).sum()),
        "N_Reference_Higher": int((d < 0).sum()),
        "Median_Reference": float(np.median(theirs)),
        "Median_TIDPC": float(np.median(ours)),
        "Median_Delta": float(np.median(d)),
        "P_Value": p,
        "Wilcoxon_Method": test_method,
    }

def load_head_to_head(comparison_dir: Path) -> dict:
    audit_path = comparison_dir / "AUC_Comparison_Match_Audit.csv"
    if not audit_path.exists():
        raise FileNotFoundError(f"缺少必需文件：{audit_path}")
    audit = pd.read_csv(audit_path)
    required = {
        "Compound_Reference", "CellPainting_AUC", "Compound_Key", "Drug_ID",
        "Compound_Our",
    }
    missing = required - set(audit.columns)
    if missing:
        raise ValueError(f"直接对比审计缺少 {sorted(missing)}")
    return {"audit": audit}

def compute_tidpc_auc_at_threshold(
        candidates: pd.DataFrame,
        adjp_threshold=H2H_ADJP_THRESHOLD) -> pd.DataFrame:
    """在匹配的严格程度下为每个化合物计算 TIDPC AUC。"""
    need = {"Drug_ID", "Compound", "Is_True_Target", "log10_adjp"}
    missing = need - set(candidates.columns)
    if missing:
        raise ValueError(f"直接对比候选表缺少 {sorted(missing)}")
    rank_col = "TIDPC_Rank_avg" if "TIDPC_Rank_avg" in candidates.columns \
        else "TIDPC_Rank"
    if rank_col not in candidates.columns:
        raise ValueError("直接对比候选表缺少 TIDPC 排名列")

    cut = -np.log10(adjp_threshold)
    rows = []
    for drug_id, full in candidates.groupby("Drug_ID", sort=False):
        keep = full[
            pd.to_numeric(full["log10_adjp"], errors="coerce") >= cut
        ].copy()
        ranks = pd.to_numeric(keep[rank_col], errors="coerce")
        keep = keep[ranks.notna()].copy()
        ranks = pd.to_numeric(keep[rank_col], errors="coerce")
        y = pd.to_numeric(
            keep["Is_True_Target"], errors="coerce").fillna(0).astype(int)
        n_pos = int(y.sum())
        n_neg = int(len(y) - n_pos)
        auc = np.nan
        reason = ""
        if len(keep) == 0:
            reason = f"No candidates retained at adjusted P < {adjp_threshold:g}"
        elif n_pos == 0:
            reason = (
                f"No annotated target retained at adjusted P < {adjp_threshold:g}")
        elif n_neg == 0:
            reason = (
                f"No negative candidate retained at adjusted P < {adjp_threshold:g}")
        else:
            auc = auc_from_scores(-ranks.values, y.values)
        rows.append({
            "Drug_ID": drug_id,
            "Compound_TIDPC": str(full["Compound"].dropna().iloc[0])
            if full["Compound"].notna().any() else str(drug_id),
            "TIDPC_N_Candidates": int(len(keep)),
            "TIDPC_N_Positive": n_pos,
            "TIDPC_N_Negative": n_neg,
            "TIDPC_AUC_AdjustedP_LT_0.01": auc,
            "TIDPC_Undefined_Reason": reason,
        })
    return pd.DataFrame(rows)

def _auc_summary_row(cohort, workflow, values):
    values = pd.Series(values, dtype=float).dropna()
    return {
        "Summary_Type": "AUC distribution",
        "Cohort": cohort,
        "Workflow": workflow,
        "N_Compounds": int(len(values)),
        "Median_AUC": float(values.median()),
        "Q1_AUC": float(values.quantile(0.25)),
        "Q3_AUC": float(values.quantile(0.75)),
        "Min_AUC": float(values.min()),
        "Max_AUC": float(values.max()),
        "TIDPC_Adjusted_P_Threshold": H2H_ADJP_THRESHOLD,
    }

def build_head_to_head_analysis(
        head: dict, candidates: pd.DataFrame,
        adjp_threshold=H2H_ADJP_THRESHOLD) -> dict:
    """按同一定义生成覆盖、描述性 AUC 和配对比较数据。"""
    audit = head["audit"].copy()
    scope = audit.copy()
    scope = scope.drop_duplicates(subset=["Compound_Key"], keep="first")
    tidpc = compute_tidpc_auc_at_threshold(candidates, adjp_threshold)
    tidpc_auc_col = "TIDPC_AUC_AdjustedP_LT_0.01"
    scope = scope.merge(tidpc, on="Drug_ID", how="left", validate="m:1")

    ref_auc_raw = pd.to_numeric(scope["CellPainting_AUC"], errors="coerce")
    ref_reported = scope["Compound_Reference"].notna()
    ref_defined = ref_reported & ref_auc_raw.gt(0)
    scope["Reference_AUC"] = ref_auc_raw.where(ref_defined, np.nan)
    scope["Reference_AUC_Defined"] = ref_defined
    scope[tidpc_auc_col] = pd.to_numeric(scope[tidpc_auc_col], errors="coerce")
    tidpc_defined = scope[tidpc_auc_col].notna()
    scope["TIDPC_AUC_Defined"] = tidpc_defined
    scope["Compound"] = (
        scope["Compound_Reference"].combine_first(scope["Compound_Our"])
        .combine_first(scope["Compound_TIDPC"])
    )
    scope["Reference_Status"] = np.select(
        [ref_defined, ref_reported],
        ["Defined", "Reported as NA in source"],
        default="No published AUC",
    )
    scope["TIDPC_Status"] = np.where(
        tidpc_defined, "Defined",
        scope["TIDPC_Undefined_Reason"].fillna(REFERENCE_ONLY_REASON),
    )
    scope["Coverage_Category"] = np.select(
        [tidpc_defined & ~ref_defined,
         tidpc_defined & ref_defined,
         ~tidpc_defined & ref_defined],
        ["TIDPC only", "Both defined", "Published workflow only"],
        default="Neither defined",
    )
    scope["Reference_AUC_Source"] = REFERENCE_AUC_SOURCE
    scope = scope[[
        "Compound", "Compound_Key", "Drug_ID", "Reference_AUC",
        "Reference_AUC_Defined", tidpc_auc_col, "TIDPC_AUC_Defined",
        "Coverage_Category", "Reference_Status", "TIDPC_Status",
        "TIDPC_N_Candidates", "TIDPC_N_Positive", "TIDPC_N_Negative",
        "Reference_AUC_Source",
    ]].copy()
    category_order = [
        "TIDPC only", "Both defined", "Published workflow only",
        "Neither defined",
    ]
    scope["Coverage_Category"] = pd.Categorical(
        scope["Coverage_Category"], category_order, ordered=True)
    scope = scope.sort_values(
        ["Coverage_Category", "Compound"]).reset_index(drop=True)
    scope["Coverage_Category"] = scope["Coverage_Category"].astype(str)

    both = scope[
        scope["Reference_AUC_Defined"] & scope["TIDPC_AUC_Defined"]
    ].copy()
    paired = both[[
        "Drug_ID", "Compound", "Reference_AUC", tidpc_auc_col,
        "TIDPC_N_Candidates", "TIDPC_N_Positive", "TIDPC_N_Negative",
    ]].copy()
    paired["Delta_AUC_TIDPC_minus_Published"] = (
        paired[tidpc_auc_col] - paired["Reference_AUC"])
    paired = paired.sort_values(
        "Delta_AUC_TIDPC_minus_Published", ascending=False).reset_index(drop=True)
    stat = paired_head_to_head(
        paired[tidpc_auc_col], paired["Reference_AUC"])

    coverage_counts = {
        category: int((scope["Coverage_Category"] == category).sum())
        for category in category_order
    }
    summary_rows = [{
        "Summary_Type": "Coverage",
        "Cohort": category,
        "Workflow": "",
        "N_Compounds": coverage_counts[category],
        "Median_AUC": np.nan,
        "Q1_AUC": np.nan,
        "Q3_AUC": np.nan,
        "Min_AUC": np.nan,
        "Max_AUC": np.nan,
        "TIDPC_Adjusted_P_Threshold": adjp_threshold,
    } for category in category_order]
    tidpc_all = scope.loc[scope["TIDPC_AUC_Defined"], tidpc_auc_col]
    ref_all = scope.loc[scope["Reference_AUC_Defined"], "Reference_AUC"]
    summary_rows.extend([
        _auc_summary_row("All evaluable", "TIDPC", tidpc_all),
        _auc_summary_row("All evaluable", REF_LABEL, ref_all),
        _auc_summary_row("Both defined", "TIDPC", paired[tidpc_auc_col]),
        _auc_summary_row("Both defined", REF_LABEL, paired["Reference_AUC"]),
        _auc_summary_row(
            "Workflow only", "TIDPC",
            scope.loc[scope["Coverage_Category"] == "TIDPC only", tidpc_auc_col]),
        _auc_summary_row(
            "Workflow only", REF_LABEL,
            scope.loc[scope["Coverage_Category"] == "Published workflow only",
                      "Reference_AUC"]),
    ])
    summary_rows.append({
        "Summary_Type": "Paired inference",
        "Cohort": "Both defined",
        "Workflow": f"TIDPC vs {REF_LABEL}",
        "N_Compounds": stat["N"],
        "N_Tested": stat["N_Tested"],
        "N_Tied": stat["N_Tied"],
        "N_TIDPC_Higher": stat["N_TIDPC_Higher"],
        "N_Published_Higher": stat["N_Reference_Higher"],
        "Median_AUC": np.nan,
        "Q1_AUC": np.nan,
        "Q3_AUC": np.nan,
        "Min_AUC": np.nan,
        "Max_AUC": np.nan,
        "Median_Delta": stat["Median_Delta"],
        "P_Value": stat["P_Value"],
        "Significance": star(stat["P_Value"]),
        "Test": "One-sided paired Wilcoxon signed-rank test",
        "Wilcoxon_Method": stat["Wilcoxon_Method"],
        "TIDPC_Adjusted_P_Threshold": adjp_threshold,
    })
    return {
        "scope": scope,
        "paired": paired,
        "stat": stat,
        "summary": pd.DataFrame(summary_rows),
        "coverage_counts": coverage_counts,
        "tidpc_all": tidpc_all.astype(float).values,
        "reference_all": ref_all.astype(float).values,
        "threshold": adjp_threshold,
    }

def panel_topk(ax, topk_df, topk_ci, title):
    for _, short, _ in METHODS:
        sub = topk_df[topk_df["Method"] == short].sort_values("K")
        if sub.empty:
            continue
        c = PALETTE[short]
        ax.plot(sub["K"], sub["Recovery"] * 100, "-o", color=c, markersize=2.8,
                markeredgecolor="white", markeredgewidth=0.45, label=short,
                linewidth=1.45 if short == REFERENCE_METHOD else 1.0,
                zorder=6 if short == REFERENCE_METHOD else 4)
        if topk_ci is not None:
            ci = topk_ci[topk_ci["Method"] == short].sort_values("K")
            if not ci.empty:
                ax.fill_between(ci["K"], ci["Lo"] * 100, ci["Hi"] * 100,
                                color=c, alpha=0.13, linewidth=0, zorder=2)
    ax.set_xscale("log")
    ax.set_xticks([1, 2, 5, 10, 20, 50])
    ax.get_xaxis().set_major_formatter(matplotlib.ticker.ScalarFormatter())
    ax.set_xlabel("Top K candidates inspected")
    ax.set_ylabel("Compounds with ≥1 target (%)")
    ax.set_title(title, fontweight="bold", fontsize=M_TITLE, pad=4)
    ax.set_ylim(0, 102)
    ax.set_yticks([0, 25, 50, 75, 100])
    ax.grid(alpha=0.42, linestyle=":", color=C_GRID, linewidth=0.55)
    ax.set_axisbelow(True)

def panel_auc(ax, auc_df, tests, title):
    shorts = [s for _, s, _ in METHODS if s in auc_df.columns]
    data = [auc_df[s].dropna().astype(float).values for s in shorts]
    pos = np.arange(len(shorts))
    bp = ax.boxplot(data, positions=pos, widths=0.56, patch_artist=True,
                    showfliers=False,
                    medianprops=dict(color="#20262B", linewidth=1.25,
                                     zorder=8))
    for box, s in zip(bp["boxes"], shorts):
        box.set_facecolor(PALETTE[s])
        box.set_alpha(0.34)
        box.set_edgecolor(PALETTE[s])
        box.set_linewidth(0.8)
    for w in bp["whiskers"] + bp["caps"]:
        w.set_color("#747D83")
        w.set_linewidth(0.7)
        w.set_zorder(7)
    random_state = np.random.RandomState(RNG_SEED)
    for i, (s, vals) in enumerate(zip(shorts, data)):
        jitter = (random_state.random_sample(len(vals)) - 0.5) * 0.32
        ax.scatter(np.full(len(vals), i) + jitter, vals, s=8.5,
                   color=PALETTE[s], alpha=0.55, edgecolor="white",
                   linewidth=0.25, zorder=4)
    ax.set_xticks(pos)
    ax.set_xticklabels([XTICK_LABELS[s] for s in shorts])
    ax.set_ylabel("Per-compound ROC AUC")
    ax.set_title(title, fontweight="bold", fontsize=M_TITLE, pad=4)
    ax.grid(axis="y", alpha=0.42, linestyle=":", color=C_GRID, linewidth=0.55)
    ax.set_axisbelow(True)
    ax.axhline(0.5, color="#9EA6AC", linewidth=0.65,
               linestyle="--", zorder=0)
    ax.set_ylim(-0.02, 1.17)
    ax.set_yticks([0, 0.2, 0.4, 0.6, 0.8, 1.0])
    if tests is not None and not tests.empty:
        ref_i = shorts.index(REFERENCE_METHOD)
        for i, s in enumerate(shorts):
            if s == REFERENCE_METHOD:
                continue
            row = tests[tests["Method"] == s]
            if row.empty:
                continue
            ax.annotate(row.iloc[0]["Significance"],
                        xy=(i, M_SIG_Y), xycoords=ax.get_xaxis_transform(),
                        ha="center", va="center",
                        fontsize=M_LABEL * 0.92, fontweight="bold")
        ax.plot([ref_i], [M_SIG_MARKER_Y], marker="d", color="#20262B",
                markersize=3.5, transform=ax.get_xaxis_transform(),
                clip_on=False)

def panel_rankpct(ax, rank_pct, tests, title):
    shorts = [s for _, s, _ in METHODS if s in rank_pct.columns]
    data = [np.clip(rank_pct[s].dropna().astype(float).values, 0.05, None)
            for s in shorts]
    pos = np.arange(len(shorts))
    random_state = np.random.RandomState(RNG_SEED)
    for i, (s, vals) in enumerate(zip(shorts, data)):
        parts = ax.violinplot([np.log10(vals)], positions=[i], widths=0.66,
                              showextrema=False, showmedians=False)
        for body in parts["bodies"]:
            body.set_facecolor(PALETTE[s])
            body.set_alpha(0.30)
            body.set_edgecolor(PALETTE[s])
            body.set_linewidth(0.8)
        jitter = (random_state.random_sample(len(vals)) - 0.5) * 0.24
        ax.scatter(np.full(len(vals), i) + jitter, np.log10(vals), s=7.0,
                   color=PALETTE[s], alpha=0.45, edgecolor="white",
                   linewidth=0.25, zorder=4)
        med = float(np.median(vals))
        ax.plot([i - 0.28, i + 0.28], [np.log10(med)] * 2, "-",
                color="#20262B", linewidth=1.2, zorder=6)
        ax.annotate(f"{med:.2f}%", xy=(i, np.log10(med)), xytext=(0, 4),
                    textcoords="offset points", ha="center",
                    fontsize=M_LABEL * 0.68, fontweight="bold", zorder=8)
    ax.set_xticks(pos)
    ax.set_xticklabels([XTICK_LABELS[s] for s in shorts])
    ticks = [0.1, 1, 10, 100]
    ax.set_yticks(np.log10(ticks))
    ax.set_yticklabels([f"{t:g}" for t in ticks])
    ax.set_ylim(np.log10(0.045), np.log10(180))
    ax.set_ylabel("Best target rank percentile (%)\nlower is better")
    ax.set_title(title, fontweight="bold", fontsize=M_TITLE, pad=4)
    ax.grid(axis="y", alpha=0.42, linestyle=":", color=C_GRID, linewidth=0.55)
    ax.set_axisbelow(True)
    if tests is not None and not tests.empty:
        ref_i = shorts.index(REFERENCE_METHOD)
        for i, s in enumerate(shorts):
            if s == REFERENCE_METHOD:
                continue
            row = tests[tests["Method"] == s]
            if row.empty:
                continue
            ax.annotate(row.iloc[0]["Significance"],
                        xy=(i, M_SIG_Y), xycoords=ax.get_xaxis_transform(),
                        ha="center", va="center",
                        fontsize=M_LABEL * 0.92, fontweight="bold")
        ax.plot([ref_i], [M_SIG_MARKER_Y], marker="d", color="#20262B",
                markersize=3.5, transform=ax.get_xaxis_transform(),
                clip_on=False)

def panel_h2h_coverage(ax, head):
    """展示两种方法具有有效 AUC 的覆盖情况，不填补缺失值。"""
    ax.set_axis_off()
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    categories = ["TIDPC only", "Both defined", "Published workflow only"]
    labels = ["TIDPC\nonly", "Both", "Published\nonly"]
    counts = [head["coverage_counts"][category] for category in categories]
    colors = [PALETTE[REFERENCE_METHOD], C_SHARED, C_REF]
    xs = np.array([0.31, 0.59, 0.87])
    base = 0.39
    heights = 0.38 * np.asarray(counts, dtype=float) / max(counts)

    ax.text(0.54, 0.94,
            f"Defined AUCs: TIDPC {len(head['tidpc_all'])}  |  "
            f"published {len(head['reference_all'])}",
            ha="center", va="center", fontsize=M_LABEL * 0.78,
            color="#3F484E", transform=ax.transAxes)
    ax.text(0.54, 0.88, "Matched stringency: adjusted P < 0.01",
            ha="center", va="center", fontsize=M_LABEL * 0.69,
            color="#69737A", transform=ax.transAxes)
    for x, value, height, label, color in zip(
            xs, counts, heights, labels, colors):
        ax.bar(x, height, width=0.17, bottom=base, color=color,
               edgecolor="white", linewidth=0.55, zorder=2)
        ax.text(x, base + height + 0.025, str(value), ha="center", va="bottom",
                fontsize=M_LABEL * 0.95, fontweight="bold", color="#273036")
        ax.text(x, 0.31, label, ha="center", va="top",
                fontsize=M_LABEL * 0.76, color="#30383D")

    matrix_y = [0.16, 0.075]
    memberships = [(True, False), (True, True), (False, True)]
    active_colors = [PALETTE[REFERENCE_METHOD], C_REF]
    ax.text(0.03, matrix_y[0], "TIDPC", ha="left", va="center",
            fontsize=M_LABEL * 0.72, color="#3F484E")
    ax.text(0.03, matrix_y[1], "Published", ha="left", va="center",
            fontsize=M_LABEL * 0.72, color="#3F484E")
    for x, membership in zip(xs, memberships):
        if all(membership):
            ax.plot([x, x], matrix_y, color=C_SHARED, linewidth=1.0, zorder=2)
        for y, active, active_color in zip(matrix_y, membership, active_colors):
            ax.scatter(x, y, s=23, color=active_color if active else "#DDE2E5",
                       edgecolor="white", linewidth=0.35, zorder=3)
    neither = head["coverage_counts"]["Neither defined"]
    ax.text(0.98, 0.005, f"Neither defined: {neither}", ha="right", va="bottom",
            fontsize=M_LABEL * 0.66, color="#7A848A")
    ax.set_title("Available benchmark-result coverage", fontweight="bold",
                 fontsize=M_TITLE, pad=4)

def panel_h2h_auc_overview(ax, head):
    """展示各流程可评估化合物集合的描述性 AUC 分布。"""
    data = [head["tidpc_all"], head["reference_all"]]
    positions = [0, 1]
    colors = [PALETTE[REFERENCE_METHOD], C_REF]
    bp = ax.boxplot(
        data, positions=positions, widths=0.52, patch_artist=True,
        showfliers=False,
        medianprops=dict(color="#20262B", linewidth=1.25, zorder=9),
        whiskerprops=dict(color="#747D83", linewidth=0.7, zorder=7),
        capprops=dict(color="#747D83", linewidth=0.7, zorder=7),
    )
    for box, color in zip(bp["boxes"], colors):
        box.set_facecolor(color)
        box.set_edgecolor(color)
        box.set_alpha(0.28)
        box.set_linewidth(0.8)

    random_state = np.random.RandomState(RNG_SEED)
    for x, values, color in zip(positions, data, colors):
        jitter = (random_state.random_sample(len(values)) - 0.5) * 0.34
        ax.scatter(np.full(len(values), x) + jitter, values, s=9,
                   color=color, alpha=0.62, edgecolor="white",
                   linewidth=0.25, zorder=5)
    ax.set_xticks(positions)
    ax.set_xticklabels([
        f"TIDPC\n(n={len(data[0])})",
        f"Published\n(n={len(data[1])})",
    ])
    ax.set_ylim(-0.02, 1.08)
    ax.set_yticks([0, 0.5, 1.0])
    ax.set_ylabel("Per-compound ROC AUC")
    ax.set_title("All evaluable compounds", fontweight="bold",
                 fontsize=M_TITLE, pad=4)
    ax.text(0.03, 0.035, "Descriptive only; compound sets differ",
            ha="left", va="bottom", transform=ax.transAxes,
            fontsize=M_LABEL * 0.64, color="#69737A")
    ax.grid(axis="y", alpha=0.42, linestyle=":", color=C_GRID, linewidth=0.55)
    ax.set_axisbelow(True)

def panel_h2h_delta(ax, head):
    """计算两种流程均可评估化合物的配对 AUC 差值。"""
    delta = head["paired"]["Delta_AUC_TIDPC_minus_Published"].astype(float).values
    bp = ax.boxplot(
        [delta], positions=[0], vert=False, widths=0.34, patch_artist=True,
        showfliers=False,
        medianprops=dict(color="#20262B", linewidth=1.25, zorder=9),
        whiskerprops=dict(color="#747D83", linewidth=0.7, zorder=7),
        capprops=dict(color="#747D83", linewidth=0.7, zorder=7),
    )
    bp["boxes"][0].set_facecolor(C_SHARED)
    bp["boxes"][0].set_edgecolor(C_SHARED)
    bp["boxes"][0].set_alpha(0.28)
    bp["boxes"][0].set_linewidth(0.8)

    random_state = np.random.RandomState(RNG_SEED + 1)
    jitter = (random_state.random_sample(len(delta)) - 0.5) * 0.20
    colors = np.where(delta > 0, PALETTE[REFERENCE_METHOD], C_LOSS)
    ax.scatter(delta, jitter, s=11, c=colors, alpha=0.76,
               edgecolor="white", linewidth=0.28, zorder=5)
    ax.axvline(0, color="#343B40", linewidth=0.8, zorder=2)
    ax.set_xlim(-0.26, 0.92)
    ax.set_xticks([-0.2, 0, 0.4, 0.8])
    ax.set_ylim(-0.38, 0.38)
    ax.set_yticks([])
    ax.set_xlabel("AUC difference (TIDPC − published workflow)")
    ax.set_title(f"Shared compounds (n={len(delta)})", fontweight="bold",
                 fontsize=M_TITLE, pad=4)
    stat = head["stat"]
    ax.text(0.98, 0.94,
            f"{stat['N_TIDPC_Higher']}/{stat['N']} favor TIDPC\n"
            f"median Δ = {stat['Median_Delta']:.3f}\n"
            f"{star(stat['P_Value'])}  {fmt_p(stat['P_Value'])}",
            ha="right", va="top", transform=ax.transAxes,
            fontsize=M_LABEL * 0.68, color="#30383D")
    ax.grid(axis="x", alpha=0.42, linestyle=":", color=C_GRID, linewidth=0.55)
    ax.set_axisbelow(True)

def label_panel(ax, letter):
    ax.text(-0.18, 1.015, letter, transform=ax.transAxes, ha="left", va="bottom",
            fontsize=M_PANEL, fontweight="bold", clip_on=False)

def _save_main_figure(fig, out_dir):
    stem = out_dir / "Fig2_benchmark_performance"
    fig.savefig(stem.with_suffix(".png"), dpi=MAIN_DPI, facecolor="white")
    fig.savefig(stem.with_suffix(".svg"), facecolor="white")

def make_main_figure(groups, head, out_dir):
    if len(groups) != 2:
        raise ValueError("整合图 2 需要恰好两个公开 PISA 数据集")
    set_theme(compact=True)
    fig = plt.figure(figsize=(MAIN_WIDTH_MM * MM_TO_IN,
                              MAIN_HEIGHT_MM * MM_TO_IN))
    gs = fig.add_gridspec(
        3, 3, height_ratios=[1.0, 1.0, 0.88],
        hspace=0.34, wspace=0.42,
        left=0.085, right=0.985, top=0.895, bottom=0.065,
    )

    row_axes = []
    all_axes = []
    for i, g in enumerate(groups):
        axes = [fig.add_subplot(gs[i, j]) for j in range(3)]
        panel_topk(axes[0], g["topk"], g["topk_ci"], "Top-K recovery")
        panel_auc(axes[1], g["auc_df"], g["tests"],
                  "Per-compound discrimination")
        panel_rankpct(axes[2], g["rank_pct"], g["rank_tests"],
                      "Where annotated targets land")
        row_axes.append(axes)
        all_axes.extend(axes)

    ax_g = fig.add_subplot(gs[2, 0])
    h_grid = gs[2, 1:3].subgridspec(
        1, 2, width_ratios=[0.86, 1.28], wspace=0.43)
    ax_h_auc = fig.add_subplot(h_grid[0, 0])
    ax_h_delta = fig.add_subplot(h_grid[0, 1])
    head_axes = [ax_g, ax_h_auc, ax_h_delta]
    panel_h2h_coverage(ax_g, head)
    panel_h2h_auc_overview(ax_h_auc, head)
    panel_h2h_delta(ax_h_delta, head)
    row_axes.append(head_axes)
    all_axes.extend(head_axes)

    handles = [
        Line2D([0], [0], color=PALETTE[short], marker="o", markersize=3.2,
               linewidth=1.25, markeredgecolor="white", markeredgewidth=0.35,
               label=short)
        for _, short, _ in METHODS
    ]
    fig.legend(handles=handles, loc="upper center", ncol=len(handles),
               bbox_to_anchor=(0.535, 0.982), frameon=False,
               handlelength=1.7, columnspacing=1.25, handletextpad=0.42,
               fontsize=M_LEGEND)
    fig.text(0.535, 0.947,
             "Asterisks denote BH-adjusted one-sided paired Wilcoxon tests "
             "against TIDPC",
             ha="center", va="center", fontsize=M_LEGEND * 0.82,
             color="#59636A")

    fig.canvas.draw()
    for i, g in enumerate(groups):
        boxes = [ax.get_position() for ax in row_axes[i]]
        x_mid = (min(b.x0 for b in boxes) + max(b.x1 for b in boxes)) / 2
        y_top = max(b.y1 for b in boxes)
        n_cpd = g["auc_df"].shape[0]
        n_tgt = int(g["cand"]["Is_True_Target"].sum())
        fig.text(x_mid, y_top + 0.019,
                 f"{g['group']}  |  {n_cpd} compounds, {n_tgt} annotated targets",
                 ha="center", va="bottom", fontweight="bold", fontsize=M_ROW)
    boxes = [ax.get_position() for ax in head_axes]
    fig.text((min(b.x0 for b in boxes) + max(b.x1 for b in boxes)) / 2,
             max(b.y1 for b in boxes) + 0.019,
             "Head-to-head with the published Cell Painting + PISA workflow",
             ha="center", va="bottom", fontweight="bold", fontsize=M_ROW)

    labeled_axes = all_axes[:6] + [ax_g, ax_h_auc]
    for letter, ax in zip("abcdefgh", labeled_axes):
        label_panel(ax, letter)
    for ax in all_axes:
        if ax.axison:
            ax.tick_params(width=0.7, length=2.5, pad=1.8)
    sns.despine(fig=fig, offset=2)
    _save_main_figure(fig, out_dir)
    plt.close(fig)

def make_supp_heatmap(groups, out_dir):
    set_theme(compact=True)
    cmap = LinearSegmentedColormap.from_list(
        "rank_percentile",
        colors.RANK_HEATMAP,
    )
    fig, axes = plt.subplots(
        1, len(groups),
        figsize=(183 * MM_TO_IN, 185 * MM_TO_IN),
        gridspec_kw=dict(left=0.19, right=0.90, top=0.925, bottom=0.09,
                         wspace=0.42),
        squeeze=False,
    )
    cbar_ax = fig.add_axes([0.925, 0.20, 0.015, 0.60])
    for i, (ax, g) in enumerate(zip(axes[0], groups)):
        cand = g["cand"]
        tt = cand[cand["Is_True_Target"] == 1]
        mat = {}
        for rank_col, short, _ in METHODS:
            col = rank_col + "_avg"
            if col not in tt.columns:
                continue
            pct = (pd.to_numeric(tt[col], errors="coerce")
                   / pd.to_numeric(tt["Total_Candidates"], errors="coerce") * 100)
            mat[short] = pct.groupby(tt["Compound"]).min()
        m = pd.DataFrame(mat)
        m = m.loc[m[REFERENCE_METHOD].sort_values().index]
        sns.heatmap(
            m.clip(upper=10), ax=ax, cmap=cmap, vmin=0, vmax=10,
            cbar=(i == len(groups) - 1), cbar_ax=cbar_ax if i == len(groups) - 1 else None,
            cbar_kws={"label": "Best annotated-target rank percentile (%)"},
            linewidths=0.22, linecolor="white",
        )
        ax.set_title(g["group"], fontweight="bold", fontsize=7.2, pad=5)
        ax.set_ylabel("")
        ax.set_xlabel("")
        ax.set_xticklabels([XTICK_LABELS.get(x.get_text(), x.get_text())
                            for x in ax.get_xticklabels()], rotation=0)
        for tick, method in zip(ax.get_xticklabels(), m.columns):
            tick.set_color(PALETTE[method])
        ax.tick_params(axis="y", labelsize=5.0, length=0)
        ax.tick_params(axis="x", labelsize=5.2, length=0)
        ax.text(-0.24, 1.01, chr(ord("a") + i), transform=ax.transAxes,
                fontsize=8.5, fontweight="bold", va="bottom")
    cbar_ax.tick_params(labelsize=5.2, width=0.6, length=2)
    cbar_ax.yaxis.label.set_size(5.8)
    for ext in ("png", "svg"):
        fig.savefig(out_dir / f"FigS1_rank_percentile_heatmap.{ext}",
                    dpi=MAIN_DPI if ext == "png" else None, facecolor="white")
    plt.close(fig)

def make_supp_auc_scatter(groups, out_dir):
    """逐基准面板展示单化合物 AUC 与 TIDPC 的比较。"""
    set_theme(compact=True)
    baselines = [s for _, s, _ in METHODS if s != REFERENCE_METHOD]
    n_rows, n_cols = len(groups), len(baselines)
    fig, axes = plt.subplots(
        n_rows, n_cols, figsize=(183 * MM_TO_IN, 108 * MM_TO_IN),
        gridspec_kw=dict(left=0.075, right=0.985, top=0.91, bottom=0.12,
                         hspace=0.38, wspace=0.32), squeeze=False)
    for i, g in enumerate(groups):
        df = g["auc_df"]
        for j, s in enumerate(baselines):
            ax = axes[i][j]
            if s not in df.columns:
                ax.axis("off")
                continue
            x = df[s].astype(float).values
            y = df[REFERENCE_METHOD].astype(float).values
            ax.plot([0, 1], [0, 1], "-", color="#ADB5BD", linewidth=0.65)
            better = y > x
            ax.scatter(x[better], y[better], s=9, color=PALETTE[REFERENCE_METHOD],
                       alpha=0.68, edgecolor="white", linewidth=0.3, zorder=4)
            ax.scatter(x[~better], y[~better], s=10, color=C_LOSS,
                       alpha=0.88, edgecolor="white", linewidth=0.3, zorder=5)
            row = g["tests"][g["tests"]["Method"] == s]
            cap = ""
            if not row.empty:
                r = row.iloc[0]
                cap = (f"BH q={r['Q_Value_BH']:.2g}\n"
                       f"{int(r['N_Reference_Better'])}/{int(r['N_Tested_Pairs'])}"
                       f" pairs favor TIDPC")
            ax.annotate(cap, xy=(0.03, 0.97), xycoords="axes fraction",
                        ha="left", va="top", fontsize=5.0, color="#40484D")
            ax.set_xlim(-0.02, 1.02)
            ax.set_ylim(-0.02, 1.02)
            ax.set_xticks([0, 0.5, 1.0])
            ax.set_yticks([0, 0.5, 1.0])
            ax.set_title(s, fontweight="bold", fontsize=6.4, pad=3)
            ax.set_xlabel(f"{s} AUC" if i == n_rows - 1 else "")
            if j == 0:
                ax.set_ylabel("TIDPC AUC")
            ax.grid(alpha=0.40, linestyle=":", color=C_GRID, linewidth=0.5)
            ax.set_axisbelow(True)
            ax.text(-0.17, 1.01, chr(ord("a") + i * n_cols + j),
                    transform=ax.transAxes, fontsize=7.5, fontweight="bold",
                    va="bottom")
        row_y = max(ax.get_position().y1 for ax in axes[i]) + 0.025
        fig.text(0.53, row_y, g["group"], ha="center", va="bottom",
                 fontsize=7.0, fontweight="bold")
    sns.despine(fig=fig, offset=2)
    for ext in ("png", "svg"):
        fig.savefig(out_dir / f"FigS2_per_compound_auc_scatter.{ext}",
                    dpi=MAIN_DPI if ext == "png" else None, facecolor="white")
    plt.close(fig)
