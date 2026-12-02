#!/usr/bin/env python3
"""Figure 2 and tables for public-benchmark performance.

Reads one or more ``Benchmark_<group>`` folders produced by
``run_unsupervised_discovery.py`` together with the published-workflow
head-to-head outputs. The main figure combines public PISA benchmark results
and the head-to-head comparison; a supplementary heatmap retains the detailed
per-compound AUC view.

Usage
-----
python make_fig31.py \
    --benchmark_dir results/unsupervised_analysis/Benchmark_Public_PISA_lysate \
    --benchmark_dir results/unsupervised_analysis/Benchmark_Public_PISA_cell \
    --comparison_dir results/unsupervised_analysis/CellPainting_AUC_Comparison \
    --output_dir results/figures/fig31

Design notes
------------
* Per-compound AUROC is the primary metric, not the pooled AUC. Pooling every
  candidate from every compound and scoring by within-compound rank mixes pools
  of very different sizes (here 116-500 candidates) and makes the result
  sensitive to how ties are broken. Per-compound AUC gives a distribution, keeps
  the paired structure, and is tested the same way as the ablation and
  random-disease analyses elsewhere in the paper.
* The pooled AUC is reported descriptively for continuity. Per-compound AUC
  and compound-level paired tests remain the inferential focus.
* Ranks are recomputed with ``method='average'`` when raw scores are available,
  because ``method='min'`` inflates topology baselines that produce many tied
  values (a large fraction of proteins share the same degree).
* DWPR is shown as a component ablation alongside thermal-only and TIDPC;
  it is not described as an independent competing method.
* Rank-percentile inference uses one value per compound: the best percentile
  attained by any annotated target. This preserves the compound as the
  independent experimental unit when compounds have multiple annotated targets.
* The head-to-head analysis uses adjusted P < 0.01 throughout. It separates
  the coverage of available benchmark results from performance: all evaluable
  compounds are summarized descriptively, whereas statistical inference is
  restricted to compounds with defined AUCs for both workflows.
"""

from __future__ import annotations

import argparse
import json
import warnings
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from matplotlib.colors import LinearSegmentedColormap, FuncNorm
from matplotlib.lines import Line2D
from scipy.stats import rankdata, wilcoxon

if __package__:
    from . import figure_palette as colors
    from .fig2_revision import make_figure, recall_at_k
    from .supplementary_tables import FILENAMES, public_per_compound_table, retire_previous_tables, write_supp_tables
else:
    import figure_palette as colors
    from fig2_revision import make_figure, recall_at_k
    from supplementary_tables import FILENAMES, public_per_compound_table, retire_previous_tables, write_supp_tables
warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=RuntimeWarning)

# --------------------------------------------------------------------------
# Presentation constants
# --------------------------------------------------------------------------
FONT_FAMILY = ["Arial", "Liberation Sans", "DejaVu Sans", "sans-serif"]
BASE, LABEL, TICK, LEGEND, TITLE, SUPTITLE = 12, 12, 12, 12, 14, 16
DPI = 300
MAIN_DPI = 600
FONT_SCALE = 1.35

# Nature double-column dimensions. Main-figure typography is set at final size;
# supplementary figures keep the larger legacy canvas and typography below.
MM_TO_IN = 1.0 / 25.4
MAIN_WIDTH_MM = 183
MAIN_HEIGHT_MM = 220
M_BASE, M_LABEL, M_TICK, M_LEGEND, M_TITLE, M_ROW, M_PANEL = (
    6.2, 6.2, 5.7, 5.8, 7.0, 7.5, 8.5
)
M_SIG_Y = 0.955
M_SIG_MARKER_Y = 0.965

# Rank column -> (short label, long label). Order controls plotting order.
METHODS = [
    ("FC_Rank", "Thermal effect", "Thermal effect magnitude"),
    ("P_Rank", "Thermal p-value", "Thermal statistical evidence (-log10 p)"),
    ("HitPPI_Rank", "Hit-PPI PageRank", "Hit-PPI PageRank"),
    ("Degree_Rank", "Subnetwork degree", "Subnetwork degree"),
    ("TIDPC_Rank", "TIDPC", "Thermal-Interactome-Disease Prior Consensus (TIDPC)"),
]
REFERENCE_METHOD = "TIDPC"
# Keep established analysis/table keys; use these names in displayed figures.
DISPLAY_LABELS = {
    "Thermal effect": "|log₂FC|",
    "Thermal p-value": r"BH-adj. $P$",
    "Hit-PPI PageRank": "PageRank",
    "Subnetwork degree": "Degree",
}

# Raw score for each rank column, used to recompute ties consistently.
RAW_SCORE = {
    "FC_Rank": ("Abs_FC", False),                      # (column, lower_is_better)
    "P_Rank": ("log10_adjp", False),  # -log10 adjusted P; larger is stronger.
    "HitPPI_Rank": ("HitPPI_PageRank", False),
    "Degree_Rank": ("Degree_Normalized", False),
    "DWPR_Rank": ("DiseaseWeighted_PageRank", False),
    "TIDPC_Rank": ("TIDPC_Score", False),
}

# Semantic colors are shared with all current main and supplementary figures.
PALETTE = colors.METHOD_COLORS.copy()
PALETTE['DWPR'] = colors.DISEASE
XTICK_LABELS = {
    "DWPR": "DWPR",
    "Thermal effect": "Thermal\neffect",
    "Thermal p-value": r"BH-adj. $P$",
    "Hit-PPI PageRank": "PPI\nPageRank",
    "Subnetwork degree": "Network\ndegree",
    "TIDPC": "TIDPC",
}

# The published comparator must not share the TIDPC teal.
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
# Ten observations: the journal asks line charts to carry at least that many.
TOPK_VALUES = [1, 2, 5, 10, 20, 50]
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
    """Benjamini-Hochberg adjustment preserving missing values and order."""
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


# --------------------------------------------------------------------------
# Supplementary tables
# --------------------------------------------------------------------------
# The journal asks for figure legends inside the main text but keeps table
# legends and footnotes with the table file itself, so each sheet carries its
# own title, description and footnotes and the manuscript only cites the
# number. This also keeps table text out of the manuscript word count.


# --------------------------------------------------------------------------
# Loading
# --------------------------------------------------------------------------
def load_group(bench_dir: Path) -> dict:
    cand_path = bench_dir / "Benchmark_Candidates_With_Consensus_Metrics.csv"
    if not cand_path.exists():
        raise FileNotFoundError(f"missing required file: {cand_path}")
    cand = pd.read_csv(cand_path)
    if "Is_True_Target" not in cand.columns:
        raise ValueError(f"{cand_path} has no Is_True_Target column")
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
    """Recompute within-compound ranks with average tie handling.

    method='min' (the pipeline default) gives every member of a tie the best
    rank in the block, which flatters baselines whose scores are heavily tied:
    degree and PageRank produce large blocks of identical values, so a target
    sharing a value with 40 other proteins is credited as if it had beaten them.
    Average ranking splits the block evenly, which is the neutral choice.
    """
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


# --------------------------------------------------------------------------
# Metrics
# --------------------------------------------------------------------------
def auc_from_scores(scores: np.ndarray, labels: np.ndarray) -> float:
    """Mann-Whitney AUC with 0.5 credit for ties."""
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
    """Fraction of compounds recovering >=1 annotated target within the top K."""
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
    """Compound bootstrap CIs without rebuilding candidate tables.

    Top-K recovery is a mean of one binary observation per compound. Resampling
    that binary matrix is exactly equivalent to concatenating resampled
    compound-level candidate tables, but avoids millions of redundant rows.
    """
    random_state = np.random.RandomState(seed)
    rows = []
    for rank_col, short, _ in sorted(METHODS, key=lambda item: item[1] == 'DWPR'):
        col = rank_col + rank_suffix
        if col not in cand.columns:
            continue
        best_series = (cand[cand["Is_True_Target"] == 1]
                       .groupby("Drug_ID")[col].min())
        n_before = len(best_series)
        best_series = best_series.dropna()
        excluded_count = n_before - len(best_series)
        if excluded_count:
            print(f"[Info] {short}: excluded {excluded_count} compounds with "
                  "missing best-target rank from Top-K bootstrap")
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
    """Best annotated-target rank percentile for each compound and method."""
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
    """Paired tests of whether TIDPC places annotated targets lower/better."""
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
        raise FileNotFoundError(f"missing required file: {audit_path}")
    audit = pd.read_csv(audit_path)
    required = {
        "Compound_Reference", "CellPainting_AUC", "Compound_Key", "Drug_ID",
        "Compound_Our",
    }
    missing = required - set(audit.columns)
    if missing:
        raise ValueError(f"head-to-head audit lacks {sorted(missing)}")
    return {"audit": audit}


def compute_tidpc_auc_at_threshold(
        candidates: pd.DataFrame,
        adjp_threshold=H2H_ADJP_THRESHOLD) -> pd.DataFrame:
    """Compute one TIDPC AUC record per compound at matched stringency."""
    need = {"Drug_ID", "Compound", "Is_True_Target", "log10_adjp"}
    missing = need - set(candidates.columns)
    if missing:
        raise ValueError(f"head-to-head candidates lack {sorted(missing)}")
    rank_col = "TIDPC_Rank_avg" if "TIDPC_Rank_avg" in candidates.columns \
        else "TIDPC_Rank"
    if rank_col not in candidates.columns:
        raise ValueError("head-to-head candidates lack a TIDPC rank column")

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
    """Build coverage, descriptive AUC and paired H2H data from one definition."""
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


def build_benchmark_audits(groups, engagement_path: Path):
    if not engagement_path.exists():
        raise FileNotFoundError(f"missing engagement audit: {engagement_path}")
    engagement = pd.read_csv(engagement_path)
    cohort_rows = []
    target_rows = []
    for g in groups:
        source = g["group"]
        cand = g["cand"]
        audit = engagement[engagement["Source"] == source].copy()
        by_cpd = audit.groupby("Drug_ID", dropna=False)
        quantified_compounds = int(by_cpd["Quantified"].max().fillna(False).sum())
        engaged_compounds = int(by_cpd["Engaged"].max().fillna(False).sum())
        pool_sizes = cand.groupby("Drug_ID").size()
        cohort_rows.append({
            "Dataset": source,
            "Assayed_Compounds": int(cand["Drug_ID"].nunique()),
            "Compounds_With_Curated_Targets": int(audit["Drug_ID"].nunique()),
            "Compounds_With_Quantified_Target": quantified_compounds,
            "Compounds_With_Engaged_Target": engaged_compounds,
            "Compounds_In_Primary_Benchmark": int(g["auc_df"].shape[0]),
            "Curated_Target_Pairs": int(len(audit)),
            "Quantified_Target_Pairs": int(
                pd.to_numeric(audit["Quantified"], errors="coerce").fillna(0).sum()),
            "Engaged_Target_Pairs": int(
                pd.to_numeric(audit["Engaged"], errors="coerce").fillna(0).sum()),
            "Candidate_Pool_Median": float(pool_sizes.median()),
            "Candidate_Pool_Min": int(pool_sizes.min()),
            "Candidate_Pool_Max": int(pool_sizes.max()),
            "Benchmark_Adjusted_P_Threshold": BENCHMARK_ADJP_THRESHOLD,
        })
        keep_cols = [
            "Drug_ID", "Compound", "Source", "Target", "Quantified", "Detected",
            "Engaged", "log2_FC", "P_Val", "log10_adjp", "Engagement_Rule",
        ]
        t = audit[[c for c in keep_cols if c in audit.columns]].copy()
        t["Benchmark_Positive"] = t["Engaged"].fillna(False).astype(bool)
        t["Target_Annotation_Source"] = TARGET_ANNOTATION_SOURCE
        t["Target_Annotation_Adjusted"] = False
        target_rows.append(t)
    return pd.DataFrame(cohort_rows), pd.concat(target_rows, ignore_index=True)


def build_per_compound_table(groups):
    rows = []
    for g in groups:
        auc_df = g["auc_df"].copy()
        auc_df.insert(0, "Dataset", g["group"])
        rank_pct = g["rank_pct"].copy()
        rank_pct.columns = [f"Best_Rank_Percentile_{c}" for c in rank_pct.columns]
        rank_pct.index.name = "Drug_ID"

        tt = g["cand"][g["cand"]["Is_True_Target"] == 1]
        best_rank = {}
        for rank_col, short, _ in METHODS:
            col = rank_col + "_avg"
            if col in tt.columns:
                best_rank[f"Best_Rank_{short}"] = tt.groupby("Drug_ID")[col].min()
        rank_df = pd.DataFrame(best_rank)
        rank_df.index.name = "Drug_ID"
        merged = (auc_df.merge(rank_df.reset_index(), on="Drug_ID", how="left")
                  .merge(rank_pct.reset_index(), on="Drug_ID", how="left"))
        rows.append(merged)
    return pd.concat(rows, ignore_index=True)


# --------------------------------------------------------------------------
# Figures
# --------------------------------------------------------------------------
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
    ax.set_ylabel("Per-compound AUROC")
    ax.set_title(title, fontweight="bold", fontsize=M_TITLE, pad=4)
    ax.grid(axis="y", alpha=0.42, linestyle=":", color=C_GRID, linewidth=0.55)
    ax.set_axisbelow(True)
    ax.axhline(0.5, color="#9EA6AC", linewidth=0.65,
               linestyle="--", zorder=0)
    ax.set_ylim(-0.02, 1.12)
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
    """Bidirectional coverage of defined AUCs without imputing missing values."""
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
    ax.set_title("Available benchmark-result coverage", fontweight="bold",
                 fontsize=M_TITLE, pad=4)


def panel_h2h_auc_overview(ax, head):
    """Descriptive AUC distributions over each workflow's evaluable set."""
    data = [head["reference_all"], head["tidpc_all"]]
    positions = [0, 1]
    colors = [C_REF, PALETTE[REFERENCE_METHOD]]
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
        f"Published\n(n={len(data[0])})",
        f"TIDPC\n(n={len(data[1])})",
    ])
    ax.set_ylim(-0.02, 1.04)
    ax.set_yticks([0, 0.5, 1.0])
    ax.set_ylabel("Per-compound AUROC")
    ax.set_title("All evaluable compounds", fontweight="bold",
                 fontsize=M_TITLE, pad=4)
    ax.text(0.03, 0.035, "Descriptive only; compound sets differ",
            ha="left", va="bottom", transform=ax.transAxes,
            fontsize=M_LABEL * 0.64, color="#69737A")
    ax.grid(axis="y", alpha=0.42, linestyle=":", color=C_GRID, linewidth=0.55)
    ax.set_axisbelow(True)


def panel_h2h_delta(ax, head):
    paired = head['paired']
    data = [paired['Reference_AUC'].to_numpy(),
            paired['TIDPC_AUC_AdjustedP_LT_0.01'].to_numpy()]
    colors = [C_REF, PALETTE['TIDPC']]
    rng = np.random.default_rng(RNG_SEED)
    for left, right in zip(*data):
        ax.plot([0,1],[left,right],color='#AAB4BA',alpha=.24,lw=.45,zorder=1)
    for x, values, color in zip([0,1],data,colors):
        ax.boxplot(values,positions=[x],widths=.50,patch_artist=True,showfliers=False,
            boxprops=dict(facecolor=matplotlib.colors.to_rgba(color,.23),edgecolor=color,lw=1),
            medianprops=dict(color='#27313A',lw=1.25),
            whiskerprops=dict(color=color,lw=.8),capprops=dict(color=color,lw=.8))
        ax.scatter(x+rng.uniform(-.16,.16,len(values)),values,s=8,color=color,
                   alpha=.55,edgecolors='white',linewidths=.2,zorder=3)
    ax.set(xlim=(-.5,1.5),ylim=(-.02,1.12),yticks=[0,.25,.5,.75,1],
           ylabel='Per-compound AUROC')
    ax.set_xticks([0,1],['Published','TIDPC'])
    ax.set_title(f'Shared compounds (n={len(paired)})',fontsize=M_TITLE,fontweight='bold',pad=4)
    ax.axhline(.5,color='#BEC6CD',ls='--',lw=.55,zorder=0)
    ax.plot([0,0,1,1],[1.025,1.045,1.045,1.025],color='#6B7880',lw=.7)
    ax.text(.5,1.065,star(head['stat']['P_Value']),ha='center',fontsize=6.5,fontweight='bold')
    ax.grid(axis='y',color=C_GRID,lw=.5,ls=':')
    ax.set_axisbelow(True)


def label_panel(ax, letter):
    ax.text(-0.18, 1.015, letter, transform=ax.transAxes, ha="left", va="bottom",
            fontsize=M_PANEL, fontweight="bold", clip_on=False)


def _save_main_figure(fig, out_dir):
    stem = out_dir / "Fig2_benchmark_performance"
    fig.savefig(stem.with_suffix(".png"), dpi=MAIN_DPI, facecolor="white")
    fig.savefig(stem.with_suffix(".svg"), facecolor="white")


def make_main_figure(groups, head, out_dir):
    import sys
    return make_figure(groups, head, out_dir, sys.modules[__name__])


def make_supp_heatmap(groups, out_dir):
    set_theme(compact=True)
    cmap = LinearSegmentedColormap.from_list(
        "auc_heatmap",
        list(reversed(colors.RANK_HEATMAP)),
    )
    matrices = []
    for g in groups:
        # Keep each compound record; do not collapse records by display name.
        auc = g["auc_df"].sort_values(
            [REFERENCE_METHOD, "Compound", "Drug_ID"], ascending=[False, True, True])
        m = auc.set_index("Compound")[[short for _, short, _ in METHODS]]
        matrices.append(m)
    values = np.concatenate([m.to_numpy(dtype=float).ravel() for m in matrices])
    finite = values[np.isfinite(values)]
    if not len(finite) or len(finite) != len(values) or np.any(finite < 0) or np.any(finite > 1):
        raise ValueError("AUCs must be finite values in [0, 1].")
    # Smooth log-complement mapping magnifies differences near perfect AUC.
    # Epsilon controls the colour scale only; raw AUC values are never changed.
    epsilon = 0.001
    scale = np.log10((1 + epsilon) / epsilon)
    def forward(x):
        return -np.log10((1 - x + epsilon) / (1 + epsilon)) / scale
    def inverse(y):
        return 1 + epsilon - (1 + epsilon) * np.power(10.0, -y * scale)
    norm = FuncNorm((forward, inverse), vmin=0, vmax=1)
    ticks = [0, 0.5, 0.9, 0.99, 0.999, 1]
    fig, axes = plt.subplots(
        1, len(groups),
        figsize=(183 * MM_TO_IN, 185 * MM_TO_IN),
        gridspec_kw=dict(left=0.19, right=0.90, top=0.925, bottom=0.09,
                         wspace=0.85),
        squeeze=False,
    )
    cbar_ax = fig.add_axes([0.925, 0.20, 0.015, 0.60])
    for i, (ax, g, m) in enumerate(zip(axes[0], groups, matrices)):
        sns.heatmap(
            m, ax=ax, cmap=cmap, norm=norm,
            cbar=(i == len(groups) - 1), cbar_ax=cbar_ax if i == len(groups) - 1 else None,
            cbar_kws={"label": "",
                      "ticks": ticks},
            linewidths=0.22, linecolor="white",
        )
        ax.set_title(g["group"], fontweight="bold", fontsize=7.2, pad=5)
        ax.set_ylabel("")
        ax.set_xlabel("")
        ax.set_xticklabels([XTICK_LABELS.get(x.get_text(), x.get_text())
                            for x in ax.get_xticklabels()], rotation=0)
        for tick in ax.get_xticklabels():
            tick.set_color("#27313A")
        ax.set_yticks(np.arange(len(m)) + 0.5)
        ax.set_yticklabels(m.index, rotation=0)
        ax.tick_params(axis="y", labelsize=5.0, length=0)
        ax.tick_params(axis="x", labelsize=5.2, length=0)
        ax.text(-0.24, 1.01, chr(ord("a") + i), transform=ax.transAxes,
                fontsize=8.5, fontweight="bold", va="bottom")
    cbar_ax.tick_params(labelsize=5.2, width=0.6, length=2)
    cbar_ax.set_yticks(ticks)
    cbar_ax.set_yticklabels([f"{v:g}" for v in ticks])
    cbar_ax.minorticks_off()
    cbar_ax.set_title("AUROC\nLog scale", fontsize=5.8, pad=7)
    for axis in [*axes[0], cbar_ax]:
        for collection in axis.collections:
            collection.set_rasterized(False)
    fig.savefig(out_dir / "FigS1_auc_heatmap.png", dpi=MAIN_DPI, facecolor="white")
    fig.savefig(out_dir / "FigS1_auc_heatmap.svg", facecolor="white")
    fig.savefig(out_dir / "FigS1_auc_heatmap.pdf", facecolor="white")
    plt.close(fig)
    (out_dir / "FigS1_colour_scale_qa.json").write_text(json.dumps({
        "normalisation": "FuncNorm: log-complement", "limits_auc": [0, 1],
        "forward": "-log10((1 - AUC + epsilon)/(1 + epsilon)) / log10((1 + epsilon)/epsilon)",
        "epsilon": epsilon,
        "observed_auc_range": [float(finite.min()), float(finite.max())],
        "finite_cells": int(len(finite)), "missing_cells": int(len(values) - len(finite)),
        "zero_auc_cells": int(np.sum(finite == 0)), "perfect_auc_cells": int(np.sum(finite == 1)), "clipped_cells": 0,
        "rows_per_panel": [len(m) for m in matrices],
        "ticks_auc": ticks,
    }, indent=2), encoding="utf-8")


def remove_retired_supp_figures(out_dir):
    """Remove supplementary panels retired because they duplicate Fig. 2/S1."""
    for stem in (
        "FigS2_per_compound_auc_scatter",
        "FigS3_head_to_head_diagnostics",
    ):
        for ext in ("png", "svg", "pdf", "tiff", "tif"):
            path = out_dir / f"{stem}.{ext}"
            if path.exists():
                path.unlink()


def make_supp_auc_scatter(groups, out_dir):
    """Per-compound AUC of each baseline against TIDPC, one panel per baseline."""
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


# --------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--benchmark_dir", action="append", required=True,
                    help="Benchmark_<group> folder; repeat for several datasets")
    ap.add_argument("--comparison_dir", required=True,
                    help="CellPainting_AUC_Comparison folder for the integrated "
                         "head-to-head panels")
    ap.add_argument("--output_dir", required=True)
    ap.add_argument("--figures_only", action="store_true",
                    help="redraw figures and metric CSVs without overwriting the workbook")
    ap.add_argument('--main_figure_only', action='store_true',
                    help='With figures_only, leave supplementary figures unchanged')
    ap.add_argument("--engagement_audit", default=None,
                    help="Known-target quantification/engagement audit CSV. "
                         "Defaults to the common parent of the benchmark folders.")
    ap.add_argument("--n_boot", type=int, default=N_BOOT)
    ap.add_argument("--tie_method", choices=["average", "pipeline"], default="average",
                    help="'average' recomputes ranks from raw scores (recommended); "
                         "'pipeline' keeps the exported rank columns as-is")
    args = ap.parse_args()

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    groups, table_rows, test_rows, topk_rows = [], [], [], []
    for d in args.benchmark_dir:
        g = load_group(Path(d))
        print(f"[Info] {g['group']}: {len(g['cand']):,} candidate rows, "
              f"{g['cand']['Drug_ID'].nunique()} compounds, "
              f"{int(g['cand']['Is_True_Target'].sum())} annotated targets")

        if args.tie_method == "average":
            g["cand"] = recompute_ranks(g["cand"])
        else:
            for rank_col, _, _ in METHODS:
                if rank_col in g["cand"].columns:
                    g["cand"][rank_col + "_avg"] = pd.to_numeric(
                        g["cand"][rank_col], errors="coerce")

        g["auc_df"] = per_compound_auc(g["cand"])
        g["tests"] = paired_tests(g["auc_df"])
        g["rank_pct"] = compound_rank_percentiles(g["cand"])
        g["rank_tests"] = paired_rank_tests(g["rank_pct"])
        g["topk"] = topk_recovery(g["cand"], TOPK_VALUES)
        g["topk_ci"] = bootstrap_topk_ci(
            g["cand"], TOPK_VALUES, n_boot=args.n_boot)
        g["recall"], g["recall_detail"] = recall_at_k(
            g["cand"], METHODS, TOPK_VALUES, n_boot=args.n_boot)
        pooled = pooled_auc(g["cand"])
        rank_lookup = {short: rank for rank, short, _ in METHODS}
        true_targets = g["cand"][g["cand"]["Is_True_Target"] == 1]
        for _, short, _ in METHODS:
            if short not in g["auc_df"].columns:
                continue
            rank_col = rank_lookup[short] + "_avg"
            vals = g["auc_df"][short].astype(float)
            best = true_targets.groupby("Drug_ID")[rank_col].min()
            table_rows.append({
                "Dataset": g["group"],
                "Method": short,
                "Pooled_AUC_Descriptive": pooled.get(short, np.nan),
                "Median_PerCompound_AUC": float(np.nanmedian(vals)),
                "Mean_PerCompound_AUC": float(np.nanmean(vals)),
                "MRR": float(np.nanmean(1.0 / best.astype(float))),
                "Recovery_Top10": float((best <= 10).mean()),
                "Recovery_Top20": float((best <= 20).mean()),
                "Median_Best_Rank_Percentile": float(
                    np.nanmedian(g["rank_pct"][short].astype(float))),
            })
        for metric, test_df in [
            ("Per-compound AUROC", g["tests"]),
            ("Best annotated-target rank percentile", g["rank_tests"]),
        ]:
            t = test_df.copy()
            t.insert(0, "Metric", metric)
            t.insert(0, "Dataset", g["group"])
            test_rows.append(t)
        tk = g["topk"].merge(g["topk_ci"], on=["Method", "K"], how="left")
        tk = tk.rename(columns={"Recovery": "Hit", "Lo": "Hit_Lo", "Hi": "Hit_Hi"})
        tk = tk.merge(g["recall"].drop(columns="N_Compounds"), on=["Method", "K"], validate="one_to_one")
        tk.insert(0, "Dataset", g["group"])
        topk_rows.append(tk)
        groups.append(g)
    head_source = load_head_to_head(Path(args.comparison_dir))
    cell_groups = [g for g in groups if "cell" in g["group"].lower()]
    if len(cell_groups) != 1:
        raise ValueError("exactly one cell benchmark is required for the "
                         "matched-stringency head-to-head analysis")
    head = build_head_to_head_analysis(
        head_source, cell_groups[0]["cand"],
        adjp_threshold=H2H_ADJP_THRESHOLD,
    )

    if args.figures_only:
        head["scope"].to_csv(out_dir / "Fig2_h2h_scope.csv", index=False)
        head["paired"].to_csv(out_dir / "Fig2_h2h_paired.csv", index=False)
        head["summary"].to_csv(out_dir / "Fig2_h2h_summary.csv", index=False)
        (out_dir / "Fig2_h2h_statistics.json").write_text(json.dumps(head["stat"], indent=2), encoding="utf-8")
        pd.concat([g["auc_df"].assign(Dataset=g["group"]) for g in groups], ignore_index=True).to_csv(
            out_dir / "Fig2_auc_source.csv", index=False)
        pd.concat([g["topk"].merge(g["topk_ci"], on=["Method", "K"]).assign(Dataset=g["group"])
                   for g in groups], ignore_index=True).to_csv(out_dir / "Fig2_hit_source.csv", index=False)
        recall_source = pd.concat([g["recall"].assign(Dataset=g["group"]) for g in groups], ignore_index=True)
        recall_source.to_csv(out_dir / "Fig2_recall_source.csv", index=False)
        pd.concat([g["recall_detail"].assign(Dataset=g["group"]) for g in groups], ignore_index=True).to_csv(
            out_dir / "Fig2_recall_per_compound.csv", index=False)
        make_main_figure(groups, head, out_dir)
        if not args.main_figure_only:
            make_supp_heatmap(groups, out_dir)
        (out_dir/'Fig2_auc_tests.json').write_text(json.dumps(
            pd.concat([g['tests'].assign(Dataset=g['group']) for g in groups],ignore_index=True).to_dict('records'),
            indent=2), encoding='utf-8')
        print(f"[Success] Figure 2 redrawn; workbook unchanged: {out_dir}")
        return

    summary_df = pd.DataFrame(table_rows)
    tests_df = pd.concat(test_rows, ignore_index=True, sort=False)
    topk_df = pd.concat(topk_rows, ignore_index=True)
    per_cpd = build_per_compound_table(groups)
    engagement_path = (Path(args.engagement_audit) if args.engagement_audit else
                       Path(args.benchmark_dir[0]).parent /
                       "Public_PISA_All_Known_Target_Quantification_Engagement_Details.csv")
    cohort_df, target_audit_df = build_benchmark_audits(groups, engagement_path)
    head_scope_df = head["scope"].copy()
    h2h_summary_df = head["summary"].copy()
    matched_detail = head["paired"].copy()
    matched_detail["TIDPC_Adjusted_P_Threshold"] = H2H_ADJP_THRESHOLD
    matched_detail["Reference_AUC_Source"] = REFERENCE_AUC_SOURCE

    write_supp_tables(out_dir / FILENAMES[2], [
        ("S1_Cohort", "Supplementary Table S1. Public PISA benchmark cohorts.",
         "Dataset-level accounting from assayed compounds through quantified and "
         "thermally engaged annotated targets to the primary per-compound benchmark.",
         cohort_df,
         [f"Primary benchmark positives required adjusted P < {BENCHMARK_ADJP_THRESHOLD}.",
          TARGET_ANNOTATION_SOURCE]),
        ("S2_Targets", "Supplementary Table S2. Annotated-target benchmark audit.",
         "One row per annotated compound-target pair, including quantification, "
         "detection, thermal-engagement status and the resulting benchmark label.",
         target_audit_df,
         [TARGET_ANNOTATION_SOURCE,
          "The annotation list was used without manual addition, removal or reassignment."]),
        ("S3_Method_summary", "Supplementary Table S3. Benchmark performance summary.",
         "Descriptive pooled AUC, per-compound AUC, mean reciprocal rank, Top-10/20 "
         "recovery and best annotated-target rank percentile for each method.",
         summary_df,
         ["Per-compound AUC is the primary metric; pooled AUC is descriptive only.",
          "Ranks use average tie handling within each compound."]),
        ("S4_Paired_tests", "Supplementary Table S4. Paired comparisons with TIDPC.",
         "One-sided paired Wilcoxon signed-rank tests over compounds for AUC and "
         "best annotated-target rank percentile.",
         tests_df,
         ["Benjamini-Hochberg correction was applied separately to the five comparator "
          "comparisons within each dataset and metric family.",
          "Zero differences are reported as ties and omitted by the signed-rank test."]),
        ("S5_TopK", "Supplementary Table S5. Hit@K and Recall@K curves.",
         "Hit@K is the fraction of compounds with at least one annotated target by K; "
         "Recall@K is the compound-mean fraction of candidate-pool targets retrieved. "
         f"95% confidence intervals use {args.n_boot} compound bootstrap resamples.",
         topk_df,
         ["Hit_Lo/Hi and Recall_Lo/Hi are the 2.5th and 97.5th bootstrap percentiles.",
          "Compounds, not individual proteins, were resampled. Average-tie rank <= K defines retrieval."]),
        public_per_compound_table(
            per_cpd, Path(args.benchmark_dir[0]).parent / "Unified_Compound_Metadata.csv"),
        ("S7_H2H_scope", "Supplementary Table S7. Head-to-head coverage audit.",
         "Union of compounds represented in either available benchmark output, with "
         "defined AUC status and coverage category at matched stringency.",
         head_scope_df,
         [REFERENCE_AUC_SOURCE,
          f"Reference values shown as zero in the source audit are exported as NA: "
          f"{REFERENCE_UNDEFINED_REASON}.",
          "Coverage denotes availability of a defined AUC in the analyzed outputs; "
          "it is not a claim about the intrinsic scope of either algorithm."]),
        ("S8_H2H_summary", "Supplementary Table S8. Head-to-head coverage and AUC summary.",
         "Coverage counts, descriptive AUC distributions over each evaluable set and "
         "the paired test over compounds with defined AUCs for both workflows.",
         h2h_summary_df,
         ["All TIDPC head-to-head values use adjusted P < 0.01.",
          "AUC distributions over all evaluable compounds are descriptive because the "
          "compound sets differ; inference is restricted to the shared set.",
          REFERENCE_AUC_SOURCE]),
        ("S9_H2H_paired", "Supplementary Table S9. Paired head-to-head AUCs.",
         "Compound-level AUCs and differences for compounds evaluable by both workflows "
         "at the matched adjusted-P threshold.",
         matched_detail,
         [REFERENCE_AUC_SOURCE,
          "TIDPC candidate pools were restricted to adjusted P < 0.01; compounds "
          "without both positive and negative candidates have undefined AUC and are "
          "retained in Supplementary Table S7 rather than imputed."]),
    ])


    retire_previous_tables(out_dir, 2)
    make_main_figure(groups, head, out_dir)
    make_supp_heatmap(groups, out_dir)
    remove_retired_supp_figures(out_dir)

    print(f"\n[Success] outputs written to {out_dir}")
    for f in sorted(out_dir.iterdir()):
        print("   ", f.name)


if __name__ == "__main__":
    main()
