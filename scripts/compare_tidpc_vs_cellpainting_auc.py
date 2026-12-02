#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Compare compound-level TIDPC ROC AUC with published Cell Painting AUCs.

Default inputs
--------------
1) This project's Public PISA lysate compound-level AUC summary:
   results/unsupervised_analysis/
     Benchmark_Public_PISA_lysate/Compound_ROC/Compound_ROC_AUC_Summary.csv

2) Curated AUC values from the Molecular Systems Biology study:
   data/processed/CellPaintingAUC_23_Compounds.xlsx

Outputs
-------
- AUC_Comparison_23_Compounds.csv
- AUC_Comparison_23_Compounds.xlsx
- AUC_Comparison_Match_Audit.csv
- AUC_Comparison_Summary.csv
- AUC_Comparison_Boxplot_With_Points.png
- AUC_Comparison_Boxplot_With_Points.pdf
- AUC_Comparison_Table.png
- AUC_Comparison_Table.pdf

The boxplot shows compound-level jittered points over publication-style boxplots.
Paired connecting lines are intentionally omitted for a cleaner manuscript figure.
"""

from __future__ import annotations

import argparse
import math
import os
import re
import sys
from pathlib import Path

SCRIPT_VERSION = "3.0-minimal"

import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.stats import wilcoxon


TIDPC_CANONICAL_LABEL = "Thermal–Interactome–Disease Prior Consensus (TIDPC)"
DEFAULT_OUR_AUC = (
    "results/unsupervised_analysis/"
    "Benchmark_Public_PISA_cell/Compound_ROC/Compound_ROC_AUC_Summary.csv"
)
DEFAULT_REFERENCE_AUC = "data/processed/CellPaintingAUC_23_Compounds.xlsx"
DEFAULT_OUTPUT_DIR = "results/unsupervised_analysis/CellPainting_AUC_Comparison"

# Publication-style defaults. Arial is requested first; open-source fallbacks are
# used only if Arial is unavailable on the system.
PUB_FONT_FAMILY = ["Arial", "Liberation Sans", "DejaVu Sans", "sans-serif"]
PUB_BASE_FONT_SIZE = 12
PUB_TITLE_SIZE = 14
PUB_SUPTITLE_SIZE = 16
PUB_DPI = 300

# Colorblind-friendly palette (Okabe-Ito inspired).
COLOR_CP = "#0072B2"
COLOR_TIDPC = "#D55E00"


def set_publication_style() -> None:
    rc = {
        "font.family": "sans-serif",
        "font.sans-serif": PUB_FONT_FAMILY,
        "font.size": PUB_BASE_FONT_SIZE,
        "axes.titlesize": PUB_TITLE_SIZE,
        "axes.labelsize": PUB_BASE_FONT_SIZE,
        "xtick.labelsize": PUB_BASE_FONT_SIZE,
        "ytick.labelsize": PUB_BASE_FONT_SIZE,
        "legend.fontsize": PUB_BASE_FONT_SIZE,
        "legend.title_fontsize": PUB_BASE_FONT_SIZE,
        "figure.titlesize": PUB_SUPTITLE_SIZE,
        "axes.linewidth": 1.0,
        "lines.linewidth": 1.5,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "svg.fonttype": "none",
        "savefig.dpi": PUB_DPI,
        "savefig.facecolor": "white",
        "figure.facecolor": "white",
        "axes.facecolor": "white",
    }
    sns.set_theme(style="ticks", context="paper", rc=rc)
    matplotlib.rcParams.update(rc)


def normalize_compound_name(value: object) -> str:
    """Normalize compound names for robust matching without changing display names."""
    if pd.isna(value):
        return ""
    text = str(value).strip().lower()
    # Normalize common Unicode punctuation and remove formulation punctuation.
    text = (
        text.replace("–", "-")
        .replace("—", "-")
        .replace("−", "-")
        .replace("＋", "+")
    )
    return re.sub(r"[^a-z0-9]+", "", text)


def _read_reference_auc(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"Reference AUC file not found: {path}")
    df = pd.read_excel(path)
    required = {"Compound", "AUC"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(
            f"Reference file is missing columns {sorted(missing)}. "
            f"Observed columns: {list(df.columns)}"
        )
    out = df[["Compound", "AUC"]].copy()
    out = out.rename(columns={"AUC": "CellPainting_AUC"})
    out["Compound"] = out["Compound"].astype(str).str.strip()
    out["CellPainting_AUC"] = pd.to_numeric(out["CellPainting_AUC"], errors="coerce")
    out["Compound_Key"] = out["Compound"].map(normalize_compound_name)
    out['CellPainting_AUC'] = out['CellPainting_AUC'].fillna(0)
    out = out[out["Compound_Key"] != ""].copy()

    dup = out[out["Compound_Key"].duplicated(keep=False)]
    if not dup.empty:
        raise ValueError(
            "Reference AUC table contains duplicate normalized compound names:\n"
            + dup[["Compound", "Compound_Key"]].to_string(index=False)
        )
    return out


def _select_tidpc_rows(df: pd.DataFrame, method_label: str) -> pd.DataFrame:
    if "Method" not in df.columns:
        raise ValueError("Our AUC summary is missing required column 'Method'.")

    method_text = df["Method"].astype(str).str.strip()
    exact = method_text.eq(method_label)
    if exact.any():
        return df.loc[exact].copy()

    # Robust fallback across dash variants or minor label changes.
    contains = method_text.str.contains("TIDPC", case=False, na=False)
    if contains.any():
        matched_labels = sorted(method_text[contains].unique().tolist())
        if len(matched_labels) > 1:
            raise ValueError(
                "Multiple TIDPC-like method labels found; specify --method-label explicitly: "
                + repr(matched_labels)
            )
        return df.loc[contains].copy()

    raise ValueError(
        f"No TIDPC method found in 'Method'. Requested label: {method_label!r}. "
        f"Available methods: {sorted(method_text.unique().tolist())}"
    )


def _read_our_auc(path: Path, method_label: str) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(
            f"Our compound-level AUC summary not found: {path}\n"
            "Run the benchmark first or pass --our-auc-csv."
        )
    df = pd.read_csv(path)
    required = {"Compound", "ROC_AUC", "Method"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(
            f"Our AUC summary is missing columns {sorted(missing)}. "
            f"Observed columns: {list(df.columns)}"
        )

    out = _select_tidpc_rows(df, method_label)
    keep = [c for c in [
        "Drug_ID", "Compound", "Source", "Method", "Rank_Column", "Score_Column",
        "N_Positive", "N_Negative", "ROC_AUC"
    ] if c in out.columns]
    out = out[keep].copy()
    out["Compound"] = out["Compound"].astype(str).str.strip()
    out["TIDPC_AUC"] = pd.to_numeric(out["ROC_AUC"], errors="coerce")
    out["Compound_Key"] = out["Compound"].map(normalize_compound_name)
    out = out.dropna(subset=["TIDPC_AUC"])
    out = out[out["Compound_Key"] != ""].copy()

    dup = out[out["Compound_Key"].duplicated(keep=False)]
    if not dup.empty:
        raise ValueError(
            "Our TIDPC AUC table contains duplicate normalized compound names. "
            "This usually indicates duplicated Drug_IDs or multiple rows per compound:\n"
            + dup[[c for c in ["Drug_ID", "Compound", "Compound_Key", "Method"] if c in dup.columns]]
                .to_string(index=False)
        )
    return out


def build_comparison(reference: pd.DataFrame, ours: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    merged = reference.merge(
        ours,
        on="Compound_Key",
        how="outer",
        suffixes=("_Reference", "_Our"),
        indicator=True,
    )

    audit = merged.copy()
    audit["Match_Status"] = audit["_merge"].map({
        "both": "Matched",
        "left_only": "Reference only",
        "right_only": "Our result only",
    }).astype(str)

    matched = merged[merged["_merge"] == "both"].copy()
    matched["Compound"] = matched["Compound_Reference"]
    matched["AUC_Difference_TIDPC_minus_CellPainting"] = (
        matched["TIDPC_AUC"] - matched["CellPainting_AUC"]
    )
    matched["Absolute_AUC_Difference"] = matched[
        "AUC_Difference_TIDPC_minus_CellPainting"
    ].abs()
    matched["Higher_AUC_Method"] = np.select(
        [
            matched["AUC_Difference_TIDPC_minus_CellPainting"] > 0,
            matched["AUC_Difference_TIDPC_minus_CellPainting"] < 0,
        ],
        ["TIDPC", "Cell Painting"],
        default="Tie",
    )

    preferred = [
        "Compound", "CellPainting_AUC", "TIDPC_AUC",
        "AUC_Difference_TIDPC_minus_CellPainting", "Absolute_AUC_Difference",
        "Higher_AUC_Method", "Drug_ID", "Source", "N_Positive", "N_Negative",
        "Method", "Rank_Column", "Score_Column",
    ]
    matched = matched[[c for c in preferred if c in matched.columns]].copy()
    matched = matched.sort_values(
        ["AUC_Difference_TIDPC_minus_CellPainting", "Compound"],
        ascending=[False, True],
    ).reset_index(drop=True)
    return matched, audit


def summarize_comparison(df: pd.DataFrame) -> pd.DataFrame:
    if df.empty:
        return pd.DataFrame()

    cp = df["CellPainting_AUC"].to_numpy(dtype=float)
    tidpc = df["TIDPC_AUC"].to_numpy(dtype=float)
    diff = tidpc - cp

    try:
        # Two-sided paired Wilcoxon signed-rank test.
        stat, p_value = wilcoxon(tidpc, cp, alternative="two-sided", zero_method="wilcox")
    except ValueError:
        stat, p_value = np.nan, np.nan

    rows = [
        {"Metric": "N matched compounds", "Value": int(len(df))},
        {"Metric": "Mean Cell Painting AUC", "Value": float(np.mean(cp))},
        {"Metric": "Median Cell Painting AUC", "Value": float(np.median(cp))},
        {"Metric": "Mean TIDPC AUC", "Value": float(np.mean(tidpc))},
        {"Metric": "Median TIDPC AUC", "Value": float(np.median(tidpc))},
        {"Metric": "Mean paired difference (TIDPC - Cell Painting)", "Value": float(np.mean(diff))},
        {"Metric": "Median paired difference (TIDPC - Cell Painting)", "Value": float(np.median(diff))},
        {"Metric": "TIDPC higher AUC count", "Value": int(np.sum(diff > 0))},
        {"Metric": "Cell Painting higher AUC count", "Value": int(np.sum(diff < 0))},
        {"Metric": "Tie count", "Value": int(np.sum(diff == 0))},
        {"Metric": "Paired Wilcoxon statistic", "Value": float(stat) if np.isfinite(stat) else np.nan},
        {"Metric": "Paired Wilcoxon p-value", "Value": float(p_value) if np.isfinite(p_value) else np.nan},
    ]
    return pd.DataFrame(rows)


def plot_box_with_paired_points(df: pd.DataFrame, summary: pd.DataFrame, output_dir: Path) -> None:
    """Draw a minimalist journal-style boxplot with unpaired jittered points.

    Important: no lines are drawn between the two methods. Each compound is
    shown only as an independent jittered point within its method group.
    """
    set_publication_style()

    cp = pd.to_numeric(df["CellPainting_AUC"], errors="coerce").dropna().to_numpy(dtype=float)
    tidpc = pd.to_numeric(df["TIDPC_AUC"], errors="coerce").dropna().to_numpy(dtype=float)
    if len(cp) == 0 or len(tidpc) == 0:
        return

    fig, ax = plt.subplots(figsize=(5.2, 5.4))

    positions = [0, 1]
    box_width = 0.28
    colors = [COLOR_CP, COLOR_TIDPC]
    values = [cp, tidpc]

    # Manual matplotlib boxplots ensure the appearance is independent of
    # seaborn version and makes it impossible to retain old paired lines.
    bp = ax.boxplot(
        values,
        positions=positions,
        widths=box_width,
        patch_artist=True,
        showfliers=False,
        whis=1.5,
        medianprops={"color": "#222222", "linewidth": 2.0},
        whiskerprops={"color": "#555555", "linewidth": 1.2},
        capprops={"color": "#555555", "linewidth": 1.2},
        boxprops={"linewidth": 1.5},
        zorder=2,
    )
    for patch, color in zip(bp["boxes"], colors):
        patch.set_facecolor("white")
        patch.set_edgecolor(color)
        patch.set_alpha(1.0)

    # Independent jitter for each method. No paired connecting lines.
    rng = np.random.default_rng(20260709)
    jitter_sd = 0.055
    jitter_lim = 0.11
    x_cp = np.clip(rng.normal(positions[0], jitter_sd, size=len(cp)), positions[0]-jitter_lim, positions[0]+jitter_lim)
    x_tidpc = np.clip(rng.normal(positions[1], jitter_sd, size=len(tidpc)), positions[1]-jitter_lim, positions[1]+jitter_lim)

    ax.scatter(
        x_cp, cp,
        s=34,
        facecolors=COLOR_CP,
        edgecolors="white",
        linewidths=0.7,
        alpha=0.82,
        zorder=3,
    )
    ax.scatter(
        x_tidpc, tidpc,
        s=34,
        facecolors=COLOR_TIDPC,
        edgecolors="white",
        linewidths=0.7,
        alpha=0.82,
        zorder=3,
    )

    # Compact one-line statistical annotation above the plotting area.
    median_diff = float(df["AUC_Difference_TIDPC_minus_CellPainting"].median())
    p_value = np.nan
    if not summary.empty:
        hit = summary.loc[summary["Metric"] == "Paired Wilcoxon p-value", "Value"]
        if not hit.empty:
            p_value = float(hit.iloc[0])
    p_text = "NA" if not np.isfinite(p_value) else (f"{p_value:.2e}" if p_value < 0.001 else f"{p_value:.3f}")
    ax.text(
        0.5, 1.025,
        f"Median ΔAUC = {median_diff:+.3f}   |   paired Wilcoxon p = {p_text}",
        transform=ax.transAxes,
        ha="center",
        va="bottom",
        fontsize=12,
        color="#333333",
    )

    ax.set_xticks(positions)
    ax.set_xticklabels([f"Cell Painting + PISA \n(n={len(cp)})", f"TIDPC\n(n={len(tidpc)})"])
    ax.set_xlabel("")
    ax.set_ylabel("ROC AUC", fontweight="bold")

    all_vals = np.concatenate([cp, tidpc])
    data_min = float(np.nanmin(all_vals))
    data_max = float(np.nanmax(all_vals))
    ymin = max(0.0, data_min - 0.055)
    ymax = min(1.02, max(1.0, data_max + 0.055))
    ax.set_ylim(ymin, ymax)
    ax.set_xlim(-0.48, 1.48)

    # Low-ink axes and grid.
    ax.yaxis.grid(True, color="#E9E9E9", linewidth=0.7)
    ax.xaxis.grid(False)
    ax.set_axisbelow(True)
    ax.tick_params(axis="x", length=0, pad=8)
    ax.tick_params(axis="y", direction="out", width=0.9, length=4)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["bottom"].set_visible(False)
    ax.spines["left"].set_linewidth(1.0)

    fig.tight_layout(pad=1.0)

    # New filenames avoid browser/local cache confusion. The legacy filenames
    # are also overwritten for backward compatibility.
    new_png = output_dir / "AUC_Comparison_Minimal_Boxplot.png"
    new_pdf = output_dir / "AUC_Comparison_Minimal_Boxplot.pdf"
    fig.savefig(new_png, dpi=PUB_DPI, bbox_inches="tight")
    fig.savefig(new_pdf, bbox_inches="tight")
    fig.savefig(output_dir / "AUC_Comparison_Boxplot_With_Points.png", dpi=PUB_DPI, bbox_inches="tight")
    fig.savefig(output_dir / "AUC_Comparison_Boxplot_With_Points.pdf", bbox_inches="tight")
    plt.close(fig)

def plot_comparison_table(df: pd.DataFrame, output_dir: Path) -> None:
    """Render a compact, low-ink comparison table for manuscript supplements."""
    set_publication_style()
    table_df = df[[
        "Compound", "CellPainting_AUC", "TIDPC_AUC",
        "AUC_Difference_TIDPC_minus_CellPainting"
    ]].copy()
    table_df = table_df.sort_values("Compound").reset_index(drop=True)
    table_df.columns = ["Compound", "Cell Painting", "TIDPC", "ΔAUC"]

    numeric_delta = table_df["ΔAUC"].astype(float).copy()
    for c in ["Cell Painting", "TIDPC", "ΔAUC"]:
        table_df[c] = table_df[c].map(lambda x: f"{float(x):.3f}")

    n_rows = len(table_df)
    fig_h = max(7.0, 0.40 * n_rows + 1.8)
    fig, ax = plt.subplots(figsize=(9.2, fig_h))
    ax.axis("off")
    tbl = ax.table(
        cellText=table_df.values,
        colLabels=table_df.columns,
        loc="center",
        cellLoc="center",
        colLoc="center",
        colWidths=[0.42, 0.18, 0.16, 0.16],
    )
    tbl.auto_set_font_size(False)
    tbl.set_fontsize(PUB_BASE_FONT_SIZE)
    tbl.scale(1.0, 1.34)

    for (row, col), cell in tbl.get_celld().items():
        cell.set_linewidth(0.0)
        cell.set_edgecolor("white")
        if row == 0:
            cell.set_facecolor("#F1F3F5")
            cell.set_text_props(weight="bold", color="#222222")
        else:
            cell.set_facecolor("white" if row % 2 else "#FAFAFA")
            if col == 0:
                cell.set_text_props(ha="left", color="#222222")
            elif col == 3:
                delta = numeric_delta.iloc[row - 1]
                if delta > 0:
                    cell.set_text_props(color="#B24A00", weight="bold")
                elif delta < 0:
                    cell.set_text_props(color="#005A8D", weight="bold")
                else:
                    cell.set_text_props(color="#555555", weight="bold")

    ax.set_title("Compound-level ROC AUC comparison", fontsize=PUB_TITLE_SIZE, fontweight="bold", pad=14)
    fig.tight_layout()
    fig.savefig(output_dir / "AUC_Comparison_Table.png", dpi=PUB_DPI, bbox_inches="tight")
    fig.savefig(output_dir / "AUC_Comparison_Table.pdf", bbox_inches="tight")
    plt.close(fig)

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Compare this project's compound-level TIDPC ROC AUC with Cell Painting AUC values."
    )
    parser.add_argument(
        "--our-auc-csv",
        default=DEFAULT_OUR_AUC,
        help=f"Compound-level AUC summary from this project. Default: {DEFAULT_OUR_AUC}",
    )
    parser.add_argument(
        "--reference-xlsx",
        default=DEFAULT_REFERENCE_AUC,
        help=f"Cell Painting AUC Excel file. Default: {DEFAULT_REFERENCE_AUC}",
    )
    parser.add_argument(
        "--output-dir",
        default=DEFAULT_OUTPUT_DIR,
        help=f"Output directory. Default: {DEFAULT_OUTPUT_DIR}",
    )
    parser.add_argument(
        "--method-label",
        default=TIDPC_CANONICAL_LABEL,
        help="Exact Method label to select from Compound_ROC_AUC_Summary.csv; falls back to a unique label containing TIDPC.",
    )
    return parser.parse_args()


def main() -> int:
    print(f"[AUC comparison] script version: {SCRIPT_VERSION}")
    args = parse_args()
    our_path = Path(args.our_auc_csv)
    reference_path = Path(args.reference_xlsx)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    reference = _read_reference_auc(reference_path)
    ours = _read_our_auc(our_path, args.method_label)
    comparison, audit = build_comparison(reference, ours)

    audit.to_csv(output_dir / "AUC_Comparison_Match_Audit.csv", index=False)

    if comparison.empty:
        raise RuntimeError(
            "No compounds matched after normalized-name matching. "
            f"See {output_dir / 'AUC_Comparison_Match_Audit.csv'}"
        )

    comparison.to_csv(output_dir / "AUC_Comparison_23_Compounds.csv", index=False)
    comparison.to_excel(output_dir / "AUC_Comparison_23_Compounds.xlsx", index=False)

    summary = summarize_comparison(comparison)
    summary.to_csv(output_dir / "AUC_Comparison_Summary.csv", index=False)

    plot_box_with_paired_points(comparison, summary, output_dir)
    plot_comparison_table(comparison, output_dir)

    n_ref = len(reference)
    n_matched = len(comparison)
    n_ref_only = int((audit["Match_Status"] == "Reference only").sum())
    n_our_only = int((audit["Match_Status"] == "Our result only").sum())

    print("[Success] AUC comparison completed.")
    print(f"  Reference compounds: {n_ref}")
    print(f"  Matched compounds:   {n_matched}")
    print(f"  Reference only:      {n_ref_only}")
    print(f"  Our result only:     {n_our_only}")
    print(f"  Output directory:    {output_dir}")
    if n_matched != 23:
        print(
            "[Warning] Matched compound count is not 23. "
            "Inspect AUC_Comparison_Match_Audit.csv for naming or benchmark-coverage differences."
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
