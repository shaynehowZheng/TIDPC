#!/usr/bin/env python3
"""Weight-sensitivity analysis for TIDPC on public PISA benchmarks.

Computes per-compound AUROC (median and IQR), Hit@10 and Recall@10 (with
2,000 compound-level bootstrap 95% CIs) across thermal weights w in [0.0, 1.0]
directly from the existing Benchmark_Candidates_With_Consensus_Metrics.csv
outputs for public PISA lysate (n = 50) and intact-cell (n = 66) cohorts.

Outputs:
  - results/figures/fig2/FigS2_weight_sensitivity.{svg,png,tiff}
  - Updates results/figures/fig2/Supplementary_Tables_S1_S9.xlsx by inserting
    S7_Weight_sensitivity after S6_Retrieval and shifting S7-S9 to S8-S10.
"""

from __future__ import annotations

import shutil
import sys
from copy import copy
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
import numpy as np
import openpyxl
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.utils import get_column_letter
import pandas as pd
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
FIG2_DIR = ROOT / "results/figures/fig2"
LYSATE_CSV = (
    ROOT
    / "results/unsupervised_analysis/Benchmark_Public_PISA_lysate"
    / "Benchmark_Candidates_With_Consensus_Metrics.csv"
)
CELL_CSV = (
    ROOT
    / "results/unsupervised_analysis/Benchmark_Public_PISA_cell"
    / "Benchmark_Candidates_With_Consensus_Metrics.csv"
)
WORKBOOK_PATH = FIG2_DIR / "Supplementary_Tables_S1_S9.xlsx"
QA_DIR = ROOT / "artifacts/figS2_weight_sensitivity_qa"

# Import shared semantic palette from scripts/figure_palette.py
sys.path.insert(0, str(Path(__file__).resolve().parent))
import figure_palette as colors  # noqa: E402

# Optional render-time panel alignment gate from nature-figure skill
SKILL_SCRIPTS = Path.home() / ".gemini/config/plugins/nature-skills/skills/nature-figure/scripts"
if SKILL_SCRIPTS.is_dir():
    sys.path.insert(0, str(SKILL_SCRIPTS))
from audit_panel_alignment import require_matplotlib_panel_alignment  # noqa: E402

WEIGHTS = [round(i * 0.1, 1) for i in range(11)]
N_BOOT = 2000
RNG_SEED = 42
SHORTLIST_K = 10
MM_TO_IN = 1.0 / 25.4


def calc_auroc(y: np.ndarray, scores: np.ndarray) -> float:
    """Exact trapezoidal AUROC with half-credit for tied scores."""
    pos = scores[y == 1]
    neg = scores[y == 0]
    diff = pos[:, None] - neg[None, :]
    return float((np.sum(diff > 0) + 0.5 * np.sum(diff == 0)) / (len(pos) * len(neg)))


def evaluate_cohort(csv_path: Path, dataset_label: str) -> tuple[pd.DataFrame, dict]:
    """Evaluate all weights w in [0.0, 1.0] on one public PISA cohort."""
    df = pd.read_csv(csv_path, low_memory=False)
    required = {"Drug_ID", "Is_True_Target", "TIDPC_P_Norm", "TIDPC_DWPR_Norm", "TIDPC_Score"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Missing required columns in {csv_path}: {sorted(missing)}")

    # Verify exact algebraic consistency with stored TIDPC_Score (w = 0.5)
    max_diff = float(
        (0.5 * df["TIDPC_P_Norm"] + 0.5 * df["TIDPC_DWPR_Norm"] - df["TIDPC_Score"]).abs().max()
    )
    if max_diff > 1e-12:
        raise ValueError(f"TIDPC_Score mismatch in {csv_path}: max_diff={max_diff:.3e}")

    groups = []
    for drug_id, grp in df.groupby("Drug_ID", sort=True):
        y = grp["Is_True_Target"].to_numpy(dtype=int)
        n_pos = int(y.sum())
        if 0 < n_pos < len(y):
            st = grp["TIDPC_P_Norm"].to_numpy(dtype=float)
            sd = grp["TIDPC_DWPR_Norm"].to_numpy(dtype=float)
            if not (np.isfinite(st).all() and np.isfinite(sd).all()):
                raise ValueError(f"Non-finite component scores for {drug_id}")
            groups.append((drug_id, y, st, sd))

    n_compounds = len(groups)
    n_targets = sum(int(y.sum()) for _, y, _, _ in groups)
    rng = np.random.RandomState(RNG_SEED)
    boot_idx = rng.randint(0, n_compounds, size=(N_BOOT, n_compounds))

    rows = []
    for w in WEIGHTS:
        w_net = round(1.0 - w, 1)
        aucs = np.empty(n_compounds, dtype=float)
        hits = np.empty(n_compounds, dtype=float)
        recs = np.empty(n_compounds, dtype=float)

        for idx, (_, y, st, sd) in enumerate(groups):
            s = w * st + (1.0 - w) * sd
            aucs[idx] = calc_auroc(y, s)
            ranks = pd.Series(s).rank(ascending=False, method="average").to_numpy(dtype=float)
            target_ranks = ranks[y == 1]
            hits[idx] = float(np.any(target_ranks <= SHORTLIST_K))
            recs[idx] = float(np.mean(target_ranks <= SHORTLIST_K))

        q1, med, q3 = np.quantile(aucs, [0.25, 0.50, 0.75])
        hit_lo, hit_hi = np.percentile(hits[boot_idx].mean(axis=1), [2.5, 97.5])
        rec_lo, rec_hi = np.percentile(recs[boot_idx].mean(axis=1), [2.5, 97.5])

        if w == 0.0:
            setting = "DWPR only"
        elif w == 0.5:
            setting = "TIDPC (default)"
        elif w == 1.0:
            setting = "BH-adj. P only"
        else:
            setting = "Integrated"

        rows.append(
            {
                "Dataset": dataset_label,
                "Thermal Weight (w)": w,
                "Network Weight (1-w)": w_net,
                "Setting": setting,
                "N Compounds": n_compounds,
                "Median AUROC": float(med),
                "Q1 AUROC": float(q1),
                "Q3 AUROC": float(q3),
                "Hit@10": float(hits.mean()),
                "Hit@10 Lower 95% CI": float(hit_lo),
                "Hit@10 Upper 95% CI": float(hit_hi),
                "Recall@10": float(recs.mean()),
                "Recall@10 Lower 95% CI": float(rec_lo),
                "Recall@10 Upper 95% CI": float(rec_hi),
            }
        )

    meta = {
        "dataset": dataset_label,
        "banner_prefix": "Public PISA lysate" if dataset_label == "Lysate" else "Public PISA cell",
        "n_compounds": n_compounds,
        "n_targets": n_targets,
        "max_diff": max_diff,
    }
    return pd.DataFrame(rows), meta


def plot_metric_panel(
    ax: plt.Axes,
    df: pd.DataFrame,
    metric: str,
    show_xlabel: bool,
) -> None:
    """Plot one weight-sensitivity curve panel with uncertainty band."""
    x = df["Thermal Weight (w)"].to_numpy(dtype=float)

    if metric == "AUROC":
        y = df["Median AUROC"].to_numpy(dtype=float)
        lo = df["Q1 AUROC"].to_numpy(dtype=float)
        hi = df["Q3 AUROC"].to_numpy(dtype=float)
        ylabel = "Per-compound AUROC"
        title = "AUROC"
        ylim = (0.60, 1.02)
        yticks = [0.60, 0.70, 0.80, 0.90, 1.00]
        yticklabels = ["0.6", "0.7", "0.8", "0.9", "1.0"]
    elif metric == "Hit@10":
        y = df["Hit@10"].to_numpy(dtype=float) * 100.0
        lo = df["Hit@10 Lower 95% CI"].to_numpy(dtype=float) * 100.0
        hi = df["Hit@10 Upper 95% CI"].to_numpy(dtype=float) * 100.0
        ylabel = "Compounds with ≥1 target (%)"
        title = "Hit@10"
        ylim = (20.0, 102.0)
        yticks = [20, 40, 60, 80, 100]
        yticklabels = ["20", "40", "60", "80", "100"]
    elif metric == "Recall@10":
        y = df["Recall@10"].to_numpy(dtype=float) * 100.0
        lo = df["Recall@10 Lower 95% CI"].to_numpy(dtype=float) * 100.0
        hi = df["Recall@10 Upper 95% CI"].to_numpy(dtype=float) * 100.0
        ylabel = "Known targets retrieved (%)"
        title = "Recall@10"
        ylim = (20.0, 102.0)
        yticks = [20, 40, 60, 80, 100]
        yticklabels = ["20", "40", "60", "80", "100"]
    else:
        raise ValueError(f"Unsupported metric: {metric}")

    # Subtle horizontal gridlines matching Fig. 2
    ax.grid(axis="y", color="#DCE2E5", lw=0.5, ls=":", zorder=1)
    ax.set_axisbelow(True)

    # Vertical dashed reference at default equal weight w = 0.5
    ax.axvline(0.5, color="#87949C", ls="--", lw=0.85, zorder=2)

    # Horizontal dotted reference line at thermal-only baseline (w = 1.0)
    ax.axhline(y[-1], color=colors.THERMAL_P, ls=":", lw=0.85, alpha=0.75, zorder=2)

    # Uncertainty ribbon (IQR for AUROC; 95% bootstrap CI for Hit@10 and Recall@10)
    ax.fill_between(x, lo, hi, color=colors.TIDPC, alpha=0.14, linewidth=0, zorder=3)

    # Connecting line across full 0.0-1.0 spectrum
    ax.plot(x, y, color=colors.TIDPC, lw=1.55, zorder=5)

    # Interior integrated weights (w in [0.1, 0.9], excluding default 0.5)
    interior = (x > 0.0) & (x < 1.0) & (~np.isclose(x, 0.5))
    ax.plot(
        x[interior],
        y[interior],
        linestyle="none",
        marker="o",
        ms=3.4,
        color=colors.TIDPC,
        markeredgecolor="white",
        markeredgewidth=0.45,
        zorder=6,
    )

    # Single-modality endpoints: w = 0.0 (DWPR only) and w = 1.0 (BH-adj. P only)
    ax.plot(
        [x[0]],
        [y[0]],
        linestyle="none",
        marker="s",
        ms=4.1,
        color=colors.DISEASE,
        markeredgecolor="white",
        markeredgewidth=0.55,
        zorder=7,
    )
    ax.plot(
        [x[-1]],
        [y[-1]],
        linestyle="none",
        marker="s",
        ms=4.1,
        color=colors.THERMAL_P,
        markeredgecolor="white",
        markeredgewidth=0.55,
        zorder=7,
    )

    # Default equal-weight TIDPC (w = 0.5) highlighted as diamond
    idx_mid = int(np.where(np.isclose(x, 0.5))[0][0])
    ax.plot(
        [x[idx_mid]],
        [y[idx_mid]],
        linestyle="none",
        marker="D",
        ms=4.9,
        color=colors.TIDPC,
        markeredgecolor="white",
        markeredgewidth=0.65,
        zorder=8,
    )

    ax.set_xlim(-0.05, 1.05)
    ax.set_xticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax.set_xticklabels(["0.0", "0.2", "0.4", "0.6", "0.8", "1.0"])
    ax.set_xticks([0.1, 0.3, 0.5, 0.7, 0.9], minor=True)
    ax.tick_params(axis="x", which="minor", length=1.6, width=0.6, color="#5A6670")
    ax.tick_params(axis="both", which="major", labelsize=6.0, pad=2.0, length=2.4, width=0.7)

    ax.set_ylim(*ylim)
    ax.set_yticks(yticks)
    ax.set_yticklabels(yticklabels)

    ax.set_ylabel(ylabel, fontsize=6.5, color=colors.INK, labelpad=3.0)
    if show_xlabel:
        ax.set_xlabel("Thermal evidence weight (w)", fontsize=6.5, color=colors.INK, labelpad=3.0)
    ax.set_title(title, fontsize=7.2, fontweight="bold", color=colors.INK, pad=5.5)

    ax.spines["right"].set_visible(False)
    ax.spines["top"].set_visible(False)
    ax.spines["left"].set_linewidth(0.75)
    ax.spines["bottom"].set_linewidth(0.75)
    ax.spines["left"].set_color(colors.INK)
    ax.spines["bottom"].set_color(colors.INK)


def build_figure(lysate_df: pd.DataFrame, lysate_meta: dict, cell_df: pd.DataFrame, cell_meta: dict) -> None:
    """Render Supplementary Fig. S2 and export SVG, PNG, TIFF (plus QA PDF)."""
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "Liberation Sans", "DejaVu Sans", "sans-serif"],
            "font.size": 6.5,
            "axes.edgecolor": colors.INK,
            "text.color": colors.INK,
            "xtick.color": colors.INK,
            "ytick.color": colors.INK,
            "svg.fonttype": "none",
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "savefig.facecolor": "white",
        }
    )

    fig = plt.figure(figsize=(183 / 25.4, 130 / 25.4), dpi=300)
    gs = fig.add_gridspec(
        2,
        3,
        left=0.085,
        right=0.985,
        bottom=0.080,
        top=0.815,
        wspace=0.34,
        hspace=0.66,
    )

    cohorts = [(lysate_df, lysate_meta), (cell_df, cell_meta)]
    metrics = ["AUROC", "Hit@10", "Recall@10"]
    axes_grid: list[list[plt.Axes]] = []

    for r_idx, (cdf, meta) in enumerate(cohorts):
        row_axes = []
        for c_idx, metric in enumerate(metrics):
            ax = fig.add_subplot(gs[r_idx, c_idx])
            plot_metric_panel(ax, cdf, metric, show_xlabel=True)
            row_axes.append(ax)
        axes_grid.append(row_axes)

    # Draw once before reading final axes positions for banners and panel letters
    fig.canvas.draw()

    # Row banners centred over the three plot panels (exact Fig. 2 header style)
    left_edge = axes_grid[0][0].get_position().x0
    right_edge = axes_grid[0][2].get_position().x1
    center_x = 0.5 * (left_edge + right_edge)

    for r_idx, (_, meta) in enumerate(cohorts):
        y_top = axes_grid[r_idx][0].get_position().y1
        banner = (
            f"{meta['banner_prefix']}  |  "
            f"{meta['n_compounds']} compounds · {meta['n_targets']} annotated target pairs"
        )
        fig.text(
            center_x,
            y_top + 0.068,
            banner,
            fontsize=7.3,
            fontweight="bold",
            ha="center",
            va="bottom",
            color=colors.INK,
        )

    # Panel letters a-f attached to each Axes so panel-alignment audit verifies anchors
    letters = ["a", "b", "c", "d", "e", "f"]
    for idx, ax in enumerate([ax for row in axes_grid for ax in row]):
        ax.text(
            -0.21,
            1.055,
            letters[idx],
            transform=ax.transAxes,
            fontsize=9.0,
            fontweight="bold",
            ha="left",
            va="bottom",
            color=colors.INK,
        )

    # Shared top legend (single clean row)
    legend_handles = [
        Line2D(
            [0], [0],
            color=colors.DISEASE, lw=0, marker="s", ms=4.3,
            markeredgecolor="white", markeredgewidth=0.5,
            label="DWPR only (w = 0.0)",
        ),
        Line2D(
            [0], [0],
            color=colors.TIDPC, lw=1.55, marker="o", ms=3.6,
            markeredgecolor="white", markeredgewidth=0.45,
            label="Integrated (w = 0.1–0.9)",
        ),
        Line2D(
            [0], [0],
            color=colors.TIDPC, lw=0, marker="D", ms=4.9,
            markeredgecolor="white", markeredgewidth=0.6,
            label="Default TIDPC (w = 0.5)",
        ),
        Line2D(
            [0], [0],
            color=colors.THERMAL_P, lw=0.95, ls=":", marker="s", ms=4.3,
            markeredgecolor="white", markeredgewidth=0.5,
            label="BH-adj. P only (w = 1.0)",
        ),
        Patch(
            facecolor=colors.TIDPC, alpha=0.18, edgecolor="none",
            label="IQR (a,d) / 95% bootstrap CI (b,c,e,f)",
        ),
    ]
    fig.legend(
        handles=legend_handles,
        loc="upper center",
        bbox_to_anchor=(0.50, 0.985),
        ncol=5,
        fontsize=5.9,
        columnspacing=1.15,
        handlelength=1.55,
        handletextpad=0.45,
        frameon=False,
    )

    # Mandatory render-time panel alignment gate before exporting
    QA_DIR.mkdir(parents=True, exist_ok=True)
    require_matplotlib_panel_alignment(
        fig,
        json_out=str(QA_DIR / "FigS2_weight_sensitivity.alignment.json"),
        overlay_svg=str(QA_DIR / "FigS2_weight_sensitivity.alignment.svg"),
        tolerance_pt=1.5,
        gutter_tolerance_pt=1.5,
        require_panel_labels=True,
        strict=True,
    )

    out_stem = FIG2_DIR / "FigS2_weight_sensitivity"
    svg_path = out_stem.with_suffix(".svg")
    png_path = out_stem.with_suffix(".png")
    tiff_path = out_stem.with_suffix(".tiff")
    qa_pdf_path = QA_DIR / "FigS2_weight_sensitivity.pdf"

    fig.savefig(svg_path, facecolor="white")
    fig.savefig(png_path, dpi=600, facecolor="white")
    fig.savefig(qa_pdf_path, facecolor="white")
    plt.close(fig)

    # Export 600-DPI LZW-compressed RGB TIFF directly from the rendered 600-DPI PNG
    with Image.open(png_path) as im:
        rgb = im.convert("RGB")
        rgb.save(tiff_path, format="TIFF", compression="tiff_lzw", dpi=(600, 600))

    print(f"[Info] Saved {svg_path.name}, {png_path.name}, {tiff_path.name}")


def update_workbook(summary_df: pd.DataFrame) -> None:
    """Insert S7_Weight_sensitivity into Supplementary_Tables_S1_S9.xlsx and shift S7-S9 -> S8-S10."""
    QA_DIR.mkdir(parents=True, exist_ok=True)
    backup_path = QA_DIR / "Supplementary_Tables_S1_S9_before_S7_insert.xlsx"
    if not backup_path.exists():
        shutil.copy2(WORKBOOK_PATH, backup_path)

    # Always build cleanly from the pre-insertion backup so reruns are idempotent
    wb = openpyxl.load_workbook(backup_path)

    expected_old = [
        "S1_Cohorts",
        "S2_Compounds",
        "S3_Targets",
        "S4_Methods",
        "S5_AUC_tests",
        "S6_Retrieval",
        "S7_H2H_coverage",
        "S8_H2H_summary",
        "S9_H2H_paired",
    ]
    if wb.sheetnames != expected_old:
        raise ValueError(f"Unexpected sheetnames in backup workbook: {wb.sheetnames}")

    # Snapshot original values of all 9 sheets for post-save integrity verification
    orig_snapshots = {}
    for sname in expected_old:
        ws = wb[sname]
        orig_snapshots[sname] = [
            [ws.cell(r, c).value for c in range(1, ws.max_column + 1)]
            for r in range(1, ws.max_row + 1)
        ]

    # Rename S7-S9 -> S8-S10 in reverse order and update Row-1 titles
    renames = [
        ("S9_H2H_paired", "S10_H2H_paired", "Supplementary Table S9.", "Supplementary Table S10."),
        ("S8_H2H_summary", "S9_H2H_summary", "Supplementary Table S8.", "Supplementary Table S9."),
        ("S7_H2H_coverage", "S8_H2H_coverage", "Supplementary Table S7.", "Supplementary Table S8."),
    ]
    for old_name, new_name, old_prefix, new_prefix in renames:
        ws = wb[old_name]
        ws.title = new_name
        title_val = str(ws.cell(1, 1).value or "")
        if not title_val.startswith(old_prefix):
            raise ValueError(f"Unexpected A1 title in {old_name}: {title_val!r}")
        ws.cell(1, 1).value = new_prefix + title_val[len(old_prefix):]

    # Create S7_Weight_sensitivity at index 6 (between S6_Retrieval and S8_H2H_coverage)
    ws_ref = wb["S6_Retrieval"]
    ws = wb.create_sheet(title="S7_Weight_sensitivity", index=6)
    ws.freeze_panes = "A6"

    cols = list(summary_df.columns)
    n_cols = len(cols)
    last_col_letter = get_column_letter(n_cols)

    # Row 1: Title
    ws.cell(1, 1, "Supplementary Table S7. Sensitivity of TIDPC performance to thermal-evidence weight.")
    ws.merge_cells(f"A1:{last_col_letter}1")
    ws.cell(1, 1).font = copy(ws_ref.cell(1, 1).font)
    ws.cell(1, 1).alignment = copy(ws_ref.cell(1, 1).alignment)
    ws.row_dimensions[1].height = 18.0

    # Row 2: Description
    ws.cell(
        2,
        1,
        "Per-compound AUROC (median and IQR) and shortlist retrieval at K = 10 "
        "(Hit@10 and Recall@10 with 95% bootstrap CIs) across w = 0.0–1.0 in public "
        "PISA lysate (n = 50) and intact-cell (n = 66) cohorts; Supplementary Fig. S2.",
    )
    ws.merge_cells(f"A2:{last_col_letter}2")
    ws.cell(2, 1).font = copy(ws_ref.cell(2, 1).font)
    ws.cell(2, 1).alignment = Alignment(horizontal="left", vertical="top", wrap_text=True)
    ws.row_dimensions[2].height = 36.0

    # Rows 3-4: Spacer rows matching S1-S6
    ws.row_dimensions[3].height = 18.0
    ws.row_dimensions[4].height = 18.0

    # Row 5: Header row matching S6_Retrieval exact fill & font
    hdr_font = copy(ws_ref.cell(5, 1).font)
    hdr_fill = copy(ws_ref.cell(5, 1).fill)
    hdr_align = Alignment(horizontal="center", vertical="center", wrap_text=True)
    ws.row_dimensions[5].height = 42.0

    col_widths = {
        "Dataset": 14.0,
        "Thermal Weight (w)": 18.0,
        "Network Weight (1-w)": 19.0,
        "Setting": 18.0,
        "N Compounds": 15.0,
        "Median AUROC": 16.0,
        "Q1 AUROC": 14.0,
        "Q3 AUROC": 14.0,
        "Hit@10": 14.0,
        "Hit@10 Lower 95% CI": 19.0,
        "Hit@10 Upper 95% CI": 19.0,
        "Recall@10": 14.0,
        "Recall@10 Lower 95% CI": 20.0,
        "Recall@10 Upper 95% CI": 20.0,
    }
    col_formats = {
        "Dataset": "General",
        "Thermal Weight (w)": "0.0",
        "Network Weight (1-w)": "0.0",
        "Setting": "General",
        "N Compounds": "0",
        "Median AUROC": "0.000",
        "Q1 AUROC": "0.000",
        "Q3 AUROC": "0.000",
        "Hit@10": "0.0%",
        "Hit@10 Lower 95% CI": "0.0%",
        "Hit@10 Upper 95% CI": "0.0%",
        "Recall@10": "0.0%",
        "Recall@10 Lower 95% CI": "0.0%",
        "Recall@10 Upper 95% CI": "0.0%",
    }

    for c_idx, col_name in enumerate(cols, start=1):
        cell = ws.cell(5, c_idx, col_name)
        cell.font = copy(hdr_font)
        cell.fill = copy(hdr_fill)
        cell.alignment = hdr_align
        ws.column_dimensions[get_column_letter(c_idx)].width = col_widths[col_name]

    # Data rows (Rows 6..27)
    data_font = Font(name="Arial", size=10, bold=False)
    default_fill = PatternFill(fill_type="solid", start_color="FFE8F2F2", end_color="FFE8F2F2")
    default_font = Font(name="Arial", size=10, bold=True)

    for r_offset, row in enumerate(summary_df.itertuples(index=False), start=6):
        ws.row_dimensions[r_offset].height = 18.0
        is_default = (row.Setting == "TIDPC (default)")
        for c_idx, (col_name, val) in enumerate(zip(cols, row), start=1):
            cell = ws.cell(r_offset, c_idx, val)
            cell.font = copy(default_font if is_default else data_font)
            if is_default:
                cell.fill = copy(default_fill)
            cell.number_format = col_formats[col_name]
            if col_name in ("Dataset", "Setting"):
                cell.alignment = Alignment(horizontal="left", vertical="center")
            else:
                cell.alignment = Alignment(horizontal="right", vertical="center")

    # Footnotes after one blank separator row (matching S6_Retrieval)
    notes = [
        "Weighted consensus score is defined within each compound as S(w) = w × s_t + (1 − w) × s_d, "
        "where s_t and s_d are independently min–max-normalised −log10(BH-adjusted P) and "
        "ln(1 + 1000 × DWPR), respectively. Candidate pools (BH-adjusted P < 0.05) and target "
        "annotations match Fig. 2a–f and Supplementary Tables S1–S6.",
        "w = 0.0 corresponds to disease-weighted PageRank (DWPR) alone; w = 0.5 (shaded) is the "
        "uncalibrated equal-weight TIDPC default; w = 1.0 corresponds to ranking by BH-adjusted P "
        "alone. Ties receive half credit in AUROC and average occupied ranks in Hit@10 and Recall@10.",
        "95% percentile CIs for Hit@10 and Recall@10 use 2,000 paired compound-level bootstrap "
        "resamples (seed 42) shared across weights within each dataset. Sources: "
        "Benchmark_Public_PISA_lysate and Benchmark_Public_PISA_cell "
        "Benchmark_Candidates_With_Consensus_Metrics.csv.",
    ]
    note_start = 6 + len(summary_df) + 1
    note_font = Font(name="Arial", size=9.5, italic=False, color="FF303C45")
    for idx, note in enumerate(notes):
        r = note_start + idx
        ws.cell(r, 1, note)
        ws.merge_cells(f"A{r}:{last_col_letter}{r}")
        ws.cell(r, 1).font = note_font
        ws.cell(r, 1).alignment = Alignment(horizontal="left", vertical="top", wrap_text=True)
        ws.row_dimensions[r].height = 28.0

    wb.save(WORKBOOK_PATH)

    # Read-back verification across all 10 sheets
    wb_check = openpyxl.load_workbook(WORKBOOK_PATH, data_only=False)
    expected_new = [
        "S1_Cohorts",
        "S2_Compounds",
        "S3_Targets",
        "S4_Methods",
        "S5_AUC_tests",
        "S6_Retrieval",
        "S7_Weight_sensitivity",
        "S8_H2H_coverage",
        "S9_H2H_summary",
        "S10_H2H_paired",
    ]
    if wb_check.sheetnames != expected_new:
        raise RuntimeError(f"Post-save sheet mismatch: {wb_check.sheetnames}")

    # Verify S1-S6 untouched and S8-S10 data rows untouched
    mapping = [
        ("S1_Cohorts", "S1_Cohorts", False),
        ("S2_Compounds", "S2_Compounds", False),
        ("S3_Targets", "S3_Targets", False),
        ("S4_Methods", "S4_Methods", False),
        ("S5_AUC_tests", "S5_AUC_tests", False),
        ("S6_Retrieval", "S6_Retrieval", False),
        ("S7_H2H_coverage", "S8_H2H_coverage", True),
        ("S8_H2H_summary", "S9_H2H_summary", True),
        ("S9_H2H_paired", "S10_H2H_paired", True),
    ]
    for old_s, new_s, title_changed in mapping:
        ws_v = wb_check[new_s]
        old_rows = orig_snapshots[old_s]
        for r_i, old_row in enumerate(old_rows, start=1):
            for c_i, old_val in enumerate(old_row, start=1):
                new_val = ws_v.cell(r_i, c_i).value
                if title_changed and r_i == 1 and c_i == 1:
                    continue
                if isinstance(old_val, (int, float)) and isinstance(new_val, (int, float)) and not isinstance(old_val, bool):
                    if not np.isclose(float(new_val), float(old_val), rtol=1e-14, atol=1e-15):
                        raise RuntimeError(
                            f"Cell altered in {new_s} R{r_i}C{c_i}: {old_val!r} -> {new_val!r}"
                        )
                elif new_val != old_val:
                    raise RuntimeError(
                        f"Cell altered in {new_s} R{r_i}C{c_i}: {old_val!r} -> {new_val!r}"
                    )

    # Verify S7_Weight_sensitivity data rows
    ws_s7 = wb_check["S7_Weight_sensitivity"]
    if ws_s7.max_row < 6 + len(summary_df) - 1:
        raise RuntimeError("S7_Weight_sensitivity row count mismatch")
    for r_offset, row in enumerate(summary_df.itertuples(index=False), start=6):
        for c_idx, expected_val in enumerate(row, start=1):
            actual_val = ws_s7.cell(r_offset, c_idx).value
            if isinstance(expected_val, float):
                if not np.isclose(actual_val, expected_val, rtol=0, atol=1e-12):
                    raise RuntimeError(f"S7 mismatch at R{r_offset}C{c_idx}: {actual_val} vs {expected_val}")
            elif actual_val != expected_val:
                raise RuntimeError(f"S7 mismatch at R{r_offset}C{c_idx}: {actual_val!r} vs {expected_val!r}")
    wb_check.close()
    print(f"[Info] Verified all 10 sheets in {WORKBOOK_PATH.name}")


def main() -> None:
    lysate_df, lysate_meta = evaluate_cohort(LYSATE_CSV, "Lysate")
    cell_df, cell_meta = evaluate_cohort(CELL_CSV, "Cell")
    summary_df = pd.concat([lysate_df, cell_df], ignore_index=True)

    QA_DIR.mkdir(parents=True, exist_ok=True)
    summary_df.to_csv(QA_DIR / "FigS2_weight_sensitivity_source.csv", index=False)

    build_figure(lysate_df, lysate_meta, cell_df, cell_meta)
    update_workbook(summary_df)


if __name__ == "__main__":
    main()
