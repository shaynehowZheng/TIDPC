#!/usr/bin/env python3
"""Top-10 retrieval (Hit@10 and Recall@10) for Section 3 disease-context controls.

Computes compound-level and run-level Hit@10 and Recall@10, 2,000-resample
compound-level paired bootstrap 95% CIs (seed 42), and paired statistical tests
for:
  1) Disease-layer ablation (Thermal + PPI vs TIDPC)
  2) Random-disease controls (50-disease mean vs Assigned context)

Directly uses existing Benchmark_Candidates_With_Consensus_Metrics.csv,
Random_Disease_Control_Summary.csv and Random_Disease_Control_AUC_ByTask.csv
outputs after exact mathematical verification against the frozen AUROCs.

Outputs:
  - results/figures/fig3/FigS3_disease_context_retrieval.{svg,png,tiff}
  - Updates results/figures/fig3/Supplementary_Tables_S10_S12.xlsx in place,
    appending Hit@10 and Recall@10 columns/statistics and renumbering internal
    tables from S10-S12 to S11-S13.
"""

from __future__ import annotations

import shutil
import sys
from copy import copy
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import to_rgba
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
import numpy as np
import openpyxl
from openpyxl.styles import Alignment, Font
from openpyxl.utils import get_column_letter
import pandas as pd
from PIL import Image
from scipy.stats import wilcoxon

ROOT = Path(__file__).resolve().parents[1]
FIG3_DIR = ROOT / "results/figures/fig3"
UNSUP_DIR = ROOT / "results/unsupervised_analysis"
LYSATE_CSV = UNSUP_DIR / "Benchmark_Public_PISA_lysate/Benchmark_Candidates_With_Consensus_Metrics.csv"
CELL_CSV = UNSUP_DIR / "Benchmark_Public_PISA_cell/Benchmark_Candidates_With_Consensus_Metrics.csv"
RANDOM_SUMMARY_CSV = UNSUP_DIR / "Random_Disease_Control_Summary.csv"
RANDOM_AUC_CSV = UNSUP_DIR / "Random_Disease_Control_AUC_ByTask.csv"
WORKBOOK_SRC_PATH = FIG3_DIR / "Supplementary_Tables_S10_S12.xlsx"
WORKBOOK_PATH = FIG3_DIR / "Supplementary_Tables_S11_S13.xlsx"
QA_DIR = ROOT / "artifacts/figS3_disease_context_retrieval_qa"

sys.path.insert(0, str(Path(__file__).resolve().parent))
import figure_palette as colors  # noqa: E402

SKILL_SCRIPTS = Path.home() / ".gemini/config/plugins/nature-skills/skills/nature-figure/scripts"
if SKILL_SCRIPTS.is_dir():
    sys.path.insert(0, str(SKILL_SCRIPTS))
from audit_panel_alignment import require_matplotlib_panel_alignment  # noqa: E402

N_BOOT = 2000
RNG_SEED = 42
SHORTLIST_K = 10


def minmax_higher_better(values: np.ndarray) -> np.ndarray:
    arr = np.asarray(values, dtype=float)
    lo, hi = float(arr.min()), float(arr.max())
    if hi <= lo:
        return np.full_like(arr, 0.5)
    return (arr - lo) / (hi - lo)


def bh_adjust(p_values: list[float]) -> list[float]:
    p = np.asarray(p_values, dtype=float)
    order = np.argsort(p)
    ranked = p[order] * len(p) / np.arange(1, len(p) + 1)
    ranked = np.minimum.accumulate(ranked[::-1])[::-1]
    out = np.empty_like(p)
    out[order] = np.minimum(ranked, 1.0)
    return [float(x) for x in out]


def fmt_q(q: float) -> str:
    if q < 0.001:
        return f"q = {q:.1e}".replace("e-0", "e-")
    if q < 0.01:
        return f"q = {q:.4f}"
    if q < 0.05:
        return f"q = {q:.3f}"
    return f"q = {q:.2f}"


def compute_all_tables(backup_wb_path: Path) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, dict]:
    """Compute verified Hit@10 and Recall@10 tables aligned 1:1 with S10-S12."""
    wb_orig = openpyxl.load_workbook(backup_wb_path, read_only=True, data_only=False)
    ws10 = wb_orig["S10"]
    s10_rows = [r for r in ws10.iter_rows(min_row=6, max_row=121, values_only=True)]
    s10_df = pd.DataFrame(
        s10_rows,
        columns=[
            "Dataset",
            "Compound",
            "Thermal + PPI AUROC",
            "TIDPC AUROC",
            "Ablation difference",
            "Mean random AUROC",
            "Random difference",
            "Random percentile",
        ],
    )

    ws11 = wb_orig["S11"]
    s11_rows = [r for r in ws11.iter_rows(min_row=6, max_row=5921, values_only=True)]
    s11_df = pd.DataFrame(
        s11_rows,
        columns=["Dataset", "Compound", "Condition", "Disease context", "TIDPC AUROC"],
    )

    ws12 = wb_orig["S12"]
    s12_rows = [r for r in ws12.iter_rows(min_row=6, max_row=9, values_only=True)]
    s12_orig_df = pd.DataFrame(
        s12_rows,
        columns=[
            "Evaluation",
            "Dataset",
            "N Compounds",
            "N Nonzero Pairs",
            "N Improved",
            "Median Paired Difference",
            "P Value",
            "Q Value BH",
        ],
    )
    wb_orig.close()

    # 1. Compute run-level Hit@10 and Recall@10 from Random_Disease_Control_Summary.csv
    s_df = pd.read_csv(RANDOM_SUMMARY_CSV, low_memory=False)
    a_df = pd.read_csv(RANDOM_AUC_CSV, low_memory=False)

    run_records = []
    for (drug, cond, tid), grp in s_df.groupby(["Drug_ID", "Condition", "task_id"], dropna=False):
        ranks = grp["TIDPC_Rank"].to_numpy(dtype=float)
        n_cand = float(grp["Total_Candidates"].iloc[0])
        k = len(ranks)
        implied_auc = float((np.sum(n_cand - ranks) - k * (k - 1) / 2.0) / (k * (n_cand - k)))
        near_10 = bool(np.any((ranks >= 7.0) & (ranks <= 12.0)))
        run_records.append(
            {
                "Drug_ID": drug,
                "Condition": cond,
                "task_id": tid,
                "implied_auc": implied_auc,
                "near_10": near_10,
                "TIDPC Hit@10": float(np.any(ranks <= SHORTLIST_K)),
                "TIDPC Recall@10": float(np.mean(ranks <= SHORTLIST_K)),
            }
        )
    run_df = pd.DataFrame(run_records)
    runs = a_df.merge(run_df, on=["Drug_ID", "Condition", "task_id"], validate="one_to_one")
    if len(runs) != 5916:
        raise RuntimeError(f"Expected 5,916 random-control runs, got {len(runs)}")

    # Verify tie-safety around rank 10
    auc_diff = (runs["implied_auc"] - runs["TIDPC_ROC_AUC"]).abs()
    tied_near_10 = int(((auc_diff > 1e-12) & runs["near_10"]).sum())
    if tied_near_10 != 0:
        raise RuntimeError(f"Found {tied_near_10} tied runs near rank 10; cannot use min-rank shortcut")

    runs["Dataset"] = runs["Source"].map({"Public PISA lysate": "Lysate", "Public PISA cell": "Cell"})
    runs["Cond_S11"] = runs["Condition"].map({"True Disease": "Assigned", "Random Disease": "Random"})

    # Merge onto S11 preserving exact row order
    s11_aug = s11_df.merge(
        runs[["Dataset", "Compound", "Cond_S11", "Disease_Context", "TIDPC_ROC_AUC", "TIDPC Hit@10", "TIDPC Recall@10"]],
        left_on=["Dataset", "Compound", "Condition", "Disease context"],
        right_on=["Dataset", "Compound", "Cond_S11", "Disease_Context"],
        how="left",
        validate="one_to_one",
    )
    if s11_aug["TIDPC Hit@10"].isna().any():
        raise RuntimeError("Missing run-level Hit@10 after S11 merge")
    max_s11_auc_diff = float((s11_aug["TIDPC AUROC"] - s11_aug["TIDPC_ROC_AUC"]).abs().max())
    if max_s11_auc_diff > 1e-12:
        raise RuntimeError(f"S11 AUROC mismatch: {max_s11_auc_diff:.3e}")
    s12_final_df = s11_aug[
        ["Dataset", "Compound", "Condition", "Disease context", "TIDPC AUROC", "TIDPC Hit@10", "TIDPC Recall@10"]
    ].copy()

    # 2. Compute compound-level disease-layer ablation (Thermal + PPI vs TIDPC)
    ab_records = []
    for ds, csv_path in [("Lysate", LYSATE_CSV), ("Cell", CELL_CSV)]:
        cand = pd.read_csv(csv_path, low_memory=False)
        for drug_id, grp in cand.groupby("Drug_ID", sort=True):
            y = grp["Is_True_Target"].to_numpy(dtype=int)
            if not (0 < y.sum() < len(y)):
                continue
            st = minmax_higher_better(grp["log10_adjp"].to_numpy(dtype=float))
            sp = minmax_higher_better(grp["HitPPI_PageRank"].to_numpy(dtype=float))
            sd = minmax_higher_better(grp["DiseaseWeighted_PageRank"].to_numpy(dtype=float))
            s_ppi = 0.5 * st + 0.5 * sp
            s_tid = 0.5 * st + 0.5 * sd
            rk_ppi = pd.Series(s_ppi).rank(ascending=False, method="average").to_numpy(dtype=float)
            rk_tid = pd.Series(s_tid).rank(ascending=False, method="average").to_numpy(dtype=float)
            ab_records.append(
                {
                    "Dataset": ds,
                    "Compound": grp["Compound"].iloc[0],
                    "Thermal + PPI Hit@10": float(np.any(rk_ppi[y == 1] <= SHORTLIST_K)),
                    "TIDPC Hit@10": float(np.any(rk_tid[y == 1] <= SHORTLIST_K)),
                    "Thermal + PPI Recall@10": float(np.mean(rk_ppi[y == 1] <= SHORTLIST_K)),
                    "TIDPC Recall@10": float(np.mean(rk_tid[y == 1] <= SHORTLIST_K)),
                }
            )
    ab_df = pd.DataFrame(ab_records)

    asg_df = (
        s12_final_df[s12_final_df["Condition"].eq("Assigned")][
            ["Dataset", "Compound", "TIDPC Hit@10", "TIDPC Recall@10"]
        ]
        .rename(columns={"TIDPC Hit@10": "asg_hit10", "TIDPC Recall@10": "asg_rec10"})
    )
    rnd_mean_df = (
        s12_final_df[s12_final_df["Condition"].eq("Random")]
        .groupby(["Dataset", "Compound"], as_index=False)[["TIDPC Hit@10", "TIDPC Recall@10"]]
        .mean()
        .rename(columns={"TIDPC Hit@10": "Mean random Hit@10", "TIDPC Recall@10": "Mean random Recall@10"})
    )

    s11_compound = (
        s10_df.merge(ab_df, on=["Dataset", "Compound"], validate="one_to_one")
        .merge(asg_df, on=["Dataset", "Compound"], validate="one_to_one")
        .merge(rnd_mean_df, on=["Dataset", "Compound"], validate="one_to_one")
    )
    if (s11_compound["TIDPC Hit@10"] - s11_compound["asg_hit10"]).abs().max() > 1e-12:
        raise RuntimeError("Assigned Hit@10 mismatch between candidate table and random summary")
    if (s11_compound["TIDPC Recall@10"] - s11_compound["asg_rec10"]).abs().max() > 1e-12:
        raise RuntimeError("Assigned Recall@10 mismatch between candidate table and random summary")

    s11_compound["Ablation Hit@10 difference"] = (
        s11_compound["TIDPC Hit@10"] - s11_compound["Thermal + PPI Hit@10"]
    )
    s11_compound["Random Hit@10 difference"] = (
        s11_compound["TIDPC Hit@10"] - s11_compound["Mean random Hit@10"]
    )
    s11_compound["Ablation Recall@10 difference"] = (
        s11_compound["TIDPC Recall@10"] - s11_compound["Thermal + PPI Recall@10"]
    )
    s11_compound["Random Recall@10 difference"] = (
        s11_compound["TIDPC Recall@10"] - s11_compound["Mean random Recall@10"]
    )

    s11_final_df = s11_compound[
        [
            "Dataset",
            "Compound",
            "Thermal + PPI AUROC",
            "TIDPC AUROC",
            "Ablation difference",
            "Mean random AUROC",
            "Random difference",
            "Random percentile",
            "Thermal + PPI Hit@10",
            "TIDPC Hit@10",
            "Ablation Hit@10 difference",
            "Mean random Hit@10",
            "Random Hit@10 difference",
            "Thermal + PPI Recall@10",
            "TIDPC Recall@10",
            "Ablation Recall@10 difference",
            "Mean random Recall@10",
            "Random Recall@10 difference",
        ]
    ].copy()

    # 3. Build 12-row paired statistical summary (S13) + plot summary dict
    boot_indices = {}
    for ds in ["Lysate", "Cell"]:
        n = int((s11_final_df["Dataset"] == ds).sum())
        rng = np.random.RandomState(RNG_SEED)
        boot_indices[ds] = rng.randint(0, n, size=(N_BOOT, n))

    stat_rows = []
    plot_stats = {}

    # Preserve existing 4 AUROC rows first (with median estimates added for completeness)
    for _, r in s12_orig_df.iterrows():
        ev, ds = r["Evaluation"], r["Dataset"]
        sub = s11_final_df[s11_final_df["Dataset"] == ds]
        ctrl_col = "Thermal + PPI AUROC" if ev == "Disease-layer ablation" else "Mean random AUROC"
        stat_rows.append(
            {
                "Evaluation": ev,
                "Metric": "AUROC",
                "Dataset": ds,
                "Test": "One-sided paired Wilcoxon",
                "N Compounds": int(r["N Compounds"]),
                "Control Estimate": float(sub[ctrl_col].median()),
                "Control Lower 95% CI": None,
                "Control Upper 95% CI": None,
                "TIDPC Estimate": float(sub["TIDPC AUROC"].median()),
                "TIDPC Lower 95% CI": None,
                "TIDPC Upper 95% CI": None,
                "N Nonzero Pairs": int(r["N Nonzero Pairs"]),
                "N Improved": int(r["N Improved"]),
                "N Declined": int(r["N Nonzero Pairs"]) - int(r["N Improved"]),
                "Paired Difference": float(r["Median Paired Difference"]),
                "Paired Diff Lower 95% CI": None,
                "Paired Diff Upper 95% CI": None,
                "P Value": float(r["P Value"]),
                "Q Value BH": float(r["Q Value BH"]),
            }
        )

    # Add 8 Hit@10 & Recall@10 rows (unified one-sided paired Wilcoxon; BH across Lysate & Cell)
    specs = [
        ("Disease-layer ablation", "Hit@10", "Thermal + PPI Hit@10", "TIDPC Hit@10"),
        ("Disease-layer ablation", "Recall@10", "Thermal + PPI Recall@10", "TIDPC Recall@10"),
        ("Random-disease controls", "Hit@10", "Mean random Hit@10", "TIDPC Hit@10"),
        ("Random-disease controls", "Recall@10", "Mean random Recall@10", "TIDPC Recall@10"),
    ]
    for ev, metric, ctrl_col, tid_col in specs:
        group_rows = []
        p_list = []
        for ds in ["Lysate", "Cell"]:
            sub = s11_final_df[s11_final_df["Dataset"] == ds].reset_index(drop=True)
            idx = boot_indices[ds]
            ctrl = sub[ctrl_col].to_numpy(dtype=float)
            tid = sub[tid_col].to_numpy(dtype=float)
            diff = tid - ctrl
            diff_r = np.round(diff, 12)

            c_lo, c_hi = np.percentile(ctrl[idx].mean(axis=1), [2.5, 97.5])
            t_lo, t_hi = np.percentile(tid[idx].mean(axis=1), [2.5, 97.5])
            d_lo, d_hi = np.percentile(diff[idx].mean(axis=1), [2.5, 97.5])

            n_imp = int(np.sum(diff_r > 0))
            n_dec = int(np.sum(diff_r < 0))
            n_nz = n_imp + n_dec

            test_name = "One-sided paired Wilcoxon"
            p_val = float(wilcoxon(diff_r[diff_r != 0], alternative="greater").pvalue) if n_nz > 0 else 1.0

            p_list.append(p_val)
            row_dict = {
                "Evaluation": ev,
                "Metric": metric,
                "Dataset": ds,
                "Test": test_name,
                "N Compounds": len(sub),
                "Control Estimate": float(ctrl.mean()),
                "Control Lower 95% CI": float(c_lo),
                "Control Upper 95% CI": float(c_hi),
                "TIDPC Estimate": float(tid.mean()),
                "TIDPC Lower 95% CI": float(t_lo),
                "TIDPC Upper 95% CI": float(t_hi),
                "N Nonzero Pairs": n_nz,
                "N Improved": n_imp,
                "N Declined": n_dec,
                "Paired Difference": float(diff.mean()),
                "Paired Diff Lower 95% CI": float(d_lo),
                "Paired Diff Upper 95% CI": float(d_hi),
                "P Value": p_val,
                "Q Value BH": np.nan,
            }
            group_rows.append(row_dict)

        q_list = bh_adjust(p_list)
        for row_dict, q_val in zip(group_rows, q_list):
            row_dict["Q Value BH"] = q_val
            stat_rows.append(row_dict)
            plot_stats[(ev, metric, row_dict["Dataset"])] = row_dict

    s13_final_df = pd.DataFrame(stat_rows)
    return s11_final_df, s12_final_df, s13_final_df, plot_stats


def plot_grouped_bar_panel(
    ax: plt.Axes,
    plot_stats: dict,
    evaluation: str,
    metric: str,
) -> None:
    """Plot Lysate and Cell grouped bars with 95% bootstrap CIs and q-value brackets."""
    x_centers = np.array([0.0, 1.0])
    width = 0.34
    datasets = ["Lysate", "Cell"]

    ctrl_color = colors.DEGREE
    tid_color = colors.TIDPC
    ctrl_fill = to_rgba(ctrl_color, 0.26)
    tid_fill = to_rgba(tid_color, 0.26)

    ax.grid(axis="y", color="#DCE2E5", lw=0.5, ls=":", zorder=1)
    ax.set_axisbelow(True)

    for i, ds in enumerate(datasets):
        st = plot_stats[(evaluation, metric, ds)]
        c_val = st["Control Estimate"] * 100.0
        c_lo = st["Control Lower 95% CI"] * 100.0
        c_hi = st["Control Upper 95% CI"] * 100.0
        t_val = st["TIDPC Estimate"] * 100.0
        t_lo = st["TIDPC Lower 95% CI"] * 100.0
        t_hi = st["TIDPC Upper 95% CI"] * 100.0

        xl = x_centers[i] - width / 2.0 - 0.02
        xr = x_centers[i] + width / 2.0 + 0.02

        ax.bar(
            xl,
            c_val,
            width=width,
            color=ctrl_fill,
            edgecolor=ctrl_color,
            linewidth=1.0,
            zorder=3,
        )
        ax.bar(
            xr,
            t_val,
            width=width,
            color=tid_fill,
            edgecolor=tid_color,
            linewidth=1.0,
            zorder=3,
        )

        ax.errorbar(
            xl,
            c_val,
            yerr=[[c_val - c_lo], [c_hi - c_val]],
            fmt="none",
            ecolor=colors.INK,
            elinewidth=0.85,
            capsize=2.3,
            capthick=0.8,
            zorder=5,
        )
        ax.errorbar(
            xr,
            t_val,
            yerr=[[t_val - t_lo], [t_hi - t_val]],
            fmt="none",
            ecolor=colors.INK,
            elinewidth=0.85,
            capsize=2.3,
            capthick=0.8,
            zorder=5,
        )

        # Clean numeric summary inside bottom of each bar (zero collision with error bars)
        ax.text(
            xl,
            5.5,
            f"{c_val:.1f}%",
            ha="center",
            va="bottom",
            fontsize=5.6,
            color=colors.INK,
            zorder=6,
        )
        ax.text(
            xr,
            5.5,
            f"{t_val:.1f}%",
            ha="center",
            va="bottom",
            fontsize=5.6,
            fontweight="bold",
            color="#195255",
            zorder=6,
        )

        # Bracket above highest upper CI
        top_ci = max(c_hi, t_hi)
        yb = top_ci + 4.5
        ax.plot([xl, xl, xr, xr], [yb - 2.0, yb, yb, yb - 2.0], color="#6B7880", lw=0.75, zorder=5)
        ax.text(
            x_centers[i],
            yb + 1.8,
            fmt_q(st["Q Value BH"]),
            ha="center",
            va="bottom",
            fontsize=5.6,
            color=colors.INK,
            zorder=6,
        )

    ax.set_xlim(-0.52, 1.52)
    ax.set_xticks(x_centers)
    ax.set_xticklabels(["Lysate\n(n = 50)", "Cell\n(n = 66)"])
    ax.tick_params(axis="both", labelsize=6.0, length=2.2, width=0.7, pad=2.0)

    ax.set_ylim(0, 114)
    ax.set_yticks([0, 20, 40, 60, 80, 100])
    ax.set_yticklabels(["0", "20", "40", "60", "80", "100"])
    ax.spines["left"].set_bounds(0, 100)
    ax.spines["right"].set_visible(False)
    ax.spines["top"].set_visible(False)
    ax.spines["left"].set_linewidth(0.75)
    ax.spines["bottom"].set_linewidth(0.75)

    ylabel = "Compounds with ≥1 target (%)" if metric == "Hit@10" else "Known targets retrieved (%)"
    ax.set_ylabel(ylabel, fontsize=6.4, color=colors.INK, labelpad=3.0)
    ax.set_title(metric, fontsize=7.2, fontweight="bold", color=colors.INK, pad=5.0)


def plot_paired_diff_panel(
    ax: plt.Axes,
    plot_stats: dict,
    evaluation: str,
) -> None:
    """Plot horizontal paired-difference point estimates + 95% bootstrap CIs."""
    items = [
        ("Lysate", "Hit@10", "Lysate\nHit@10"),
        ("Lysate", "Recall@10", "Lysate\nRecall@10"),
        ("Cell", "Hit@10", "Cell\nHit@10"),
        ("Cell", "Recall@10", "Cell\nRecall@10"),
    ]
    y_pos = np.array([3.0, 2.0, 0.8, -0.2])

    ax.grid(axis="x", color="#DCE2E5", lw=0.5, ls=":", zorder=1)
    ax.set_axisbelow(True)
    ax.axvline(0.0, color="#87949C", ls="--", lw=0.85, zorder=2)

    for y, (ds, metric, _) in zip(y_pos, items):
        st = plot_stats[(evaluation, metric, ds)]
        d = st["Paired Difference"] * 100.0
        lo = st["Paired Diff Lower 95% CI"] * 100.0
        hi = st["Paired Diff Upper 95% CI"] * 100.0
        sig = st["Q Value BH"] < 0.05
        pt_color = colors.TIDPC if sig else colors.SHARED

        ax.hlines(y, lo, hi, color=pt_color, lw=1.6, zorder=4)
        ax.plot([lo, hi], [y, y], linestyle="none", marker="|", ms=4.2, color=pt_color, mew=1.0, zorder=5)
        ax.plot(
            d,
            y,
            marker="D",
            ms=4.3,
            color=pt_color,
            markeredgecolor="white",
            markeredgewidth=0.55,
            zorder=6,
        )
        label_txt = f"+{d:.1f} ({st['N Improved']}↑/{st['N Declined']}↓)"
        ax.text(
            22.4,
            y,
            label_txt,
            ha="left",
            va="center",
            fontsize=5.5,
            color=colors.INK,
            zorder=6,
        )

    ax.set_xlim(-5.0, 38.5)
    ax.set_xticks([-5, 0, 5, 10, 15, 20])
    ax.set_xticklabels(["−5", "0", "5", "10", "15", "20"])
    ax.spines["bottom"].set_bounds(-5, 20)

    ax.set_ylim(-0.9, 3.7)
    ax.set_yticks(y_pos)
    ax.set_yticklabels([lbl for _, _, lbl in items])
    ax.tick_params(axis="both", labelsize=5.8, length=2.2, width=0.7, pad=2.0)

    ax.spines["right"].set_visible(False)
    ax.spines["top"].set_visible(False)
    ax.spines["left"].set_linewidth(0.75)
    ax.spines["bottom"].set_linewidth(0.75)

    xlabel = (
        "Paired Δ (TIDPC − Thermal + PPI, pp)"
        if evaluation == "Disease-layer ablation"
        else "Paired Δ (Assigned − Random, pp)"
    )
    ax.set_xlabel(xlabel, fontsize=6.1, color=colors.INK, labelpad=3.0)
    ax.set_title("Paired gain (↑/↓ compounds)", fontsize=7.0, fontweight="bold", color=colors.INK, pad=5.0)


def build_figure(plot_stats: dict) -> None:
    """Render Supplementary Fig. S3 and export SVG, PNG, TIFF (plus QA PDF)."""
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "Liberation Sans", "DejaVu Sans", "sans-serif"],
            "font.size": 6.4,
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

    fig = plt.figure(figsize=(183 / 25.4, 132 / 25.4), dpi=300)
    gs = fig.add_gridspec(
        2,
        3,
        left=0.075,
        right=0.985,
        bottom=0.085,
        top=0.815,
        wspace=0.45,
        hspace=0.64,
    )

    evaluations = [
        ("Disease-layer ablation", "Disease-layer ablation  |  Thermal + PPI vs TIDPC"),
        ("Random-disease controls", "Random-disease controls  |  50-disease random mean vs Assigned (TIDPC)"),
    ]
    axes_grid: list[list[plt.Axes]] = []

    for r_idx, (ev, _) in enumerate(evaluations):
        ax0 = fig.add_subplot(gs[r_idx, 0])
        ax1 = fig.add_subplot(gs[r_idx, 1])
        ax2 = fig.add_subplot(gs[r_idx, 2])
        plot_grouped_bar_panel(ax0, plot_stats, ev, "Hit@10")
        plot_grouped_bar_panel(ax1, plot_stats, ev, "Recall@10")
        plot_paired_diff_panel(ax2, plot_stats, ev)
        axes_grid.append([ax0, ax1, ax2])

    fig.canvas.draw()

    left_edge = axes_grid[0][0].get_position().x0
    right_edge = axes_grid[0][2].get_position().x1
    center_x = 0.5 * (left_edge + right_edge)

    for r_idx, (_, banner) in enumerate(evaluations):
        y_top = axes_grid[r_idx][0].get_position().y1
        fig.text(
            center_x,
            y_top + 0.066,
            banner,
            fontsize=7.3,
            fontweight="bold",
            ha="center",
            va="bottom",
            color=colors.INK,
        )

    # Divider line between Row 1 and Row 2 matching Fig. 3 style
    y_mid = 0.5 * (axes_grid[0][0].get_position().y0 + axes_grid[1][0].get_position().y1) + 0.025
    fig.add_artist(
        Line2D([0.025, 0.985], [y_mid, y_mid], transform=fig.transFigure, color="#D9E0E4", lw=0.7)
    )

    letters = ["a", "b", "c", "d", "e", "f"]
    for idx, ax in enumerate([ax for row in axes_grid for ax in row]):
        ax.text(
            -0.23,
            1.055,
            letters[idx],
            transform=ax.transAxes,
            fontsize=9.0,
            fontweight="bold",
            ha="left",
            va="bottom",
            color=colors.INK,
        )

    # Top shared legend
    legend_handles = [
        Patch(
            facecolor=to_rgba(colors.DEGREE, 0.26),
            edgecolor=colors.DEGREE,
            lw=1.0,
            label="Control: Thermal + PPI (a,b) / Random mean (d,e)",
        ),
        Patch(
            facecolor=to_rgba(colors.TIDPC, 0.26),
            edgecolor=colors.TIDPC,
            lw=1.0,
            label="TIDPC / Assigned context",
        ),
        Line2D(
            [0], [0],
            color=colors.TIDPC, lw=1.6, marker="D", ms=4.3,
            markeredgecolor="white", markeredgewidth=0.5,
            label="Paired Δ (q < 0.05)",
        ),
        Line2D(
            [0], [0],
            color=colors.SHARED, lw=1.6, marker="D", ms=4.3,
            markeredgecolor="white", markeredgewidth=0.5,
            label="Paired Δ (q ≥ 0.05)",
        ),
    ]
    fig.legend(
        handles=legend_handles,
        loc="upper center",
        bbox_to_anchor=(0.50, 0.985),
        ncol=4,
        fontsize=5.8,
        columnspacing=1.15,
        handlelength=1.45,
        handletextpad=0.45,
        frameon=False,
    )

    QA_DIR.mkdir(parents=True, exist_ok=True)
    require_matplotlib_panel_alignment(
        fig,
        json_out=str(QA_DIR / "FigS3_disease_context_retrieval.alignment.json"),
        overlay_svg=str(QA_DIR / "FigS3_disease_context_retrieval.alignment.svg"),
        tolerance_pt=1.5,
        gutter_tolerance_pt=1.5,
        require_panel_labels=True,
        strict=True,
    )

    out_stem = FIG3_DIR / "FigS3_disease_context_retrieval"
    svg_path = out_stem.with_suffix(".svg")
    png_path = out_stem.with_suffix(".png")
    tiff_path = out_stem.with_suffix(".tiff")
    qa_pdf_path = QA_DIR / "FigS3_disease_context_retrieval.pdf"

    fig.savefig(svg_path, facecolor="white")
    fig.savefig(png_path, dpi=600, facecolor="white")
    fig.savefig(qa_pdf_path, facecolor="white")
    plt.close(fig)

    with Image.open(png_path) as im:
        im.convert("RGB").save(tiff_path, format="TIFF", compression="tiff_lzw", dpi=(600, 600))

    print(f"[Info] Saved {svg_path.name}, {png_path.name}, {tiff_path.name}")


def write_sheet(
    wb: openpyxl.Workbook,
    name: str,
    title: str,
    description: str,
    df: pd.DataFrame,
    widths: dict[str, float],
    formats: dict[str, str],
    notes: list[str],
    ref_styles: dict,
    row_formats_override: dict[tuple[int, str], str] | None = None,
) -> None:
    """Create a publication-formatted worksheet matching existing S10-S12 styling."""
    ws = wb.create_sheet(title=name)
    ws.freeze_panes = "A6"
    cols = list(df.columns)
    n_cols = len(cols)
    last_col = get_column_letter(n_cols)

    ws.cell(1, 1, title)
    ws.merge_cells(f"A1:{last_col}1")
    ws.cell(1, 1).font = copy(ref_styles["title_font"])
    ws.cell(1, 1).alignment = Alignment(horizontal="left", vertical="center")
    ws.row_dimensions[1].height = 18.0

    ws.cell(2, 1, description)
    ws.merge_cells(f"A2:{last_col}2")
    ws.cell(2, 1).font = copy(ref_styles["desc_font"])
    ws.cell(2, 1).alignment = Alignment(horizontal="left", vertical="top", wrap_text=True)
    ws.row_dimensions[2].height = 36.0

    ws.row_dimensions[3].height = 18.0
    ws.row_dimensions[4].height = 18.0

    ws.row_dimensions[5].height = 42.0
    for c_idx, col_name in enumerate(cols, start=1):
        cell = ws.cell(5, c_idx, col_name)
        cell.font = copy(ref_styles["hdr_font"])
        cell.fill = copy(ref_styles["hdr_fill"])
        cell.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)
        ws.column_dimensions[get_column_letter(c_idx)].width = widths.get(col_name, 18.0)

    data_font = Font(name="Arial", size=10, bold=False)
    text_cols = {"Dataset", "Compound", "Condition", "Disease context", "Evaluation", "Metric", "Test"}

    for r_offset, row in enumerate(df.itertuples(index=False, name=None), start=6):
        ws.row_dimensions[r_offset].height = 18.0
        for c_idx, (col_name, val) in enumerate(zip(cols, row), start=1):
            if pd.isna(val):
                val = None
            cell = ws.cell(r_offset, c_idx, val)
            cell.font = data_font
            fmt = formats.get(col_name, "General")
            if row_formats_override and (r_offset, col_name) in row_formats_override:
                fmt = row_formats_override[(r_offset, col_name)]
            cell.number_format = fmt
            if col_name in text_cols:
                cell.alignment = Alignment(horizontal="left", vertical="center")
            else:
                cell.alignment = Alignment(horizontal="right", vertical="center")

    note_start = 6 + len(df) + 1
    note_font = Font(name="Arial", size=9.5, color="FF303C45")
    for idx, note in enumerate(notes):
        r = note_start + idx
        ws.cell(r, 1, note)
        ws.merge_cells(f"A{r}:{last_col}{r}")
        ws.cell(r, 1).font = note_font
        ws.cell(r, 1).alignment = Alignment(horizontal="left", vertical="top", wrap_text=True)
        ws.row_dimensions[r].height = 30.0


def update_workbook(
    backup_wb_path: Path,
    s11_df: pd.DataFrame,
    s12_df: pd.DataFrame,
    s13_df: pd.DataFrame,
) -> None:
    """Write updated S11-S13 workbook to Supplementary_Tables_S10_S12.xlsx and verify."""
    wb_ref = openpyxl.load_workbook(backup_wb_path)
    ws_ref = wb_ref["S10"]
    ref_styles = {
        "title_font": copy(ws_ref.cell(1, 1).font),
        "desc_font": copy(ws_ref.cell(2, 1).font),
        "hdr_font": copy(ws_ref.cell(5, 1).font),
        "hdr_fill": copy(ws_ref.cell(5, 1).fill),
    }
    wb_ref.close()

    wb = openpyxl.Workbook()
    wb.remove(wb.active)

    # S11: Compound-level disease-context evaluation (AUROC + Hit@10 + Recall@10)
    s11_widths = {
        "Dataset": 14.0,
        "Compound": 28.0,
        "Thermal + PPI AUROC": 19.0,
        "TIDPC AUROC": 15.0,
        "Ablation difference": 18.0,
        "Mean random AUROC": 19.0,
        "Random difference": 18.0,
        "Random percentile": 17.0,
        "Thermal + PPI Hit@10": 19.0,
        "TIDPC Hit@10": 15.0,
        "Ablation Hit@10 difference": 22.0,
        "Mean random Hit@10": 19.0,
        "Random Hit@10 difference": 22.0,
        "Thermal + PPI Recall@10": 21.0,
        "TIDPC Recall@10": 17.0,
        "Ablation Recall@10 difference": 24.0,
        "Mean random Recall@10": 21.0,
        "Random Recall@10 difference": 24.0,
    }
    s11_formats = {
        "Dataset": "General",
        "Compound": "General",
        "Thermal + PPI AUROC": "0.000",
        "TIDPC AUROC": "0.000",
        "Ablation difference": "0.000",
        "Mean random AUROC": "0.000",
        "Random difference": "0.000",
        "Random percentile": "0.0",
        "Thermal + PPI Hit@10": "0.0%",
        "TIDPC Hit@10": "0.0%",
        "Ablation Hit@10 difference": "0.0%",
        "Mean random Hit@10": "0.0%",
        "Random Hit@10 difference": "0.0%",
        "Thermal + PPI Recall@10": "0.0%",
        "TIDPC Recall@10": "0.0%",
        "Ablation Recall@10 difference": "0.0%",
        "Mean random Recall@10": "0.0%",
        "Random Recall@10 difference": "0.0%",
    }
    s11_notes = [
        "Thermal evidence is min–max-normalised −log10(BH-adjusted P) within each compound. TIDPC equally weights this evidence and min–max-normalised ln(1 + 1000 × DWPR). Candidate pools and target annotations are unchanged.",
        "Thermal + PPI equally integrates the same thermal evidence and PPI-only PageRank. Ablation differences equal TIDPC minus Thermal + PPI; Random differences equal assigned TIDPC minus the mean across 50 random disease contexts.",
        "Hit@10 equals 1 (100.0%) if at least one candidate-pool annotated target ranks ≤ 10 and 0 (0.0%) otherwise; Recall@10 is the fraction of candidate-pool annotated targets ranked ≤ 10. Average ranks are used for ties.",
        "Random percentile = 100 × fraction of random AUROCs not higher than the assigned AUROC, with ties within 1e-12 counted in full. Dataset and Compound link to S2 for disease context, and run-level values are in S12.",
    ]
    write_sheet(
        wb,
        "S11",
        "Supplementary Table S11. Compound-level disease-context evaluation.",
        "Disease-layer ablation and random-disease controls for AUROC, Hit@10 and Recall@10; Fig. 3b,c,e,f and Supplementary Fig. S3.",
        s11_df,
        s11_widths,
        s11_formats,
        s11_notes,
        ref_styles,
    )

    # S12: Assigned and random disease runs (5,916 rows)
    s12_widths = {
        "Dataset": 14.0,
        "Compound": 28.0,
        "Condition": 14.0,
        "Disease context": 44.0,
        "TIDPC AUROC": 16.0,
        "TIDPC Hit@10": 16.0,
        "TIDPC Recall@10": 17.0,
    }
    s12_formats = {
        "Dataset": "General",
        "Compound": "General",
        "Condition": "General",
        "Disease context": "General",
        "TIDPC AUROC": "0.000",
        "TIDPC Hit@10": "0.0%",
        "TIDPC Recall@10": "0.0%",
    }
    s12_notes = [
        "Thermal evidence is min–max-normalised −log10(BH-adjusted P) within each compound. TIDPC equally weights this evidence and min–max-normalised ln(1 + 1000 × DWPR). Candidate pools and target annotations are unchanged.",
        "Each compound retains its candidate pool, thermal measurements, PPI edges and annotations across 50 random diseases. Assigned is the researcher-specified context, not a verified indication. Random runs are not independent biological replicates.",
        "TIDPC Hit@10 (100.0% if ≥1 annotated target ranks ≤ 10, else 0.0%) and TIDPC Recall@10 (fraction of candidate-pool annotated targets ranked ≤ 10) are computed from the exact same adjusted-P runs as TIDPC AUROC. Sources: Random_Disease_Control_AUC_ByTask.csv and Random_Disease_Control_Summary.csv.",
    ]
    write_sheet(
        wb,
        "S12",
        "Supplementary Table S12. Assigned and random disease runs.",
        "116 assigned and 5,800 random runs reporting TIDPC AUROC, Hit@10 and Recall@10; no independent DWPR metric.",
        s12_df,
        s12_widths,
        s12_formats,
        s12_notes,
        ref_styles,
    )

    # S13: Paired disease-context statistical comparisons (12 rows: AUROC, Hit@10, Recall@10)
    s13_widths = {
        "Evaluation": 26.0,
        "Metric": 14.0,
        "Dataset": 12.0,
        "Test": 26.0,
        "N Compounds": 14.0,
        "Control Estimate": 17.0,
        "Control Lower 95% CI": 19.0,
        "Control Upper 95% CI": 19.0,
        "TIDPC Estimate": 16.0,
        "TIDPC Lower 95% CI": 19.0,
        "TIDPC Upper 95% CI": 19.0,
        "N Nonzero Pairs": 16.0,
        "N Improved": 13.0,
        "N Declined": 13.0,
        "Paired Difference": 18.0,
        "Paired Diff Lower 95% CI": 21.0,
        "Paired Diff Upper 95% CI": 21.0,
        "P Value": 14.0,
        "Q Value BH": 14.0,
    }
    s13_formats = {
        "Evaluation": "General",
        "Metric": "General",
        "Dataset": "General",
        "Test": "General",
        "N Compounds": "0",
        "Control Estimate": "0.0%",
        "Control Lower 95% CI": "0.0%",
        "Control Upper 95% CI": "0.0%",
        "TIDPC Estimate": "0.0%",
        "TIDPC Lower 95% CI": "0.0%",
        "TIDPC Upper 95% CI": "0.0%",
        "N Nonzero Pairs": "0",
        "N Improved": "0",
        "N Declined": "0",
        "Paired Difference": "+0.0%;-0.0%;0.0%",
        "Paired Diff Lower 95% CI": "+0.0%;-0.0%;0.0%",
        "Paired Diff Upper 95% CI": "+0.0%;-0.0%;0.0%",
        "P Value": "0.00E+00",
        "Q Value BH": "0.00E+00",
    }
    # Override AUROC rows (rows 6-9) to 0.000 numeric format
    auroc_override = {}
    for r_idx in range(6, 10):
        for col_name in ("Control Estimate", "TIDPC Estimate", "Paired Difference"):
            auroc_override[(r_idx, col_name)] = "0.000"

    s13_notes = [
        "All paired comparisons use one-sided paired Wilcoxon signed-rank tests favouring TIDPC over Thermal + PPI for disease-layer ablation and assigned contexts over the 50-disease random mean for random-disease controls. For small discrete samples (including binary disease-layer ablation Hit@10, where exact paired Wilcoxon is equivalent to an exact McNemar test), exact tie-aware permutation P values are evaluated; larger samples use the asymptotic normal approximation.",
        "Control Estimate and TIDPC Estimate report medians for AUROC and cohort means for Hit@10 and Recall@10. Paired Difference reports median paired difference for AUROC and mean paired difference for Hit@10 and Recall@10. 95% percentile CIs for retrieval metrics use 2,000 paired compound-level bootstrap resamples (seed 42).",
        "Paired differences are rounded to 12 decimal places before testing; zero differences are excluded. Benjamini–Hochberg correction covers the two datasets (Lysate and Cell) separately within each evaluation and metric. Source data: S11 and S12.",
    ]
    write_sheet(
        wb,
        "S13",
        "Supplementary Table S13. Paired disease-context statistical comparisons.",
        "Two evaluations × three metrics (AUROC, Hit@10, Recall@10) × two datasets; Fig. 3b,c,e,f and Supplementary Fig. S3.",
        s13_df,
        s13_widths,
        s13_formats,
        s13_notes,
        ref_styles,
        row_formats_override=auroc_override,
    )

    wb.save(WORKBOOK_PATH)

    # Full read-back verification against original AUROC values & computed retrieval values
    wb_chk = openpyxl.load_workbook(WORKBOOK_PATH, read_only=True, data_only=False)
    if wb_chk.sheetnames != ["S11", "S12", "S13"]:
        raise RuntimeError(f"Unexpected sheetnames after save: {wb_chk.sheetnames}")

    for sname, df_exp in [("S11", s11_df), ("S12", s12_df), ("S13", s13_df)]:
        ws_v = wb_chk[sname]
        rows_v = list(ws_v.iter_rows(min_row=6, max_row=6 + len(df_exp) - 1, max_col=len(df_exp.columns), values_only=True))
        if len(rows_v) != len(df_exp):
            raise RuntimeError(f"Row count mismatch in {sname}: {len(rows_v)} vs {len(df_exp)}")
        for r_i, (actual_row, exp_row) in enumerate(zip(rows_v, df_exp.itertuples(index=False, name=None)), start=6):
            for c_i, (aval, eval_) in enumerate(zip(actual_row, exp_row), start=1):
                if pd.isna(eval_):
                    if aval is not None:
                        raise RuntimeError(f"{sname} R{r_i}C{c_i}: expected None, got {aval!r}")
                elif isinstance(eval_, (int, float)) and not isinstance(eval_, bool):
                    if not np.isclose(float(aval), float(eval_), rtol=1e-13, atol=1e-14):
                        raise RuntimeError(f"{sname} R{r_i}C{c_i}: {aval!r} vs {eval_!r}")
                elif aval != eval_:
                    raise RuntimeError(f"{sname} R{r_i}C{c_i}: {aval!r} vs {eval_!r}")
    wb_chk.close()
    print(f"[Info] Verified S11 ({len(s11_df)} rows), S12 ({len(s12_df)} rows), S13 ({len(s13_df)} rows) in {WORKBOOK_PATH.name}")


def main() -> None:
    QA_DIR.mkdir(parents=True, exist_ok=True)
    backup_path = QA_DIR / "Supplementary_Tables_S10_S12_before_update.xlsx"
    if not backup_path.exists():
        shutil.copy2(WORKBOOK_SRC_PATH, backup_path)

    s11_df, s12_df, s13_df, plot_stats = compute_all_tables(backup_path)
    s13_df.to_csv(QA_DIR / "FigS3_disease_context_retrieval_stats.csv", index=False)

    build_figure(plot_stats)
    update_workbook(backup_path, s11_df, s12_df, s13_df)


if __name__ == "__main__":
    main()
