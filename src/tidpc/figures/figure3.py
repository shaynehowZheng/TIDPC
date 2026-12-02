"""生成图 3 及原始绘图函数对应数据。

主图展示公开裂解液和细胞数据的证据层消融及真实疾病与随机疾病的化合物级 ROC AUC。辅助面板保留 MRR、前 10 名召回率、排名百分位和 DWPR 对照。连续值为箱线图加全部观测，二元召回率使用 Wilson 95% 置信区间，随机疾病对照使用配对恒等线图。
随机疾病 AUC 必须来自新版运行器；旧导出缺少非靶点分数，无法仅凭靶点排名精确重建 AUC。新架构不生成补充工作簿。"""

from __future__ import annotations

import argparse

import hashlib

import sys

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt

import numpy as np

import pandas as pd

import seaborn as sns

from scipy.stats import binomtest, rankdata, wilcoxon

from . import figure_palette as colors

MM_TO_IN = 1.0 / 25.4

WIDTH_MM = 183

MAIN_HEIGHT_MM = 170

SUPP_ABLATION_HEIGHT_MM = 205

SUPP_RANDOM_HEIGHT_MM = 78

DPI = 600

FONT_FAMILY = ["Arial", "Liberation Sans", "DejaVu Sans", "sans-serif"]

BASE_SIZE = 6.4

LABEL_SIZE = 6.5

TICK_SIZE = 5.9

TITLE_SIZE = 7.3

PANEL_SIZE = 8.5

DATASET_ORDER = ["Lysate", "Cell"]

SOURCE_TO_DATASET = {
    "Public PISA lysate": "Lysate",
    "Public PISA cell": "Cell",
}

LAYER_ORDER = ["Graph structure", "+ disease prior", "+ thermal evidence"]

LAYER_SCORES = {
    "Graph structure": "Degree_Normalized",
    "+ disease prior": "DiseaseWeighted_PageRank",
    "+ thermal evidence": "TIDPC_Score",
}

LAYER_COLORS = {
    "Graph structure": colors.DEGREE,
    "+ disease prior": colors.DISEASE,
    "+ thermal evidence": colors.TIDPC,
}

LAYER_TICKS = {
    "Graph structure": "Graph\nstructure",
    "+ disease prior": "+ disease\nprior",
    "+ thermal evidence": "+ thermal\nevidence",
}

CONDITION_ORDER = ["True disease", "Random disease"]

CONDITION_COLORS = {
    "True disease": colors.TIDPC,
    "Random disease": colors.RANDOM_CONTROL,
}

C_GRID = "#D8DDE1"

C_POINT_EDGE = "#FFFFFF"

C_MEDIAN = "#15191D"

C_NOT_BETTER = colors.NOT_BETTER

C_DIAGONAL = "#8F989F"

METRIC_LABELS = {
    "ROC AUC": "Per-compound ROC AUC",
    "MRR": "Reciprocal best-target rank",
    "Top-10 recovery": "Top-10 recovery",
    "Rank percentile": "Best-target rank percentile (%)\n(lower is better)",
}

def set_theme() -> None:
    rc = {
        "font.family": "sans-serif",
        "font.sans-serif": FONT_FAMILY,
        "font.size": BASE_SIZE,
        "axes.titlesize": TITLE_SIZE,
        "axes.labelsize": LABEL_SIZE,
        "xtick.labelsize": TICK_SIZE,
        "ytick.labelsize": TICK_SIZE,
        "axes.linewidth": 0.7,
        "axes.spines.right": False,
        "axes.spines.top": False,
        "xtick.major.width": 0.7,
        "ytick.major.width": 0.7,
        "xtick.major.size": 2.7,
        "ytick.major.size": 2.7,
        "legend.frameon": False,
        "savefig.facecolor": "white",
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "svg.fonttype": "none",
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    }
    sns.set_theme(style="ticks", context="paper", rc=rc)
    matplotlib.rcParams.update(rc)

def bh_adjust(values) -> np.ndarray:
    p = np.asarray(values, dtype=float)
    adjusted = np.full(len(p), np.nan)
    valid = np.flatnonzero(np.isfinite(p))
    if not len(valid):
        return adjusted
    order = valid[np.argsort(p[valid])]
    ranked = p[order] * len(valid) / np.arange(1, len(valid) + 1)
    ranked = np.minimum.accumulate(ranked[::-1])[::-1]
    adjusted[order] = np.minimum(ranked, 1.0)
    return adjusted

def stable_jitter(key: str, n: int, width: float = 0.18) -> np.ndarray:
    """返回确定性水平抖动，使所有观测点可见。"""
    if n <= 1:
        return np.zeros(n, dtype=float)
    offsets = np.linspace(-width, width, n)
    hashes = [
        hashlib.sha256(f"{key}|{index}".encode("utf-8")).digest()
        for index in range(n)
    ]
    return offsets[np.argsort(hashes)]

def significance_stars(value: float) -> str:
    if not np.isfinite(value):
        return "NA"
    if value < 0.0001:
        return "****"
    if value < 0.001:
        return "***"
    if value < 0.01:
        return "**"
    if value < 0.05:
        return "*"
    return "ns"

def format_probability(value: float, prefix: str = "q") -> str:
    if not np.isfinite(value):
        return f"{prefix} = NA"
    if value < 1e-4:
        return f"{prefix} = {value:.1e}".replace("e-0", "e-")
    if value < 0.001:
        return f"{prefix} = {value:.4f}"
    return f"{prefix} = {value:.3f}"

def significance_label(value: float) -> str:
    compact_q = format_probability(value).replace(" = ", "=")
    return f"{significance_stars(value)}  {compact_q}"

def wilson_interval(successes: int, total: int, z: float = 1.95996398454):
    if total <= 0:
        return np.nan, np.nan
    proportion = successes / total
    denominator = 1.0 + z**2 / total
    centre = (proportion + z**2 / (2.0 * total)) / denominator
    half_width = (
        z
        * np.sqrt(
            proportion * (1.0 - proportion) / total
            + z**2 / (4.0 * total**2)
        )
        / denominator
    )
    return max(0.0, centre - half_width), min(1.0, centre + half_width)

def roc_auc_from_scores(labels, scores) -> float:
    """计算 Mann-Whitney ROC AUC，原始分数并列计为 0.5。"""
    y = np.asarray(labels, dtype=int)
    s = np.asarray(scores, dtype=float)
    valid = np.isfinite(s) & np.isin(y, [0, 1])
    y, s = y[valid], s[valid]
    n_positive = int((y == 1).sum())
    n_negative = int((y == 0).sum())
    if n_positive == 0 or n_negative == 0:
        return np.nan
    ascending_ranks = rankdata(s, method="average")
    rank_sum_positive = float(ascending_ranks[y == 1].sum())
    u_value = rank_sum_positive - n_positive * (n_positive + 1) / 2.0
    return u_value / (n_positive * n_negative)

def dataset_from_source(source: str) -> str:
    source = str(source).strip()
    if source in SOURCE_TO_DATASET:
        return SOURCE_TO_DATASET[source]
    lowered = source.lower()
    if "lysate" in lowered:
        return "Lysate"
    if "cell" in lowered:
        return "Cell"
    return source

def require_columns(frame: pd.DataFrame, columns, source_name: str) -> None:
    missing = [col for col in columns if col not in frame.columns]
    if missing:
        raise ValueError(f"{source_name} 缺少必需列：{missing}")

def compute_ablation_metrics(candidate_path: Path, dataset: str) -> pd.DataFrame:
    candidates = pd.read_csv(candidate_path)
    require_columns(
        candidates,
        [
            "Drug_ID",
            "Compound",
            "Gene",
            "Is_True_Target",
            *LAYER_SCORES.values(),
        ],
        str(candidate_path),
    )

    records = []
    for drug_id, group in candidates.groupby("Drug_ID", sort=True):
        group = group.copy()
        labels_all = pd.to_numeric(group["Is_True_Target"], errors="coerce")
        compound = str(group["Compound"].dropna().iloc[0]) if group["Compound"].notna().any() else str(drug_id)
        for layer in LAYER_ORDER:
            score_col = LAYER_SCORES[layer]
            scores_all = pd.to_numeric(group[score_col], errors="coerce")
            valid = labels_all.notna() & scores_all.notna() & np.isfinite(scores_all)
            labels = labels_all.loc[valid].astype(int).to_numpy()
            scores = scores_all.loc[valid].astype(float).to_numpy()
            n_positive = int((labels == 1).sum())
            n_negative = int((labels == 0).sum())
            if n_positive == 0 or n_negative == 0:
                continue

            descending_ranks = rankdata(-scores, method="average")
            best_target_rank = float(descending_ranks[labels == 1].min())
            n_candidates = int(len(scores))
            values = {
                "ROC AUC": roc_auc_from_scores(labels, scores),
                "MRR": 1.0 / best_target_rank,
                "Top-10 recovery": float(best_target_rank <= 10.0),
                "Rank percentile": 100.0 * best_target_rank / n_candidates,
            }
            for metric, value in values.items():
                records.append({
                    "Analysis": "Evidence-layer ablation",
                    "Dataset": dataset,
                    "Method": layer,
                    "Metric": metric,
                    "Unit_ID": str(drug_id),
                    "Drug_ID": str(drug_id),
                    "Compound": compound,
                    "Condition": layer,
                    "Disease_Context": "",
                    "Task_ID": "",
                    "Value": float(value),
                    "N_Candidates_Total": int(len(group)),
                    "N_Candidates_Used": n_candidates,
                    "N_Positive": n_positive,
                    "N_Negative": n_negative,
                    "N_Random_Diseases": np.nan,
                    "Used_In": (
                        "Figure 3" if metric == "ROC AUC"
                        else "Supplementary Figure S2"
                    ),
                })
    return pd.DataFrame(records)

def prepare_random_auc(task_path: Path):
    tasks = pd.read_csv(task_path)
    require_columns(
        tasks,
        [
            "task_id",
            "Drug_ID",
            "Compound",
            "Source",
            "Condition",
            "N_Candidates",
            "N_Positive",
            "N_Negative",
            "DWPR_ROC_AUC",
            "TIDPC_ROC_AUC",
        ],
        str(task_path),
    )
    tasks["Dataset"] = tasks["Source"].map(dataset_from_source)
    tasks = tasks[tasks["Dataset"].isin(DATASET_ORDER)].copy()

    method_columns = {
        "TIDPC": "TIDPC_ROC_AUC",
        "Disease-weighted PageRank": "DWPR_ROC_AUC",
    }
    task_long = []
    figure_long = []
    for drug_id, group in tasks.groupby("Drug_ID", sort=True):
        true_group = group[group["Condition"] == "True Disease"]
        random_group = group[group["Condition"] == "Random Disease"]
        if true_group.empty or random_group.empty:
            continue
        dataset = str(true_group.iloc[0]["Dataset"])
        compound = str(true_group.iloc[0]["Compound"])
        for method, value_col in method_columns.items():
            for _, row in group.iterrows():
                value = pd.to_numeric(row[value_col], errors="coerce")
                task_long.append({
                    "Analysis": "Random-disease control",
                    "Dataset": dataset,
                    "Method": method,
                    "Metric": "ROC AUC",
                    "Unit_ID": str(row["task_id"]),
                    "Drug_ID": str(drug_id),
                    "Compound": compound,
                    "Condition": str(row["Condition"]).replace(" Disease", " disease"),
                    "Disease_Context": str(row.get("Disease_Context", "")),
                    "Task_ID": str(row["task_id"]),
                    "Value": float(value) if pd.notna(value) else np.nan,
                    "N_Candidates_Total": int(row["N_Candidates"]),
                    "N_Candidates_Used": int(row["N_Candidates"]),
                    "N_Positive": int(row["N_Positive"]),
                    "N_Negative": int(row["N_Negative"]),
                    "N_Random_Diseases": np.nan,
                    "Used_In": "Supplementary source data",
                })

            true_values = pd.to_numeric(true_group[value_col], errors="coerce").dropna()
            random_values = pd.to_numeric(random_group[value_col], errors="coerce").dropna()
            if true_values.empty or random_values.empty:
                continue
            n_random = int(len(random_values))
            values = {
                "True disease": float(true_values.iloc[0]),
                "Random disease": float(random_values.median()),
            }
            used_in = "Figure 3" if method == "TIDPC" else "Supplementary Figure S3"
            for condition, value in values.items():
                figure_long.append({
                    "Analysis": "Random-disease control",
                    "Dataset": dataset,
                    "Method": method,
                    "Metric": "ROC AUC",
                    "Unit_ID": str(drug_id),
                    "Drug_ID": str(drug_id),
                    "Compound": compound,
                    "Condition": condition,
                    "Disease_Context": (
                        str(true_group.iloc[0].get("Disease_Context", ""))
                        if condition == "True disease"
                        else "Median across random disease contexts"
                    ),
                    "Task_ID": "",
                    "Value": value,
                    "N_Candidates_Total": int(true_group.iloc[0]["N_Candidates"]),
                    "N_Candidates_Used": int(true_group.iloc[0]["N_Candidates"]),
                    "N_Positive": int(true_group.iloc[0]["N_Positive"]),
                    "N_Negative": int(true_group.iloc[0]["N_Negative"]),
                    "N_Random_Diseases": n_random,
                    "Used_In": used_in,
                })

    task_long_df = pd.DataFrame(task_long)
    figure_long_df = pd.DataFrame(figure_long)
    return tasks, task_long_df, figure_long_df

def paired_continuous_test(
    data: pd.DataFrame,
    left: str,
    right: str,
    higher_is_better: bool,
):
    pivot = data[data["Condition"].isin([left, right])].pivot_table(
        index="Drug_ID", columns="Condition", values="Value", aggfunc="first"
    )
    if left not in pivot.columns or right not in pivot.columns:
        return None
    pivot = pivot[[left, right]].dropna()
    if pivot.empty:
        return None
    left_values = pivot[left].to_numpy(float)
    right_values = pivot[right].to_numpy(float)
    diff = right_values - left_values
    tied = np.isclose(diff, 0.0)
    alternative = "greater" if higher_is_better else "less"
    try:
        p_value = (
            float(wilcoxon(
                right_values,
                left_values,
                alternative=alternative,
                zero_method="wilcox",
                method="auto",
            ).pvalue)
            if not tied.all()
            else 1.0
        )
    except ValueError:
        p_value = np.nan
    improvement = diff if higher_is_better else -diff
    return {
        "N_Compounds": int(len(pivot)),
        "N_Tied_Pairs": int(tied.sum()),
        "N_Right_Better": int((improvement > 0).sum()),
        "Median_Left": float(np.median(left_values)),
        "Median_Right": float(np.median(right_values)),
        "Median_Delta_Right_Minus_Left": float(np.median(diff)),
        "P_Value": p_value,
        "Test": "one-sided paired Wilcoxon signed-rank",
        "Alternative": (
            f"{right} > {left}" if higher_is_better else f"{right} < {left}"
        ),
    }

def paired_binary_test(data: pd.DataFrame, left: str, right: str):
    pivot = data[data["Condition"].isin([left, right])].pivot_table(
        index="Drug_ID", columns="Condition", values="Value", aggfunc="first"
    )
    if left not in pivot.columns or right not in pivot.columns:
        return None
    pivot = pivot[[left, right]].dropna()
    if pivot.empty:
        return None
    left_values = pivot[left].astype(int).to_numpy()
    right_values = pivot[right].astype(int).to_numpy()
    gains = int(((left_values == 0) & (right_values == 1)).sum())
    losses = int(((left_values == 1) & (right_values == 0)).sum())
    discordant = gains + losses
    p_value = float(binomtest(
        gains,
        discordant,
        p=0.5,
        alternative="greater",
    ).pvalue) if discordant else 1.0
    return {
        "N_Compounds": int(len(pivot)),
        "N_Tied_Pairs": int(len(pivot) - discordant),
        "N_Right_Better": gains,
        "Median_Left": float(np.median(left_values)),
        "Median_Right": float(np.median(right_values)),
        "Median_Delta_Right_Minus_Left": float(np.median(right_values - left_values)),
        "Rate_Left": float(np.mean(left_values)),
        "Rate_Right": float(np.mean(right_values)),
        "P_Value": p_value,
        "Test": "one-sided exact McNemar test",
        "Alternative": f"Top-10 recovery is higher for {right}",
        "Discordant_Gains": gains,
        "Discordant_Losses": losses,
    }

def build_statistics(ablation: pd.DataFrame, random_figure: pd.DataFrame) -> pd.DataFrame:
    rows = []
    comparisons = [
        ("Graph structure", "+ disease prior"),
        ("+ disease prior", "+ thermal evidence"),
        ("Graph structure", "+ thermal evidence"),
    ]
    for dataset in DATASET_ORDER:
        for metric in ["ROC AUC", "MRR", "Top-10 recovery", "Rank percentile"]:
            subset = ablation[
                (ablation["Dataset"] == dataset)
                & (ablation["Metric"] == metric)
            ]
            family_rows = []
            for left, right in comparisons:
                if metric == "Top-10 recovery":
                    result = paired_binary_test(subset, left, right)
                else:
                    result = paired_continuous_test(
                        subset,
                        left,
                        right,
                        higher_is_better=(metric != "Rank percentile"),
                    )
                if result is None:
                    continue
                family_rows.append({
                    "Analysis": "Evidence-layer ablation",
                    "Dataset": dataset,
                    "Method": "",
                    "Metric": metric,
                    "Comparison_Left": left,
                    "Comparison_Right": right,
                    "Correction_Family": f"Ablation | {dataset} | {metric}",
                    **result,
                })
            if family_rows:
                q_values = bh_adjust([row["P_Value"] for row in family_rows])
                for row, q_value in zip(family_rows, q_values):
                    row["Adjusted_P_Value"] = float(q_value)
                    row["Correction"] = "Benjamini-Hochberg across three layer comparisons"
                rows.extend(family_rows)

    for method in ["TIDPC", "Disease-weighted PageRank"]:
        family_rows = []
        for dataset in DATASET_ORDER:
            subset = random_figure[
                (random_figure["Dataset"] == dataset)
                & (random_figure["Method"] == method)
            ]
            result = paired_continuous_test(
                subset,
                "Random disease",
                "True disease",
                higher_is_better=True,
            )
            if result is None:
                continue
            family_rows.append({
                "Analysis": "Random-disease control",
                "Dataset": dataset,
                "Method": method,
                "Metric": "ROC AUC",
                "Comparison_Left": "Random disease",
                "Comparison_Right": "True disease",
                "Correction_Family": f"Random disease | {method}",
                **result,
            })
        if family_rows:
            q_values = bh_adjust([row["P_Value"] for row in family_rows])
            for row, q_value in zip(family_rows, q_values):
                row["Adjusted_P_Value"] = float(q_value)
                row["Correction"] = "Benjamini-Hochberg across lysate and cell panels"
            rows.extend(family_rows)

    statistics = pd.DataFrame(rows)
    if not statistics.empty:
        statistics["Significance"] = statistics["Adjusted_P_Value"].map(
            significance_stars
        )
    return statistics

def comparison_q(
    stats_df: pd.DataFrame,
    analysis: str,
    dataset: str,
    metric: str,
    left: str,
    right: str,
    method: str = "",
) -> float:
    subset = stats_df[
        (stats_df["Analysis"] == analysis)
        & (stats_df["Dataset"] == dataset)
        & (stats_df["Metric"] == metric)
        & (stats_df["Comparison_Left"] == left)
        & (stats_df["Comparison_Right"] == right)
    ]
    if method:
        subset = subset[subset["Method"] == method]
    if subset.empty:
        return np.nan
    return float(subset.iloc[0]["Adjusted_P_Value"])

def add_bracket(
    ax,
    x1: float,
    x2: float,
    y: float,
    height: float,
    label: str,
) -> None:
    ax.plot(
        [x1, x1, x2, x2],
        [y, y + height, y + height, y],
        color="#33383D",
        linewidth=0.75,
        clip_on=False,
        zorder=10,
    )
    ax.text(
        (x1 + x2) / 2.0,
        y + height * 1.25,
        label,
        ha="center",
        va="bottom",
        fontsize=5.3,
        color="#24282C",
        clip_on=False,
        zorder=11,
    )

def annotate_panel(
    ax,
    panel_label: str,
    n_compounds: int,
    show_n: bool = True,
) -> None:
    ax.text(
        -0.14,
        1.025,
        panel_label,
        transform=ax.transAxes,
        fontsize=PANEL_SIZE,
        fontweight="bold",
        ha="right",
        va="bottom",
    )
    if show_n:
        ax.text(
            0.985,
            0.02,
            f"n = {n_compounds}",
            transform=ax.transAxes,
            ha="right",
            va="bottom",
            fontsize=5.2,
            color="#596168",
        )

def draw_distribution_panel(
    ax,
    data: pd.DataFrame,
    order,
    colors,
    title: str,
    ylabel: str,
    panel_label: str,
    stats_df: pd.DataFrame,
    analysis: str,
    dataset: str,
    metric: str,
    method: str = "",
    comparisons=None,
) -> None:
    plot_data = data[data["Condition"].isin(order)].copy()
    plot_data["Value"] = pd.to_numeric(plot_data["Value"], errors="coerce")
    plot_data = plot_data.dropna(subset=["Value"])

    values_by_group = [
        plot_data.loc[plot_data["Condition"] == group_name, "Value"].to_numpy(float)
        for group_name in order
    ]
    boxplot = ax.boxplot(
        values_by_group,
        positions=np.arange(len(order)),
        widths=0.56,
        patch_artist=True,
        showfliers=False,
        medianprops={"color": C_MEDIAN, "linewidth": 1.25, "zorder": 8},
    )
    for box, group_name in zip(boxplot["boxes"], order):
        box.set_facecolor(colors[group_name])
        box.set_alpha(0.34)
        box.set_edgecolor(colors[group_name])
        box.set_linewidth(0.8)
        box.set_zorder(3)
    for line in boxplot["whiskers"] + boxplot["caps"]:
        line.set_color("#747D83")
        line.set_linewidth(0.7)
        line.set_zorder(7)

    for index, group_name in enumerate(order):
        group = plot_data[plot_data["Condition"] == group_name].sort_values(
            "Drug_ID"
        )
        values = group["Value"].to_numpy(float)
        if len(values):
            offsets = stable_jitter(
                f"{analysis}|{dataset}|{metric}|{method}|{group_name}",
                len(values),
                width=0.16,
            )
            ax.scatter(
                np.full(len(values), index) + offsets,
                values,
                s=8.5,
                color=colors[group_name],
                alpha=0.55,
                edgecolor=C_POINT_EDGE,
                linewidth=0.25,
                zorder=4,
            )

    ax.set_title(title, fontweight="bold", pad=5.0, loc="center")
    ax.set_xlabel("")
    ax.set_ylabel(ylabel)
    ax.set_xticks(range(len(order)))
    if list(order) == LAYER_ORDER:
        ax.set_xticklabels([LAYER_TICKS[item] for item in order])
    elif list(order) == CONDITION_ORDER:
        ax.set_xticklabels(["True\ndisease", "Random disease\n(median)"])
    else:
        ax.set_xticklabels([item.replace(" ", "\n") for item in order])
    ax.grid(axis="y", color=C_GRID, linewidth=0.55, alpha=0.72, linestyle=":")
    ax.set_axisbelow(True)
    n_compounds = plot_data["Drug_ID"].nunique()
    annotate_panel(ax, panel_label, n_compounds)

    metric_values = plot_data["Value"].to_numpy(float)
    if metric in {"ROC AUC", "MRR"}:
        ax.set_ylim(-0.02, 1.17)
        bracket_base = 1.02
        bracket_step = 0.075
        bracket_height = 0.018
    else:
        maximum = float(np.nanmax(metric_values)) if len(metric_values) else 1.0
        span = max(maximum, 10.0)
        bracket_base = maximum + 0.06 * span
        bracket_step = 0.105 * span
        bracket_height = 0.025 * span
        ax.set_ylim(
            0.0,
            bracket_base
            + bracket_step * max(1, len(comparisons or []))
            + 0.07 * span,
        )

    if metric == "ROC AUC":
        ax.axhline(0.5, color="#9EA6AC", linewidth=0.65, linestyle="--", zorder=0)
        ax.set_yticks([0, 0.2, 0.4, 0.6, 0.8, 1.0])

    positions = {name: idx for idx, name in enumerate(order)}
    comparisons = comparisons or []
    for level, (left, right) in enumerate(comparisons):
        q_value = comparison_q(
            stats_df,
            analysis,
            dataset,
            metric,
            left,
            right,
            method=method,
        )
        add_bracket(
            ax,
            positions[left],
            positions[right],
            bracket_base + level * bracket_step,
            bracket_height,
            significance_label(q_value),
        )

    sns.despine(ax=ax, trim=False, offset=2)

def draw_binary_rate_panel(
    ax,
    data: pd.DataFrame,
    order,
    colors,
    title: str,
    ylabel: str,
    panel_label: str,
    stats_df: pd.DataFrame,
    dataset: str,
    comparisons=None,
) -> None:
    plot_data = data[data["Condition"].isin(order)].copy()
    plot_data["Value"] = pd.to_numeric(plot_data["Value"], errors="coerce")
    plot_data = plot_data.dropna(subset=["Value"])

    for index, group_name in enumerate(order):
        values = plot_data.loc[
            plot_data["Condition"] == group_name, "Value"
        ].to_numpy(float)
        total = int(len(values))
        successes = int(np.sum(values >= 0.5))
        rate = successes / total if total else np.nan
        lower, upper = wilson_interval(successes, total)
        ax.errorbar(
            index,
            rate,
            yerr=[[rate - lower], [upper - rate]],
            fmt="o",
            markersize=5.0,
            markerfacecolor=colors[group_name],
            markeredgecolor=C_POINT_EDGE,
            markeredgewidth=0.55,
            ecolor=C_MEDIAN,
            elinewidth=1.0,
            capsize=2.5,
            capthick=1.0,
            zorder=5,
        )
        ax.text(
            index,
            upper + 0.025,
            f"{100 * rate:.0f}% ({successes}/{total})",
            ha="center",
            va="bottom",
            fontsize=5.0,
            color="#32383D",
        )

    ax.set_title(title, fontweight="bold", pad=5.0, loc="center")
    ax.set_xlabel("")
    ax.set_ylabel(ylabel)
    ax.set_xticks(range(len(order)))
    ax.set_xticklabels([LAYER_TICKS[item] for item in order])
    ax.set_xlim(-0.45, len(order) - 0.55)
    ax.set_ylim(0.0, 1.22)
    ax.grid(axis="y", color=C_GRID, linewidth=0.55, alpha=0.72, linestyle=":")
    ax.set_axisbelow(True)
    annotate_panel(ax, panel_label, plot_data["Drug_ID"].nunique())

    positions = {name: idx for idx, name in enumerate(order)}
    comparisons = comparisons or []
    for level, (left, right) in enumerate(comparisons):
        q_value = comparison_q(
            stats_df,
            "Evidence-layer ablation",
            dataset,
            "Top-10 recovery",
            left,
            right,
        )
        add_bracket(
            ax,
            positions[left],
            positions[right],
            1.02 + level * 0.085,
            0.018,
            significance_label(q_value),
        )

    sns.despine(ax=ax, trim=False, offset=2)

def draw_identity_panel(
    ax,
    data: pd.DataFrame,
    title: str,
    panel_label: str,
    stats_df: pd.DataFrame,
    dataset: str,
    method: str,
) -> None:
    plot_data = data[data["Condition"].isin(CONDITION_ORDER)].copy()
    plot_data["Value"] = pd.to_numeric(plot_data["Value"], errors="coerce")
    pivot = plot_data.pivot_table(
        index="Drug_ID",
        columns="Condition",
        values="Value",
        aggfunc="first",
    )
    pivot = pivot[["Random disease", "True disease"]].dropna()
    random_values = pivot["Random disease"].to_numpy(float)
    true_values = pivot["True disease"].to_numpy(float)
    true_better = true_values > random_values + 1e-12

    all_values = np.concatenate([random_values, true_values])
    lower_limit = max(
        0.0,
        np.floor((float(np.nanmin(all_values)) - 0.035) * 10.0) / 10.0,
    )
    upper_limit = 1.015
    ax.plot(
        [lower_limit, upper_limit],
        [lower_limit, upper_limit],
        color=C_DIAGONAL,
        linewidth=0.8,
        linestyle="--",
        zorder=1,
    )
    ax.scatter(
        random_values[~true_better],
        true_values[~true_better],
        s=17,
        color=C_NOT_BETTER,
        alpha=0.82,
        edgecolor=C_POINT_EDGE,
        linewidth=0.35,
        label="True disease not higher",
        zorder=3,
    )
    ax.scatter(
        random_values[true_better],
        true_values[true_better],
        s=17,
        color=colors.TIDPC if method == "TIDPC" else colors.DISEASE,
        alpha=0.82,
        edgecolor=C_POINT_EDGE,
        linewidth=0.35,
        label="True disease higher",
        zorder=4,
    )
    q_value = comparison_q(
        stats_df,
        "Random-disease control",
        dataset,
        "ROC AUC",
        "Random disease",
        "True disease",
        method=method,
    )
    ax.text(
        0.035,
        0.965,
        f"{significance_label(q_value)}\nTrue > random: {int(true_better.sum())}/{len(pivot)}",
        transform=ax.transAxes,
        ha="left",
        va="top",
        fontsize=5.4,
        color="#24282C",
    )
    ax.text(
        0.74,
        0.70,
        "y = x",
        transform=ax.transAxes,
        rotation=45,
        ha="center",
        va="center",
        fontsize=5.0,
        color=C_DIAGONAL,
    )

    ax.set_title(title, fontweight="bold", pad=5.0, loc="center")
    ax.set_xlabel("Random-disease median ROC AUC")
    ax.set_ylabel("True-disease ROC AUC")
    ax.set_xlim(lower_limit, upper_limit)
    ax.set_ylim(lower_limit, upper_limit)
    ax.set_aspect("equal", adjustable="box")
    ax.grid(color=C_GRID, linewidth=0.55, alpha=0.72, linestyle=":")
    ax.set_axisbelow(True)
    annotate_panel(ax, panel_label, len(pivot), show_n=False)
    ax.legend(
        loc="lower right",
        fontsize=5.0,
        handletextpad=0.35,
        labelspacing=0.3,
        borderaxespad=0.45,
    )
    sns.despine(ax=ax, trim=False, offset=2)

def save_png_svg(fig: plt.Figure, stem: Path) -> None:
    stem.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(
        stem.with_suffix(".png"),
        dpi=DPI,
        bbox_inches="tight",
        pad_inches=0.035,
    )
    fig.savefig(
        stem.with_suffix(".svg"),
        bbox_inches="tight",
        pad_inches=0.035,
    )
    plt.close(fig)

def build_main_figure(
    ablation: pd.DataFrame,
    random_figure: pd.DataFrame,
    stats_df: pd.DataFrame,
    output_dir: Path,
) -> None:
    fig, axes = plt.subplots(
        2,
        2,
        figsize=(WIDTH_MM * MM_TO_IN, MAIN_HEIGHT_MM * MM_TO_IN),
        gridspec_kw={
            "height_ratios": [0.72, 1.0],
            "hspace": 0.30,
            "wspace": 0.29,
        },
    )
    letters = iter("abcd")
    for col, dataset in enumerate(DATASET_ORDER):
        subset = ablation[
            (ablation["Dataset"] == dataset)
            & (ablation["Metric"] == "ROC AUC")
        ]
        draw_distribution_panel(
            axes[0, col],
            subset,
            LAYER_ORDER,
            LAYER_COLORS,
            f"{dataset}: evidence-layer ablation",
            METRIC_LABELS["ROC AUC"],
            next(letters),
            stats_df,
            "Evidence-layer ablation",
            dataset,
            "ROC AUC",
            comparisons=[
                ("Graph structure", "+ disease prior"),
                ("+ disease prior", "+ thermal evidence"),
            ],
        )

    for col, dataset in enumerate(DATASET_ORDER):
        subset = random_figure[
            (random_figure["Dataset"] == dataset)
            & (random_figure["Method"] == "TIDPC")
        ]
        draw_identity_panel(
            axes[1, col],
            subset,
            f"{dataset}: disease-context specificity",
            next(letters),
            stats_df,
            dataset,
            "TIDPC",
        )

    fig.subplots_adjust(left=0.085, right=0.985, bottom=0.095, top=0.955)
    save_png_svg(fig, output_dir / "Fig3_ablation_random_disease")

def build_supplementary_ablation(
    ablation: pd.DataFrame,
    stats_df: pd.DataFrame,
    output_dir: Path,
) -> None:
    metrics = ["MRR", "Top-10 recovery", "Rank percentile"]
    fig, axes = plt.subplots(
        3,
        2,
        figsize=(WIDTH_MM * MM_TO_IN, SUPP_ABLATION_HEIGHT_MM * MM_TO_IN),
        gridspec_kw={"hspace": 0.44, "wspace": 0.29},
    )
    letters = iter("abcdef")
    for row, metric in enumerate(metrics):
        for col, dataset in enumerate(DATASET_ORDER):
            subset = ablation[
                (ablation["Dataset"] == dataset)
                & (ablation["Metric"] == metric)
            ]
            panel_args = (
                axes[row, col],
                subset,
                LAYER_ORDER,
                LAYER_COLORS,
                f"{dataset}: {metric}",
                METRIC_LABELS[metric],
                next(letters),
                stats_df,
            )
            comparisons = [
                ("Graph structure", "+ disease prior"),
                ("+ disease prior", "+ thermal evidence"),
            ]
            if metric == "Top-10 recovery":
                draw_binary_rate_panel(
                    *panel_args,
                    dataset,
                    comparisons=comparisons,
                )
            else:
                draw_distribution_panel(
                    *panel_args,
                    "Evidence-layer ablation",
                    dataset,
                    metric,
                    comparisons=comparisons,
                )
    fig.subplots_adjust(left=0.085, right=0.985, bottom=0.062, top=0.97)
    save_png_svg(fig, output_dir / "FigS2_ablation_secondary_metrics")

def build_supplementary_random(
    random_figure: pd.DataFrame,
    stats_df: pd.DataFrame,
    output_dir: Path,
) -> None:
    fig, axes = plt.subplots(
        1,
        2,
        figsize=(WIDTH_MM * MM_TO_IN, SUPP_RANDOM_HEIGHT_MM * MM_TO_IN),
        gridspec_kw={"wspace": 0.29},
    )
    for ax, dataset, letter in zip(axes, DATASET_ORDER, "ab"):
        subset = random_figure[
            (random_figure["Dataset"] == dataset)
            & (random_figure["Method"] == "Disease-weighted PageRank")
        ]
        draw_identity_panel(
            ax,
            subset,
            f"{dataset}: disease-weighted PageRank",
            letter,
            stats_df,
            dataset,
            "Disease-weighted PageRank",
        )
    fig.subplots_adjust(left=0.085, right=0.985, bottom=0.18, top=0.91)
    save_png_svg(fig, output_dir / "FigS3_random_disease_DWPR")
