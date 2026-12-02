import numpy as np
import pandas as pd
import re
from pathlib import Path
from scipy.stats import wilcoxon

def normalize_compound_name(value: object) -> str:
    """规范化化合物名称以稳定匹配，不改变展示名称。"""
    if pd.isna(value):
        return ""
    text = str(value).strip().lower()
    # 规范化常见 Unicode 标点，去除制剂名称标点。
    text = (
        text.replace("–", "-")
        .replace("—", "-")
        .replace("−", "-")
        .replace("＋", "+")
    )
    return re.sub(r"[^a-z0-9]+", "", text)

def _read_reference_auc(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"未找到参考 AUC 文件：{path}")
    df = pd.read_excel(path)
    required = {"Compound", "AUC"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(
            f"参考文件缺少列 {sorted(missing)}. "
            f"实际列：{list(df.columns)}"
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
            "参考 AUC 表包含重复的规范化化合物名称：\n"
            + dup[["Compound", "Compound_Key"]].to_string(index=False)
        )
    return out

def _select_tidpc_rows(df: pd.DataFrame, method_label: str) -> pd.DataFrame:
    if "Method" not in df.columns:
        raise ValueError("本方法的 AUC 汇总缺少必需列 Method。")

    method_text = df["Method"].astype(str).str.strip()
    exact = method_text.eq(method_label)
    if exact.any():
        return df.loc[exact].copy()

    # 兼容连字符变体及轻微标签变化。
    contains = method_text.str.contains("TIDPC", case=False, na=False)
    if contains.any():
        matched_labels = sorted(method_text[contains].unique().tolist())
        if len(matched_labels) > 1:
            raise ValueError(
                "发现多个 TIDPC 方法标签，请通过 --method-label 明确指定："
                + repr(matched_labels)
            )
        return df.loc[contains].copy()

    raise ValueError(
        f"Method 列中未找到 TIDPC 方法，指定标签为：{method_label!r}. "
        f"可用方法：{sorted(method_text.unique().tolist())}"
    )

def _read_our_auc(path: Path, method_label: str) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(
            f"未找到本方法的化合物级 AUC 汇总：{path}\n"
            "请先运行基准，或指定 --our-auc-csv。"
        )
    df = pd.read_csv(path)
    required = {"Compound", "ROC_AUC", "Method"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(
            f"本方法的 AUC 汇总缺少列 {sorted(missing)}. "
            f"实际列：{list(df.columns)}"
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
            "本方法的 TIDPC AUC 表包含重复规范化化合物名称。"
            "通常表示 Drug_ID 重复或每个化合物有多条记录：\n"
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
        # 执行双侧配对 Wilcoxon 符号秩检验。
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
