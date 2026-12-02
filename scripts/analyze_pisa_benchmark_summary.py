#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Summarize Public PISA lysate/cell benchmark performance.

For each benchmark directory, the script reads:
  1) Benchmark_Hit_MRR_Summary.csv
     - number of benchmark compounds
     - TIDPC Top-10 recovery counts
  2) Compound_ROC/Compound_ROC_AUC_Summary.csv
     - compound-level ROC AUC
     - number of compounds where TIDPC is greater than or equal to Hit-PPI PageRank
     - number of compounds where TIDPC is greater than or equal to thermal statistical evidence (P_Rank)

Default input directories:
  results/unsupervised_analysis/Benchmark_Public_PISA_lysate
  results/unsupervised_analysis/Benchmark_Public_PISA_cell

Outputs:
  results/unsupervised_analysis/Benchmark_Public_PISA_Comparison/
    Public_PISA_Benchmark_Summary.csv
    Public_PISA_Benchmark_Summary.xlsx
    Public_PISA_lysate_Compound_AUC_Comparison.csv
    Public_PISA_cell_Compound_AUC_Comparison.csv
    Public_PISA_Benchmark_Analysis.txt
"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path
from typing import Dict, Iterable, Optional, Tuple

import numpy as np
import pandas as pd


SCRIPT_VERSION = "2.1-greater-or-equal"

DATASETS = {
    "Public PISA lysate": "Benchmark_Public_PISA_lysate",
    "Public PISA cell": "Benchmark_Public_PISA_cell",
}


METHOD_PATTERNS = {
    "TIDPC": [r"\bTIDPC\b", r"thermal.*interactome.*disease.*prior.*consensus"],
    "HitPPI": [r"hit[- _]?ppi.*pagerank", r"ppi[_ -]?pagerank"],
    "P_Rank": [r"thermal statistical evidence", r"\bp[_ -]?rank\b", r"-log10\s*\(?p\)?"],
}


def _normalize_text(value: object) -> str:
    text = str(value if value is not None else "").strip().lower()
    text = text.replace("–", "-").replace("—", "-")
    text = re.sub(r"\s+", " ", text)
    return text


def _find_method_rows(df: pd.DataFrame, method_key: str) -> pd.Series:
    """Return a boolean mask for the requested method using labels and audit columns."""
    if df is None or df.empty:
        return pd.Series(False, index=df.index)

    patterns = METHOD_PATTERNS[method_key]
    candidate_cols = [
        c for c in ["Method", "Rank_Column", "Score_Column", "TIDPC_Method"] if c in df.columns
    ]
    if not candidate_cols:
        raise ValueError(
            "Cannot identify benchmark methods: expected at least one of "
            "Method, Rank_Column, Score_Column, or TIDPC_Method."
        )

    combined = pd.Series("", index=df.index, dtype="object")
    for col in candidate_cols:
        combined = combined + " " + df[col].fillna("").astype(str)
    combined = combined.map(_normalize_text)

    mask = pd.Series(False, index=df.index)
    for pattern in patterns:
        mask |= combined.str.contains(pattern, case=False, regex=True, na=False)
    return mask


def _select_one_method(df: pd.DataFrame, method_key: str, context: str) -> pd.DataFrame:
    mask = _find_method_rows(df, method_key)
    out = df.loc[mask].copy()
    if out.empty:
        available = sorted(df.get("Method", pd.Series(dtype=str)).dropna().astype(str).unique().tolist())
        raise ValueError(
            f"Could not find {method_key} in {context}. Available Method values: {available}"
        )
    return out


def _safe_numeric(series: pd.Series) -> pd.Series:
    return pd.to_numeric(series, errors="coerce").replace([np.inf, -np.inf], np.nan)


def _resolve_compound_key(df: pd.DataFrame) -> str:
    """Use Drug_ID as the benchmark unit; fall back to Compound if necessary."""
    if "Drug_ID" in df.columns and df["Drug_ID"].notna().any():
        return "Drug_ID"
    if "Compound" in df.columns and df["Compound"].notna().any():
        return "Compound"
    raise ValueError("AUC summary must contain Drug_ID or Compound.")


def _deduplicate_auc_rows(df: pd.DataFrame, key_col: str, method_key: str) -> pd.DataFrame:
    """Collapse accidental duplicate method rows per compound using the mean AUC."""
    method_df = _select_one_method(df, method_key, "compound-level AUC summary")
    if "ROC_AUC" not in method_df.columns:
        raise ValueError("Compound ROC summary does not contain ROC_AUC.")

    keep_meta = [c for c in [key_col, "Compound", "Source", "N_Positive", "N_Negative"] if c in method_df.columns]
    method_df["ROC_AUC"] = _safe_numeric(method_df["ROC_AUC"])
    method_df = method_df.dropna(subset=[key_col, "ROC_AUC"]).copy()

    agg: Dict[str, str] = {"ROC_AUC": "mean"}
    for col in keep_meta:
        if col != key_col:
            agg[col] = "first"
    out = method_df.groupby(key_col, as_index=False, sort=False).agg(agg)
    return out.rename(columns={"ROC_AUC": f"{method_key}_ROC_AUC"})


def _comparison_label(delta: float, tolerance: float) -> str:
    if pd.isna(delta):
        return "Missing"
    if delta > tolerance:
        return "TIDPC better"
    if delta < -tolerance:
        return "TIDPC worse"
    return "Tie"


def build_compound_auc_comparison(
    auc_df: pd.DataFrame,
    tolerance: float = 1e-12,
) -> Tuple[pd.DataFrame, Dict[str, int]]:
    """Create one row per benchmark compound with the three requested AUC values."""
    key_col = _resolve_compound_key(auc_df)

    tidpc = _deduplicate_auc_rows(auc_df, key_col, "TIDPC")
    hitppi = _deduplicate_auc_rows(auc_df, key_col, "HitPPI")
    p_rank = _deduplicate_auc_rows(auc_df, key_col, "P_Rank")

    comparison = tidpc.merge(hitppi, on=key_col, how="outer", suffixes=("", "_HitPPI"))
    comparison = comparison.merge(p_rank, on=key_col, how="outer", suffixes=("", "_P_Rank"))

    # Coalesce metadata created by outer merges.
    for base in ["Compound", "Source", "N_Positive", "N_Negative"]:
        candidates = [c for c in comparison.columns if c == base or c.startswith(f"{base}_")]
        if candidates:
            combined = comparison[candidates[0]].copy()
            for col in candidates[1:]:
                combined = combined.combine_first(comparison[col])
            comparison[base] = combined
            drop_cols = [c for c in candidates if c != base]
            comparison.drop(columns=drop_cols, inplace=True, errors="ignore")

    for col in ["TIDPC_ROC_AUC", "HitPPI_ROC_AUC", "P_Rank_ROC_AUC"]:
        comparison[col] = _safe_numeric(comparison[col])

    comparison["Delta_TIDPC_minus_HitPPI"] = (
        comparison["TIDPC_ROC_AUC"] - comparison["HitPPI_ROC_AUC"]
    )
    comparison["Delta_TIDPC_minus_P_Rank"] = (
        comparison["TIDPC_ROC_AUC"] - comparison["P_Rank_ROC_AUC"]
    )
    comparison["TIDPC_vs_HitPPI"] = comparison["Delta_TIDPC_minus_HitPPI"].map(
        lambda x: _comparison_label(x, tolerance)
    )
    comparison["TIDPC_vs_P_Rank"] = comparison["Delta_TIDPC_minus_P_Rank"].map(
        lambda x: _comparison_label(x, tolerance)
    )

    # Main manuscript rule: TIDPC is counted as greater than or equal to the
    # baseline when delta >= -tolerance. This includes exact/numerical ties.
    comparison["TIDPC_GE_HitPPI"] = (
        comparison[["TIDPC_ROC_AUC", "HitPPI_ROC_AUC"]].notna().all(axis=1)
        & comparison["Delta_TIDPC_minus_HitPPI"].ge(-float(tolerance))
    )
    comparison["TIDPC_GE_P_Rank"] = (
        comparison[["TIDPC_ROC_AUC", "P_Rank_ROC_AUC"]].notna().all(axis=1)
        & comparison["Delta_TIDPC_minus_P_Rank"].ge(-float(tolerance))
    )

    ordered_cols = [
        key_col,
        *[c for c in ["Compound", "Source", "N_Positive", "N_Negative"] if c in comparison.columns],
        "TIDPC_ROC_AUC",
        "HitPPI_ROC_AUC",
        "Delta_TIDPC_minus_HitPPI",
        "TIDPC_GE_HitPPI",
        "TIDPC_vs_HitPPI",
        "P_Rank_ROC_AUC",
        "Delta_TIDPC_minus_P_Rank",
        "TIDPC_GE_P_Rank",
        "TIDPC_vs_P_Rank",
    ]
    comparison = comparison[ordered_cols].sort_values(
        ["Delta_TIDPC_minus_HitPPI", key_col], ascending=[False, True], na_position="last"
    )

    paired_hitppi = comparison[["TIDPC_ROC_AUC", "HitPPI_ROC_AUC"]].notna().all(axis=1)
    paired_p = comparison[["TIDPC_ROC_AUC", "P_Rank_ROC_AUC"]].notna().all(axis=1)

    counts = {
        "AUC_Compounds_With_TIDPC": int(comparison["TIDPC_ROC_AUC"].notna().sum()),
        "AUC_Paired_Compounds_TIDPC_vs_HitPPI": int(paired_hitppi.sum()),
        "TIDPC_AUC_Better_Than_HitPPI_Count": int(
            (comparison.loc[paired_hitppi, "TIDPC_vs_HitPPI"] == "TIDPC better").sum()
        ),
        "TIDPC_AUC_Tie_With_HitPPI_Count": int(
            (comparison.loc[paired_hitppi, "TIDPC_vs_HitPPI"] == "Tie").sum()
        ),
        "TIDPC_AUC_GreaterOrEqual_HitPPI_Count": int(
            comparison.loc[paired_hitppi, "TIDPC_GE_HitPPI"].sum()
        ),
        "TIDPC_AUC_Worse_Than_HitPPI_Count": int(
            (comparison.loc[paired_hitppi, "TIDPC_vs_HitPPI"] == "TIDPC worse").sum()
        ),
        "AUC_Paired_Compounds_TIDPC_vs_P_Rank": int(paired_p.sum()),
        "TIDPC_AUC_Better_Than_P_Rank_Count": int(
            (comparison.loc[paired_p, "TIDPC_vs_P_Rank"] == "TIDPC better").sum()
        ),
        "TIDPC_AUC_Tie_With_P_Rank_Count": int(
            (comparison.loc[paired_p, "TIDPC_vs_P_Rank"] == "Tie").sum()
        ),
        "TIDPC_AUC_GreaterOrEqual_P_Rank_Count": int(
            comparison.loc[paired_p, "TIDPC_GE_P_Rank"].sum()
        ),
        "TIDPC_AUC_Worse_Than_P_Rank_Count": int(
            (comparison.loc[paired_p, "TIDPC_vs_P_Rank"] == "TIDPC worse").sum()
        ),
    }
    return comparison, counts


def _get_tidpc_hit_mrr_summary(hit_mrr_df: pd.DataFrame) -> Dict[str, float]:
    tidpc_rows = _select_one_method(hit_mrr_df, "TIDPC", "Benchmark_Hit_MRR_Summary.csv")
    if len(tidpc_rows) > 1:
        # Normally one row exists. Prefer the row with the largest valid N_Compounds.
        n_compounds = _safe_numeric(tidpc_rows.get("N_Compounds", pd.Series(index=tidpc_rows.index, dtype=float)))
        tidpc_row = tidpc_rows.loc[n_compounds.fillna(-1).idxmax()]
    else:
        tidpc_row = tidpc_rows.iloc[0]

    def number(column: str, default: float = np.nan) -> float:
        if column not in tidpc_row.index:
            return default
        return pd.to_numeric(pd.Series([tidpc_row[column]]), errors="coerce").iloc[0]

    n_compounds = number("N_Compounds")
    any_count = number("Top10_Hit_AtLeastOne_Target_Count")
    all_count = number("Top10_Hit_All_Targets_Count")

    # Backward-compatible fallback if only fractions exist.
    if pd.isna(any_count):
        frac = number("Top10_Hit_AtLeastOne_Target")
        if pd.notna(frac) and pd.notna(n_compounds):
            any_count = round(frac * n_compounds)
    if pd.isna(all_count):
        frac = number("Top10_Hit_All_Targets")
        if pd.notna(frac) and pd.notna(n_compounds):
            all_count = round(frac * n_compounds)

    return {
        "HitMRR_Compounds_Analyzed": int(n_compounds) if pd.notna(n_compounds) else np.nan,
        "TIDPC_Top10_AtLeastOne_Target_Count": int(any_count) if pd.notna(any_count) else np.nan,
        "TIDPC_Top10_All_Targets_Count": int(all_count) if pd.notna(all_count) else np.nan,
        "TIDPC_Top10_AtLeastOne_Target_Rate": (
            float(any_count / n_compounds) if pd.notna(any_count) and pd.notna(n_compounds) and n_compounds > 0 else np.nan
        ),
        "TIDPC_Top10_All_Targets_Rate": (
            float(all_count / n_compounds) if pd.notna(all_count) and pd.notna(n_compounds) and n_compounds > 0 else np.nan
        ),
    }


def analyze_dataset(
    dataset_name: str,
    benchmark_dir: Path,
    output_dir: Path,
    tolerance: float,
) -> Tuple[Dict[str, object], pd.DataFrame]:
    hit_mrr_path = benchmark_dir / "Benchmark_Hit_MRR_Summary.csv"
    auc_path = benchmark_dir / "Compound_ROC" / "Compound_ROC_AUC_Summary.csv"

    missing = [str(p) for p in [hit_mrr_path, auc_path] if not p.exists()]
    if missing:
        raise FileNotFoundError("Missing required benchmark file(s):\n  " + "\n  ".join(missing))

    hit_mrr_df = pd.read_csv(hit_mrr_path)
    auc_df = pd.read_csv(auc_path)

    comparison, auc_counts = build_compound_auc_comparison(auc_df, tolerance=tolerance)
    hit_counts = _get_tidpc_hit_mrr_summary(hit_mrr_df)

    row: Dict[str, object] = {
        "Dataset": dataset_name,
        "Benchmark_Directory": str(benchmark_dir),
        "AUC_Comparison_Rule": f"TIDPC_ROC_AUC >= baseline_ROC_AUC - {float(tolerance):g}",
        **auc_counts,
        **hit_counts,
    }

    for baseline, paired_col, better_col, ge_col in [
        (
            "HitPPI",
            "AUC_Paired_Compounds_TIDPC_vs_HitPPI",
            "TIDPC_AUC_Better_Than_HitPPI_Count",
            "TIDPC_AUC_GreaterOrEqual_HitPPI_Count",
        ),
        (
            "P_Rank",
            "AUC_Paired_Compounds_TIDPC_vs_P_Rank",
            "TIDPC_AUC_Better_Than_P_Rank_Count",
            "TIDPC_AUC_GreaterOrEqual_P_Rank_Count",
        ),
    ]:
        denominator = int(row.get(paired_col, 0) or 0)
        better_numerator = int(row.get(better_col, 0) or 0)
        ge_numerator = int(row.get(ge_col, 0) or 0)
        row[f"TIDPC_AUC_Better_Than_{baseline}_Rate"] = (
            better_numerator / denominator if denominator else np.nan
        )
        row[f"TIDPC_AUC_GreaterOrEqual_{baseline}_Rate"] = (
            ge_numerator / denominator if denominator else np.nan
        )

    safe_name = dataset_name.replace("Public PISA ", "Public_PISA_").replace(" ", "_")
    comparison_path = output_dir / f"{safe_name}_Compound_AUC_Comparison.csv"
    comparison.to_csv(comparison_path, index=False)
    row["Compound_AUC_Comparison_File"] = str(comparison_path)

    return row, comparison


def _format_pct(value: object) -> str:
    value = pd.to_numeric(pd.Series([value]), errors="coerce").iloc[0]
    return "NA" if pd.isna(value) else f"{100.0 * float(value):.1f}%"


def write_text_report(summary_df: pd.DataFrame, path: Path) -> None:
    lines = [
        f"Script version: {SCRIPT_VERSION}",
        "主报告判定规则：TIDPC_ROC_AUC >= baseline_ROC_AUC - auc_tolerance。",
        "因此 AUC 相等（包括容差范围内的数值相等）会计入‘高于或等于’。",
        "",
    ]
    for _, row in summary_df.iterrows():
        lines.extend(
            [
                f"[{row['Dataset']}]",
                f"AUC 可分析化合物数（TIDPC）：{int(row['AUC_Compounds_With_TIDPC'])}",
                (
                    "TIDPC AUC 高于或等于 Hit-PPI PageRank："
                    f"{int(row['TIDPC_AUC_GreaterOrEqual_HitPPI_Count'])}/"
                    f"{int(row['AUC_Paired_Compounds_TIDPC_vs_HitPPI'])} "
                    f"({_format_pct(row['TIDPC_AUC_GreaterOrEqual_HitPPI_Rate'])})"
                ),
                (
                    "TIDPC AUC 高于或等于 P_Rank："
                    f"{int(row['TIDPC_AUC_GreaterOrEqual_P_Rank_Count'])}/"
                    f"{int(row['AUC_Paired_Compounds_TIDPC_vs_P_Rank'])} "
                    f"({_format_pct(row['TIDPC_AUC_GreaterOrEqual_P_Rank_Rate'])})"
                ),
                f"Hit/MRR benchmark 化合物数：{int(row['HitMRR_Compounds_Analyzed'])}",
                (
                    "TIDPC 至少一个真实靶点进入 Top10："
                    f"{int(row['TIDPC_Top10_AtLeastOne_Target_Count'])}/"
                    f"{int(row['HitMRR_Compounds_Analyzed'])} "
                    f"({_format_pct(row['TIDPC_Top10_AtLeastOne_Target_Rate'])})"
                ),
                (
                    "TIDPC 全部真实靶点进入 Top10："
                    f"{int(row['TIDPC_Top10_All_Targets_Count'])}/"
                    f"{int(row['HitMRR_Compounds_Analyzed'])} "
                    f"({_format_pct(row['TIDPC_Top10_All_Targets_Rate'])})"
                ),
                "",
            ]
        )
    path.write_text("\n".join(lines), encoding="utf-8")



def build_publication_summary(summary_df: pd.DataFrame) -> pd.DataFrame:
    """Return the concise main table; strict > / tie / < counts are excluded."""
    columns = [
        "Dataset",
        "AUC_Comparison_Rule",
        "AUC_Compounds_With_TIDPC",
        "AUC_Paired_Compounds_TIDPC_vs_HitPPI",
        "TIDPC_AUC_GreaterOrEqual_HitPPI_Count",
        "TIDPC_AUC_GreaterOrEqual_HitPPI_Rate",
        "AUC_Paired_Compounds_TIDPC_vs_P_Rank",
        "TIDPC_AUC_GreaterOrEqual_P_Rank_Count",
        "TIDPC_AUC_GreaterOrEqual_P_Rank_Rate",
        "HitMRR_Compounds_Analyzed",
        "TIDPC_Top10_AtLeastOne_Target_Count",
        "TIDPC_Top10_AtLeastOne_Target_Rate",
        "TIDPC_Top10_All_Targets_Count",
        "TIDPC_Top10_All_Targets_Rate",
        "Benchmark_Directory",
        "Compound_AUC_Comparison_File",
    ]
    return summary_df[[c for c in columns if c in summary_df.columns]].copy()


def build_auc_breakdown(summary_df: pd.DataFrame) -> pd.DataFrame:
    """Separate audit table with strict better/tie/worse counts."""
    columns = [
        "Dataset",
        "AUC_Paired_Compounds_TIDPC_vs_HitPPI",
        "TIDPC_AUC_Better_Than_HitPPI_Count",
        "TIDPC_AUC_Tie_With_HitPPI_Count",
        "TIDPC_AUC_Worse_Than_HitPPI_Count",
        "AUC_Paired_Compounds_TIDPC_vs_P_Rank",
        "TIDPC_AUC_Better_Than_P_Rank_Count",
        "TIDPC_AUC_Tie_With_P_Rank_Count",
        "TIDPC_AUC_Worse_Than_P_Rank_Count",
    ]
    return summary_df[[c for c in columns if c in summary_df.columns]].copy()

def parse_args(argv: Optional[Iterable[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Analyze compound-level ROC AUC and TIDPC Top-10 recovery for Public PISA lysate/cell benchmarks."
    )
    parser.add_argument(
        "--results_root",
        default="results/unsupervised_analysis",
        help="Root directory containing Benchmark_Public_PISA_lysate and Benchmark_Public_PISA_cell.",
    )
    parser.add_argument(
        "--output_dir",
        default=None,
        help="Output directory. Default: <results_root>/Benchmark_Public_PISA_Comparison",
    )
    parser.add_argument(
        "--auc_tolerance",
        type=float,
        default=1e-12,
        help="Absolute tolerance used to classify AUC ties. Default: 1e-12.",
    )
    return parser.parse_args(argv)


def main(argv: Optional[Iterable[str]] = None) -> int:
    args = parse_args(argv)
    results_root = Path(args.results_root)
    output_dir = Path(args.output_dir) if args.output_dir else results_root / "Benchmark_Public_PISA_Comparison"
    output_dir.mkdir(parents=True, exist_ok=True)

    summary_rows = []
    detail_tables: Dict[str, pd.DataFrame] = {}

    for dataset_name, dirname in DATASETS.items():
        benchmark_dir = results_root / dirname
        row, detail = analyze_dataset(
            dataset_name=dataset_name,
            benchmark_dir=benchmark_dir,
            output_dir=output_dir,
            tolerance=args.auc_tolerance,
        )
        summary_rows.append(row)
        detail_tables[dataset_name] = detail

    full_summary_df = pd.DataFrame(summary_rows)
    summary_df = build_publication_summary(full_summary_df)
    breakdown_df = build_auc_breakdown(full_summary_df)
    summary_csv = output_dir / "Public_PISA_Benchmark_Summary.csv"
    summary_xlsx = output_dir / "Public_PISA_Benchmark_Summary.xlsx"
    report_txt = output_dir / "Public_PISA_Benchmark_Analysis.txt"
    breakdown_csv = output_dir / "Public_PISA_AUC_Strict_Breakdown_Audit.csv"

    summary_df.to_csv(summary_csv, index=False)
    breakdown_df.to_csv(breakdown_csv, index=False)
    try:
        with pd.ExcelWriter(summary_xlsx) as writer:
            summary_df.to_excel(writer, sheet_name="Summary_GE", index=False)
            breakdown_df.to_excel(writer, sheet_name="Strict_Audit", index=False)
            for dataset_name, detail in detail_tables.items():
                sheet = "Lysate_AUC" if "lysate" in dataset_name.lower() else "Cell_AUC"
                detail.to_excel(writer, sheet_name=sheet, index=False)
    except Exception as exc:
        print(f"[Warning] Excel output was not written: {exc}", file=sys.stderr)

    write_text_report(summary_df, report_txt)

    print(f"\n=== Public PISA benchmark analysis ({SCRIPT_VERSION}) ===")
    print(report_txt.read_text(encoding="utf-8"))
    print(f"Summary CSV (greater-or-equal only): {summary_csv}")
    print(f"Strict better/tie/worse audit CSV: {breakdown_csv}")
    if summary_xlsx.exists():
        print(f"Summary Excel: {summary_xlsx}")
    print(f"Text report: {report_txt}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
