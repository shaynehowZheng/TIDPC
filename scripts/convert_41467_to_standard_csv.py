#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Convert 41467_2024_53238_MOESM3_ESM.xlsx into the standardized CSV format.

Input columns used
------------------
Symbol
Average
P-value

Transformations
---------------
log2_FC     = log2(Average)
log10_p     = -log10(P-value)
adjusted_p  = Benjamini-Hochberg FDR correction across all valid P-values
log10_adjp  = -log10(adjusted_p)

Only the following four columns are populated:
- Gene Symbol
- log2_FC
- log10_p
- log10_adjp

The remaining required columns are retained but left blank.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd


SCRIPT_VERSION = "1.0-41467-standardized-input"


OUTPUT_COLUMNS = [
    "# PSMs",
    "Gene Symbol",
    "log2_FC",
    "log10_p",
    "significant",
    "mean_abundance",
    "mean_abundance_percent",
    "log10_adjp",
]


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Read the 41467 Excel table, calculate log2 fold change, "
            "-log10(P-value), BH-adjusted P-value, and save a standardized CSV."
        )
    )

    # Edit these defaults directly when needed.
    parser.add_argument(
        "--input-file",
        type=Path,
        default=Path(r"data\processed\41467_2024_53238_MOESM3_ESM.xlsx"),
        help="Input Excel file.",
    )
    parser.add_argument(
        "--output-file",
        type=Path,
        default=Path(r"data\processed\test\41467_2024_53238_MOESM3_ESM.csv"),
        help="Output standardized CSV file.",
    )
    parser.add_argument(
        "--sheet-name",
        default=0,
        help=(
            "Excel sheet name or zero-based sheet index. "
            "Default 0 means the first worksheet."
        ),
    )
    parser.add_argument(
        "--symbol-column",
        default="Symbol",
        help="Input column containing gene symbols.",
    )
    parser.add_argument(
        "--fc-column",
        default="Average",
        help="Input column containing the unlogged fold change.",
    )
    parser.add_argument(
        "--pvalue-column",
        default="P-value",
        help="Input column containing the raw, unadjusted P-value.",
    )
    parser.add_argument(
        "--minimum-pvalue",
        type=float,
        default=1e-300,
        help=(
            "Positive floor used before -log10 transformation. "
            "Only affects exact zero or extremely small P-values."
        ),
    )
    parser.add_argument(
        "--float-format",
        default="%.12g",
        help="Floating-point format used when writing the CSV.",
    )
    parser.add_argument(
        "--drop-missing-symbol",
        action="store_true",
        help="Drop rows whose gene symbol is empty.",
    )
    parser.add_argument(
        "--deduplicate-symbols",
        action="store_true",
        help=(
            "Keep one row per gene symbol. The row with the smallest raw "
            "P-value is retained."
        ),
    )
    return parser


def benjamini_hochberg(pvalues: Iterable[float]) -> np.ndarray:
    """Return Benjamini-Hochberg adjusted P-values."""
    p = np.asarray(list(pvalues), dtype=float)
    if p.size == 0:
        return np.asarray([], dtype=float)

    order = np.argsort(p, kind="mergesort")
    ranked = p[order]
    ranks = np.arange(1, p.size + 1, dtype=float)

    adjusted_sorted = ranked * p.size / ranks
    adjusted_sorted = np.minimum.accumulate(adjusted_sorted[::-1])[::-1]
    adjusted_sorted = np.clip(adjusted_sorted, 0.0, 1.0)

    adjusted = np.empty_like(adjusted_sorted)
    adjusted[order] = adjusted_sorted
    return adjusted


def require_columns(df: pd.DataFrame, columns: list[str]) -> None:
    missing = [column for column in columns if column not in df.columns]
    if missing:
        raise KeyError(
            f"Missing required columns: {missing}. "
            f"Current columns: {df.columns.tolist()}"
        )


def normalize_sheet_name(value):
    """Convert a numeric command-line sheet value to an integer index."""
    if isinstance(value, int):
        return value
    text = str(value).strip()
    if text.isdigit():
        return int(text)
    return text


def transform_table(
    source: pd.DataFrame,
    symbol_column: str,
    fc_column: str,
    pvalue_column: str,
    minimum_pvalue: float,
    drop_missing_symbol: bool = False,
    deduplicate_symbols: bool = False,
) -> tuple[pd.DataFrame, dict[str, int]]:
    require_columns(source, [symbol_column, fc_column, pvalue_column])

    work = source[[symbol_column, fc_column, pvalue_column]].copy()
    work.columns = ["Gene Symbol", "_Average", "_PValue"]

    work["Gene Symbol"] = (
        work["Gene Symbol"]
        .astype("string")
        .str.strip()
        .replace({"": pd.NA, "nan": pd.NA, "None": pd.NA})
    )
    work["_Average"] = pd.to_numeric(work["_Average"], errors="coerce")
    work["_PValue"] = pd.to_numeric(work["_PValue"], errors="coerce")

    if drop_missing_symbol:
        work = work.loc[work["Gene Symbol"].notna()].copy()

    if deduplicate_symbols:
        work = (
            work.sort_values(
                ["Gene Symbol", "_PValue"],
                ascending=[True, True],
                na_position="last",
                kind="mergesort",
            )
            .drop_duplicates(subset=["Gene Symbol"], keep="first")
            .copy()
        )

    valid_fc = work["_Average"].notna() & np.isfinite(work["_Average"]) & (work["_Average"] > 0)
    valid_p = (
        work["_PValue"].notna()
        & np.isfinite(work["_PValue"])
        & (work["_PValue"] >= 0)
        & (work["_PValue"] <= 1)
    )

    log2_fc = pd.Series(np.nan, index=work.index, dtype=float)
    log2_fc.loc[valid_fc] = np.log2(work.loc[valid_fc, "_Average"].astype(float))

    adjusted_p = pd.Series(np.nan, index=work.index, dtype=float)
    if valid_p.any():
        adjusted_p.loc[valid_p] = benjamini_hochberg(
            work.loc[valid_p, "_PValue"].astype(float).to_numpy()
        )

    safe_raw_p = pd.Series(np.nan, index=work.index, dtype=float)
    safe_raw_p.loc[valid_p] = np.maximum(
        work.loc[valid_p, "_PValue"].astype(float),
        minimum_pvalue,
    )

    safe_adjusted_p = pd.Series(np.nan, index=work.index, dtype=float)
    valid_adjusted = adjusted_p.notna()
    safe_adjusted_p.loc[valid_adjusted] = np.maximum(
        adjusted_p.loc[valid_adjusted].astype(float),
        minimum_pvalue,
    )

    log10_p = -np.log10(safe_raw_p)
    log10_adjp = -np.log10(safe_adjusted_p)

    result = pd.DataFrame(index=work.index)
    result["# PSMs"] = ""
    result["Gene Symbol"] = work["Gene Symbol"]
    result["log2_FC"] = log2_fc
    result["log10_p"] = log10_p
    result["significant"] = ""
    result["mean_abundance"] = ""
    result["mean_abundance_percent"] = ""
    result["log10_adjp"] = log10_adjp
    result = result[OUTPUT_COLUMNS].reset_index(drop=True)

    stats = {
        "input_rows": int(len(source)),
        "output_rows": int(len(result)),
        "valid_fc_rows": int(valid_fc.sum()),
        "invalid_or_nonpositive_fc_rows": int((~valid_fc).sum()),
        "valid_pvalue_rows": int(valid_p.sum()),
        "invalid_pvalue_rows": int((~valid_p).sum()),
        "missing_symbol_rows": int(work["Gene Symbol"].isna().sum()),
        "zero_pvalue_rows": int((work["_PValue"] == 0).fillna(False).sum()),
    }
    return result, stats


def main() -> int:
    args = build_parser().parse_args()

    print(f"Script version: {SCRIPT_VERSION}")
    print(f"Input file:  {args.input_file}")
    print(f"Output file: {args.output_file}")

    if args.minimum_pvalue <= 0 or args.minimum_pvalue > 1:
        raise ValueError("--minimum-pvalue must be greater than 0 and no greater than 1.")

    if not args.input_file.exists():
        raise FileNotFoundError(f"Input Excel file not found: {args.input_file}")

    sheet_name = normalize_sheet_name(args.sheet_name)
    source = pd.read_excel(args.input_file, sheet_name=sheet_name)

    result, stats = transform_table(
        source=source,
        symbol_column=args.symbol_column,
        fc_column=args.fc_column,
        pvalue_column=args.pvalue_column,
        minimum_pvalue=args.minimum_pvalue,
        drop_missing_symbol=args.drop_missing_symbol,
        deduplicate_symbols=args.deduplicate_symbols,
    )

    args.output_file.parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(
        args.output_file,
        index=False,
        encoding="utf-8-sig",
        float_format=args.float_format,
        na_rep="",
    )

    print("Transformation summary:")
    for key, value in stats.items():
        print(f"  {key}: {value}")
    print(f"Saved: {args.output_file}")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (FileNotFoundError, KeyError, ValueError, ImportError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        raise SystemExit(1)
