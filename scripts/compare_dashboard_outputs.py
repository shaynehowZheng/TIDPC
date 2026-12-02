from __future__ import annotations

import argparse
import importlib.util
import logging
import sys
import warnings
from pathlib import Path
from types import ModuleType
from typing import Any

import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))


DEFAULT_PUBLIC_INFO = PROJECT_ROOT / "data" / "processed" / "elife-95595-supp1-v1.xlsx"
DEFAULT_PUBLIC_PISA = PROJECT_ROOT / "data" / "processed" / "elife-95595-supp4-v1.xlsx"
DEFAULT_LAB_SUMMARY = PROJECT_ROOT / "data" / "processed" / "compounds_summary.csv"
DEFAULT_LAB_FOLDER = PROJECT_ROOT / "data" / "processed" / "test"

ORIGINAL_APP_PATH = PROJECT_ROOT / "scripts" / "streamlit_app.py"
NEW_DASHBOARD_PATH = PROJECT_ROOT / "pages" / "2_Dashboard.py"
STREAMLIT_APP_MARKER = "\n# -----------------------------\n# Streamlit app"


def load_original_dashboard_namespace() -> dict[str, Any]:
    """Load functions from scripts/streamlit_app.py without executing its UI."""
    source = ORIGINAL_APP_PATH.read_text(encoding="utf-8")
    if STREAMLIT_APP_MARKER not in source:
        raise RuntimeError(f"Cannot find Streamlit app marker in {ORIGINAL_APP_PATH}")

    function_source = source.split(STREAMLIT_APP_MARKER, 1)[0]
    namespace: dict[str, Any] = {
        "__file__": str(ORIGINAL_APP_PATH),
        "__name__": "streamlit_app_golden_functions",
    }
    exec(compile(function_source, str(ORIGINAL_APP_PATH), "exec"), namespace)
    return namespace


def load_new_dashboard_module() -> ModuleType:
    """Import pages/2_Dashboard.py without running main()."""
    spec = importlib.util.spec_from_file_location("new_dashboard_page", NEW_DASHBOARD_PATH)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot import {NEW_DASHBOARD_PATH}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def concat_frames(frames: list[pd.DataFrame]) -> pd.DataFrame:
    non_empty = [frame for frame in frames if frame is not None and not frame.empty]
    return pd.concat(non_empty, ignore_index=True) if non_empty else pd.DataFrame()


def compute_original_outputs(ns: dict[str, Any], args: argparse.Namespace) -> dict[str, Any]:
    public_df, public_meta, public_targets = ns["load_public_pisa"](str(args.public_info), str(args.public_pisa))
    lab_df, lab_meta, lab_targets, file_status = ns["load_lab_itsa"](str(args.lab_summary), str(args.lab_folder))

    combined_raw = concat_frames([public_df, lab_df])
    target_map = ns["combine_target_maps"](public_targets, lab_targets)
    known_target_universe = ns["build_known_target_universe"](public_meta, lab_meta)
    combined, protein_stats = ns["annotate_measurements"](
        combined_raw,
        target_map,
        center_by_protein_mean=args.center_by_protein_mean,
    )
    combined = ns["apply_thresholds"](combined, args.nsd_threshold, args.log2fc_threshold)

    return {
        "combined": combined,
        "protein_stats": protein_stats,
        "known_target_universe": known_target_universe,
        "file_status": file_status,
    }


def compute_new_outputs(page: ModuleType, args: argparse.Namespace) -> dict[str, Any]:
    import dashboard_data

    public_df, public_meta, public_targets = dashboard_data.load_public_pisa(str(args.public_info), str(args.public_pisa))
    lab_df, lab_meta, lab_targets, file_status = dashboard_data.load_lab_itsa(str(args.lab_summary), str(args.lab_folder))

    combined_raw, target_map, known_target_universe = page.selected_dashboard_inputs(
        "Both",
        public_df,
        public_meta,
        public_targets,
        lab_df,
        lab_meta,
        lab_targets,
        pd.DataFrame(),
        pd.DataFrame(),
        {},
    )
    combined, protein_stats = dashboard_data.annotate_measurements(
        combined_raw,
        target_map,
        center_by_protein_mean=args.center_by_protein_mean,
    )
    combined = dashboard_data.apply_thresholds(combined, args.nsd_threshold, args.log2fc_threshold)

    return {
        "combined": combined,
        "protein_stats": protein_stats,
        "known_target_universe": known_target_universe,
        "file_status": file_status,
    }


def scalar_metrics(outputs: dict[str, Any]) -> dict[str, int]:
    combined = outputs["combined"]
    return {
        "len(combined)": int(len(combined)),
        "n compounds": int(combined["compound"].nunique()),
        "n proteins": int(combined["protein"].nunique()),
        "known target rows": int(combined["is_known_target"].sum()),
        "pass_both count": int(combined["pass_both"].sum()),
    }


def protein_stats_summary(protein_stats: pd.DataFrame) -> dict[str, float | int | str]:
    summary: dict[str, float | int | str] = {
        "shape": f"{protein_stats.shape[0]}x{protein_stats.shape[1]}",
    }
    for col in ["protein_mean", "protein_sd", "protein_n"]:
        if col not in protein_stats.columns:
            summary[f"{col}.missing"] = 1
            continue
        values = pd.to_numeric(protein_stats[col], errors="coerce")
        summary[f"{col}.count"] = int(values.notna().sum())
        summary[f"{col}.mean"] = float(values.mean()) if values.notna().any() else np.nan
        summary[f"{col}.std"] = float(values.std(ddof=1)) if values.notna().sum() > 1 else np.nan
        summary[f"{col}.min"] = float(values.min()) if values.notna().any() else np.nan
        summary[f"{col}.max"] = float(values.max()) if values.notna().any() else np.nan
        summary[f"{col}.sum"] = float(values.sum()) if values.notna().any() else np.nan
    return summary


def known_target_universe_summary(known_target_universe: pd.DataFrame) -> dict[str, int | str]:
    return {
        "shape": f"{known_target_universe.shape[0]}x{known_target_universe.shape[1]}",
        "rows": int(known_target_universe.shape[0]),
        "cols": int(known_target_universe.shape[1]),
    }


def values_equal(left: Any, right: Any, *, rtol: float = 1e-10, atol: float = 1e-12) -> bool:
    if isinstance(left, str) or isinstance(right, str):
        return str(left) == str(right)
    if pd.isna(left) and pd.isna(right):
        return True
    if isinstance(left, (float, np.floating)) or isinstance(right, (float, np.floating)):
        return bool(np.isclose(float(left), float(right), rtol=rtol, atol=atol, equal_nan=True))
    return left == right


def comparison_table(name: str, original: dict[str, Any], new: dict[str, Any]) -> pd.DataFrame:
    keys = sorted(set(original) | set(new))
    rows = []
    for key in keys:
        original_value = original.get(key, np.nan)
        new_value = new.get(key, np.nan)
        equal = values_equal(original_value, new_value)
        rows.append(
            {
                "section": name,
                "metric": key,
                "original": original_value,
                "new": new_value,
                "equal": equal,
            }
        )
    return pd.DataFrame(rows)


def canonicalize(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    for col in out.columns:
        if out[col].map(lambda value: isinstance(value, (list, tuple, set))).any():
            out[col] = out[col].map(
                lambda value: ";".join(sorted(map(str, value))) if isinstance(value, (list, tuple, set)) else value
            )
    sort_cols = [col for col in out.columns if col in {"dataset", "compound", "compound_norm", "protein", "known_target"}]
    if sort_cols:
        out = out.sort_values(sort_cols).reset_index(drop=True)
    return out


def first_dataframe_differences(left: pd.DataFrame, right: pd.DataFrame, max_rows: int) -> pd.DataFrame:
    left_c = canonicalize(left)
    right_c = canonicalize(right)
    if left_c.shape != right_c.shape or list(left_c.columns) != list(right_c.columns):
        return pd.DataFrame(
            [
                {
                    "issue": "shape_or_columns",
                    "original_shape": str(left_c.shape),
                    "new_shape": str(right_c.shape),
                    "original_columns": ", ".join(map(str, left_c.columns)),
                    "new_columns": ", ".join(map(str, right_c.columns)),
                }
            ]
        )

    rows = []
    for row_idx in range(len(left_c)):
        for col in left_c.columns:
            original_value = left_c.iat[row_idx, left_c.columns.get_loc(col)]
            new_value = right_c.iat[row_idx, right_c.columns.get_loc(col)]
            if not values_equal(original_value, new_value):
                rows.append(
                    {
                        "row": row_idx,
                        "column": col,
                        "original": original_value,
                        "new": new_value,
                    }
                )
                if len(rows) >= max_rows:
                    return pd.DataFrame(rows)
    return pd.DataFrame(rows)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Compare golden scripts/streamlit_app.py dashboard dataframe outputs with "
            "the new pages/2_Dashboard.py + src/dashboard_data.py logic for source_filter=Both."
        )
    )
    parser.add_argument("--public-info", type=Path, default=DEFAULT_PUBLIC_INFO)
    parser.add_argument("--public-pisa", type=Path, default=DEFAULT_PUBLIC_PISA)
    parser.add_argument("--lab-summary", type=Path, default=DEFAULT_LAB_SUMMARY)
    parser.add_argument("--lab-folder", type=Path, default=DEFAULT_LAB_FOLDER)
    parser.add_argument("--nsd-threshold", type=float, default=3.0)
    parser.add_argument("--log2fc-threshold", type=float, default=0.2)
    parser.add_argument("--center-by-protein-mean", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--max-diff-rows", type=int, default=20)
    return parser.parse_args()


def main() -> int:
    logging.disable(logging.WARNING)
    warnings.filterwarnings("ignore", category=UserWarning)
    args = parse_args()

    print("Comparing dashboard dataframe outputs")
    print(f"source_filter: Both")
    print(f"nSD threshold: {args.nsd_threshold}")
    print(f"|log2FC| threshold: {args.log2fc_threshold}")
    print(f"center_by_protein_mean: {args.center_by_protein_mean}")
    print()

    original_ns = load_original_dashboard_namespace()
    new_page = load_new_dashboard_module()

    original_outputs = compute_original_outputs(original_ns, args)
    new_outputs = compute_new_outputs(new_page, args)

    tables = [
        comparison_table("combined metrics", scalar_metrics(original_outputs), scalar_metrics(new_outputs)),
        comparison_table(
            "protein_stats summary",
            protein_stats_summary(original_outputs["protein_stats"]),
            protein_stats_summary(new_outputs["protein_stats"]),
        ),
        comparison_table(
            "known_target_universe summary",
            known_target_universe_summary(original_outputs["known_target_universe"]),
            known_target_universe_summary(new_outputs["known_target_universe"]),
        ),
    ]
    report = pd.concat(tables, ignore_index=True)
    print(report.to_string(index=False))

    mismatches = report[~report["equal"].astype(bool)]
    if mismatches.empty:
        print("\nAll compared dashboard outputs match.")
        return 0

    print("\nDifferences detected:")
    print(mismatches.to_string(index=False))

    protein_diff = first_dataframe_differences(
        original_outputs["protein_stats"],
        new_outputs["protein_stats"],
        args.max_diff_rows,
    )
    if not protein_diff.empty:
        print("\nFirst protein_stats dataframe differences:")
        print(protein_diff.to_string(index=False))

    known_diff = first_dataframe_differences(
        original_outputs["known_target_universe"],
        new_outputs["known_target_universe"],
        args.max_diff_rows,
    )
    if not known_diff.empty:
        print("\nFirst known_target_universe dataframe differences:")
        print(known_diff.to_string(index=False))

    return 1


if __name__ == "__main__":
    raise SystemExit(main())
