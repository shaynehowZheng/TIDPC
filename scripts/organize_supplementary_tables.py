"""Migrate the existing Fig. 2-5 tables without rerunning analyses or figures.

Usage: python scripts/organize_supplementary_tables.py
The new workbooks are verified before any superseded export is removed.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import shutil

import pandas as pd
from openpyxl import load_workbook

if __package__:
    from .supplementary_tables import (
        FILENAMES, ROOT, artifact_operation, inhouse_tables, pristimerin_tables,
        retire_previous_tables, write_supp_tables,
    )
else:
    from supplementary_tables import (
        FILENAMES, ROOT, artifact_operation, inhouse_tables, pristimerin_tables,
        retire_previous_tables, write_supp_tables,
    )


def read_table(path, name, header_row):
    """Read literal source cells, retaining NA strings and full float precision."""
    workbook = load_workbook(path, read_only=True, data_only=False)
    try:
        sheet = workbook[name]
        columns = [cell.value for cell in sheet[header_row]]
        rows = []
        for row in sheet.iter_rows(min_row=header_row + 1, values_only=True):
            if all(value is None for value in row):
                break
            rows.append(row)
        return pd.DataFrame(rows, columns=columns, dtype=object)
    finally:
        workbook.close()


def hashes(paths):
    return {str(path): hashlib.sha256(path.read_bytes()).hexdigest() for path in paths}


def migrate(root):
    root = Path(root).resolve()
    directories = {chapter: root / f"fig{chapter}" for chapter in FILENAMES}
    figures = [path for directory in directories.values() for path in directory.iterdir()
               if path.suffix.lower() in {".png", ".svg", ".pdf", ".pptx"}]
    original_figures = hashes(figures)
    report = {}

    # Fig. 2 only needs a filename change; preserve the workbook byte for byte.
    old = directories[2] / "Supplementary_Tables_Fig2.xlsx"
    new = directories[2] / FILENAMES[2]
    if old.exists():
        shutil.copyfile(old, new)
        if hashes([old])[str(old)] != hashes([new])[str(new)]:
            raise ValueError("Fig. 2 workbook changed during copying")
    workbook = load_workbook(new, read_only=True)
    try:
        expected = ["S1_Cohort", "S2_Targets", "S3_Method_summary", "S4_Paired_tests",
                    "S5_TopK", "S6_Per_compound", "S7_H2H_scope", "S8_H2H_summary",
                    "S9_H2H_paired"]
        if workbook.sheetnames != expected:
            raise ValueError("Unexpected Fig. 2 supplementary sheets")
        previews = [{"name": sheet.title, "rows": sheet.max_row,
                     "columns": sheet.max_column} for sheet in workbook]
    finally:
        workbook.close()
    report["fig2"] = {name: len(read_table(new, name, 5)) for name in expected}
    artifact_operation({"action": "inspect", "inputs": [{"path": str(new),
        "sheets": previews, "preview_dir": str(ROOT / "artifacts/supplementary_tables_qa" / new.stem)}]})

    old = directories[3] / "Supplementary_Tables_Fig3.xlsx"
    new = directories[3] / FILENAMES[3]
    names = ["Ablation_data", "Random_disease_data", "Statistics"] if old.exists() else ["S10", "S11", "S12"]
    frames = [read_table(old if old.exists() else new, name, 1) for name in names]
    sheets = [(f"S{10 + i}", title, "", frame, []) for i, (title, frame) in enumerate(zip(
        ["Evidence-layer ablation", "Random-disease control", "Statistical comparisons"], frames))]
    write_supp_tables(new, sheets, flat=True)
    report["fig3"] = {sheet[0]: len(sheet[3]) for sheet in sheets}

    old = directories[4] / "Supplementary_Tables_S16_S19.xlsx"
    new = directories[4] / FILENAMES[4]
    names = ["S16", "S18 source"] if old.exists() else ["S13", "S14"]
    frames = [read_table(old if old.exists() else new, name, 5) for name in names]
    sheets = inhouse_tables(*frames)
    write_supp_tables(new, sheets)
    report["fig4"] = {sheet[0]: len(sheet[3]) for sheet in sheets}

    old = [directories[5] / name for name in (
        "Fig5_all_candidate_source_data.csv", "Supplementary_Table_S20.csv")]
    new = directories[5] / FILENAMES[5]
    if all(path.exists() for path in old):
        frames = [pd.read_csv(path, float_precision="round_trip", keep_default_na=False,
                              na_values=[""]) for path in old]
    elif any(path.exists() for path in old):
        raise FileNotFoundError("Both original Fig. 5 CSV tables are required")
    else:
        frames = [read_table(new, name, 5) for name in ("S15", "S16")]
    sheets = pristimerin_tables(*frames)
    write_supp_tables(new, sheets)
    report["fig5"] = {sheet[0]: len(sheet[3]) for sheet in sheets}

    if original_figures != hashes(figures):
        raise ValueError("A figure changed during the table-only migration")
    # Each newly authored workbook has already passed full cell-by-cell readback.
    for chapter, directory in directories.items():
        retire_previous_tables(directory, chapter)
    report["figure_hashes_unchanged"] = True
    qa = ROOT / "artifacts/supplementary_tables_qa/migration.json"
    qa.parent.mkdir(parents=True, exist_ok=True)
    qa.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--figure_root", type=Path, default=ROOT / "results/figures")
    args = parser.parse_args()
    migrate(args.figure_root)


if __name__ == "__main__":
    main()
