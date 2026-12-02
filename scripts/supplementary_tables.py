"""One-workbook-per-section export and exact-name retirement of old tables.

The workbook writer uses the bundled Node artifact runtime. TIDPC_TABLE_NODE
and TIDPC_TABLE_NODE_MODULES can point to another configured bundled runtime.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile

ROOT = Path(__file__).resolve().parents[1]
RUNTIME = Path.home() / ".cache/codex-runtimes/codex-primary-runtime/dependencies"
FILENAMES = {
    2: "Supplementary_Tables_S1_S9.xlsx",
    3: "Supplementary_Tables_S10_S12.xlsx",
    4: "Supplementary_Tables_S13_S14.xlsx",
    5: "Supplementary_Tables_S15_S16.xlsx",
}
RETIRED = {
    2: ("Supplementary_Tables_Fig2.xlsx", "Fig2_statistical_annotations.csv"),
    3: ("Supplementary_Tables_Fig3.xlsx", "Fig3_statistical_annotations.csv"),
    4: ("Supplementary_Tables_S16_S19.xlsx",
        "Supplementary_Table_S18_compound_level_AUC_source.csv"),
    5: ("Fig5_all_candidate_source_data.csv", "Supplementary_Table_S20.csv",
        "Fig5a_source_data.csv"),
}


def artifact_operation(payload):
    node = Path(os.environ.get("TIDPC_TABLE_NODE", RUNTIME / "node/bin/node.exe"))
    modules = Path(os.environ.get("TIDPC_TABLE_NODE_MODULES", RUNTIME / "node/node_modules"))
    if not node.is_file() or not (modules / "@oai/artifact-tool/package.json").is_file():
        raise RuntimeError("The configured bundled Node/artifact-tool runtime is unavailable")
    payload = {**payload, "modules": str(modules.resolve())}
    with tempfile.TemporaryDirectory(prefix="tidpc_tables_") as tmp:
        work = Path(tmp)
        script = work / "export_supplementary_tables.mjs"
        shutil.copyfile(Path(__file__).with_name(script.name), script)
        spec = work / "request.json"
        spec.write_text(json.dumps(payload, allow_nan=False), encoding="utf-8")
        subprocess.run([str(node), str(script), str(spec)], cwd=work, check=True)


def table_spec(name, title, description, frame, notes=None, flat=False):
    # Keep full float precision; pandas.to_json can round very small P values.
    values = frame.astype(object).where(frame.notna(), None).to_numpy().tolist()
    return {"name": name, "title": title, "description": description,
            "columns": [str(c) for c in frame.columns], "values": values,
            "notes": notes or [], "flat": flat}


def write_supp_tables(path, sheets, *, flat=False):
    path = Path(path).resolve()
    public = path.name == FILENAMES[2] and not flat
    if public:
        try:
            from .compact_public_tables import compact_public_tables, style_public_spec
        except ImportError:
            from compact_public_tables import compact_public_tables, style_public_spec
        sheets = compact_public_tables(sheets)
    specs = [table_spec(*sheet, flat=flat) for sheet in sheets]
    if public:
        specs = [style_public_spec(spec) for spec in specs]
    preview_dir = ROOT / "artifacts/supplementary_tables_qa" / path.stem
    artifact_operation({"action": "export", "output": str(path),
                        "sheets": specs, "preview_dir": str(preview_dir)})
    verify_tables(path, specs)
    print(f"[Info] wrote {len(sheets)} supplementary tables to {path.name}")


def verify_tables(path, specs):
    """Read back every data cell before allowing old exports to be retired."""
    from openpyxl import load_workbook

    workbook = load_workbook(path, read_only=True, data_only=False)
    try:
        if workbook.sheetnames != [spec["name"] for spec in specs]:
            raise ValueError(f"Unexpected worksheet names in {path}")
        for spec in specs:
            sheet = workbook[spec["name"]]
            start = 1 if spec["flat"] else 5
            expected = [spec["columns"], *spec["values"]]
            actual = sheet.iter_rows(min_row=start, max_row=start + len(expected) - 1,
                                     max_col=len(spec["columns"]), values_only=True)
            for row_index, (found, wanted) in enumerate(zip(actual, expected), start):
                for col_index, (value, source) in enumerate(zip(found, wanted), 1):
                    # Excel represents empty strings as blank cells on export.
                    if source == "":
                        source = None
                    if value != source:
                        raise ValueError(f"Data changed in {path.name}/{sheet.title} "
                                         f"row {row_index}, column {col_index}: "
                                         f"{source!r} -> {value!r}")
    finally:
        workbook.close()


def retire_previous_tables(output_dir, chapter):
    """Remove only named superseded exports after the replacement exists."""
    output_dir = Path(output_dir).resolve()
    if not (output_dir / FILENAMES[chapter]).is_file():
        raise FileNotFoundError("New supplementary workbook must exist before cleanup")
    for name in RETIRED[chapter]:
        path = output_dir / name
        if path.parent.resolve() != output_dir or path.is_symlink():
            raise ValueError(f"Refusing to retire a path outside the output directory: {name}")
        if path.exists():
            path.unlink()


def robustness_tables(ablation, random_disease, statistics):
    """Publication titles and notes shared by Fig. 3 workbook exports."""
    try:
        from .compound_context import PERCENTILE_NOTE
    except ImportError:
        from compound_context import PERCENTILE_NOTE
    return [
        ("S10", "Supplementary Table S10. Evidence-layer ablation performance.",
         "Per-compound ranking performance across three evidence layers in public "
         "PISA lysate and cell datasets. Source data for Fig. 3a,b and Supplementary Fig. S2.",
         ablation,
         ["Graph structure denotes subnetwork degree; + disease prior denotes "
          "disease-weighted PageRank (DWPR); + thermal evidence denotes TIDPC. "
          "Candidate pools and annotated targets are held fixed within each compound.",
          "MRR is the reciprocal of the best annotated-target rank. Top-10 recovery "
          "is 1 if at least one annotated target ranks within the top 10, and 0 otherwise. "
          "Rank percentile is 100 times the best annotated-target rank divided by "
          "the candidate count; tied scores receive average ranks.",
          "Higher ROC AUC, MRR and Top-10 recovery indicate better performance; "
          "lower rank percentile indicates better performance. N_Positive counts "
          "annotated targets and N_Negative counts other candidates, not confirmed "
          "non-targets. The benchmark uses adjusted P < 0.05."]),
        ("S11", "Supplementary Table S11. Assigned- and random-disease control performance.",
         "Task-level ROC AUCs for TIDPC and DWPR under assigned and random disease "
         "contexts. Source data for Fig. 3c,d.", random_disease,
         ["True Disease denotes the analyst-assigned disease context. Each compound "
          "has 50 random-disease assignments; candidate proteins, thermal evidence "
          "and PPI structure are held fixed. Task_ID identifies each assignment.",
          "For paired tests, random-disease ROC AUCs are summarized by "
          "their median within each compound and method. The compound, not each "
          "random assignment, is the unit of comparison.",
          "N_Candidates is the evaluated candidate count; N_Positive counts "
          "annotated targets and N_Negative counts other candidates. DWPR, "
          "disease-weighted PageRank; TIDPC, Thermal-Interactome-Disease Prior Consensus.", PERCENTILE_NOTE]),
        ("S12", "Supplementary Table S12. Paired statistical comparisons for robustness analyses.",
         "Compound-level comparisons for evidence-layer ablation and random-disease "
         "controls in Fig. 3 and Supplementary Fig. S2.", statistics,
         ["Continuous metrics use one-sided paired Wilcoxon signed-rank tests. "
          "Top-10 recovery uses a one-sided exact McNemar test based on discordant "
          "pairs. Alternative specifies the tested direction; lower rank percentile "
          "and higher values of the other metrics indicate better performance.",
          "Adjusted_P_Value is the Benjamini-Hochberg-adjusted P value (q). "
          "Ablation correction covers three layer comparisons within each dataset "
          "and metric; random-disease correction covers lysate and cell comparisons "
          "separately for each method.",
          "Median_Delta_Right_Minus_Left is the median paired raw difference, "
          "not the difference between group medians. N_Right_Better counts compounds "
          "improved by the right-hand condition. Rate_Left and Rate_Right are Top-10 "
          "recovery fractions; Discordant_Gains and Discordant_Losses count paired "
          "changes from 0 to 1 and from 1 to 0, respectively.",
          "Random disease comparisons use each compound's median across 50 random "
          "assignments. Blank cells indicate fields not applicable to that comparison. "
          "Significance: ns, q >= 0.05; *, q < 0.05; **, q < 0.01; ***, q < 0.001; "
          "****, q < 0.0001."]),
    ]


def add_assigned_disease_context(frame, metadata_path=None, *, source=None):
    """Attach the disease actually used by the analysis without changing results."""
    import pandas as pd

    path = (Path(metadata_path) if metadata_path is not None else
            ROOT / "results/unsupervised_analysis/Unified_Compound_Metadata.csv")
    metadata = pd.read_csv(path)
    if source is not None:
        metadata = metadata.loc[metadata["Source"].eq(source)]
    if "Drug_ID" in frame.columns:
        keys = frame["Drug_ID"].astype("string").str.strip()
        source_keys = metadata["Drug_ID"].astype("string").str.strip()
    else:
        keys = frame["Compound"].astype("string").str.strip().str.casefold()
        source_keys = metadata["Compound Name"].astype("string").str.strip().str.casefold()
    lookup = pd.DataFrame({
        "key": source_keys,
        "context": metadata["Indications"].astype("string").str.strip(),
    }).drop_duplicates()
    if lookup["key"].duplicated().any():
        raise ValueError("Conflicting assigned disease contexts in analysis metadata")
    values = keys.map(lookup.set_index("key")["context"])
    missing = values.isna() | values.eq("")
    if missing.any():
        raise ValueError(f"Missing assigned disease context for {keys[missing].tolist()}")
    result = frame.copy()
    result["Assigned_disease_context"] = values.to_numpy()
    return result


def public_per_compound_table(frame, metadata_path=None):
    try:
        from .compound_context import add_context_review, S6_NOTE
    except ImportError:
        from compound_context import add_context_review, S6_NOTE
    return (
        "S6_Per_compound",
        "Supplementary Table S6. Disease contexts and per-compound benchmark results.",
        "Assigned disease contexts, ROC AUC, best annotated-target rank and rank "
        "percentile for every analyzable compound and ranking method.",
        add_context_review(add_assigned_disease_context(frame, metadata_path)),
        ["AUC is undefined when a candidate pool has only one outcome class.",
         "Assigned_disease_context records the disease used in the analysis. "
         "Disease contexts were curated by the authors, primarily from reported "
         "indications or experimental phenotypes, and added to the processed "
         "compound metadata; they were not supplied in the original PISA "
         "supplementary table. These contexts are not necessarily approved indications.", S6_NOTE],
    )


def inhouse_tables(target_ranks, compound_auc, metadata_path=None):
    return [
        ("S13", "Supplementary Table S13. In-house iTSA panel, annotated target ranks.",
         "Rank of every annotated target within its compound's candidate pool "
         "under each ranking method. Cited in the main text in the section on the "
         "in-house iTSA panel.", target_ranks,
         ["Improvement is the rank under thermal ranking minus the rank under "
          "TIDPC; positive values indicate that TIDPC placed the target higher.",
          "Candidate pool sizes differ by more than an order of magnitude across "
          "compounds, so ranks are not comparable between compounds in absolute terms."]),
        ("S14", "Supplementary Table S14. Disease contexts and per-compound ROC AUC.",
         "Assigned disease contexts and ROC AUC for each method within each of "
         "the six evaluable in-house compounds.",
         add_assigned_disease_context(compound_auc, metadata_path, source="In-house iTSA"),
         ["The three displayed methods match the metrics used in Fig. 4.",
          "Assigned_disease_context records the author-assigned disease used "
          "in the analysis, as specified in the compound metadata; it does not "
          "necessarily denote an approved indication."]),
    ]


def pristimerin_tables(candidates, top_table):
    return [
        ("S15", "Supplementary Table S15. Pristimerin candidate-level source data.",
         "Complete candidate pool with the original thermal evidence, network scores, "
         "normalized fusion components and rankings; no columns have been removed.",
         candidates, ["All values are exported analysis results; rankings were not recomputed."]),
        ("S16", "Supplementary Table S16. Pristimerin top-10 ranking and docking.",
         "Thermal evidence, component ranks, TIDPC scores and structural follow-up "
         "for the complete TIDPC top 10, ordered by TIDPC rank.",
         top_table,
         ["Docking scores are empirical outputs, not measured binding free energies.",
          "PDB identifiers are preserved as supplied; PDB_ID_QC flags identifiers "
          "that require confirmation. No identifier has been silently corrected."]),
    ]
