from __future__ import annotations

import json
import re
import uuid
import warnings
from datetime import datetime
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Set, Tuple

import numpy as np
import pandas as pd
import streamlit as st


PUBLIC_SOURCE = "Public PISA lysate"
INHOUSE_SOURCE = "In-house iTSA"
USER_UPLOAD_SOURCE = "User upload"
REQUIRED_USER_UPLOAD_COLUMNS = ["Gene Symbol", "log2_FC"]
PSM_COUNT_COLUMNS = ["# PSMs", "PSMs", "PSM", "psm_count"]
MEAN_ABUNDANCE_COLUMNS = ["mean_abundance", "mean abundance", "Mean Abundance", "abundance_mean"]


def norm_name(x: object) -> str:
    """Normalize compound/protein names for matching, but keep original names for display."""
    if pd.isna(x):
        return ""
    s = str(x).strip()
    s = re.sub(r"\s+", " ", s)
    return s.upper()


def parse_yes(x: object) -> bool:
    if pd.isna(x):
        return False
    return str(x).strip().lower() in {"yes", "y", "true", "1", "lysate", "lysates"}


def split_targets(x: object) -> List[str]:
    """
    Split target strings robustly.
    Handles examples like:
        ABL1;BCR;SRC;YES1;LCK:MAPK14;MAK13:MAPK12;LYN
        MAP2K1;MAP2K2
    """
    if pd.isna(x):
        return []
    s = str(x).strip()
    if not s:
        return []
    parts = re.split(r"[;:,|/]+", s)
    out = []
    for p in parts:
        p = p.strip()
        if p and p.lower() not in {"nan", "none", "unknown", "-"}:
            out.append(p.upper())
    return sorted(set(out))


def clean_gene_symbol(x: object) -> str:
    """
    PISA public data row names often look like KDM1A_O60341.
    For matching known targets, use the gene symbol before the first underscore.
    """
    if pd.isna(x):
        return ""
    s = str(x).strip()
    if not s:
        return ""
    if "_" in s:
        return s.split("_", 1)[0].strip().upper()
    return s.strip().upper()


def extract_uniprot(x: object) -> str:
    if pd.isna(x):
        return ""
    s = str(x).strip()
    if "_" in s:
        return s.split("_")[-1].strip()
    return ""


def find_col(df: pd.DataFrame, candidates: Sequence[str], required: bool = True) -> Optional[str]:
    """
    Case/space/underscore-insensitive column finder.
    """

    def canon(s: str) -> str:
        return re.sub(r"[\s_\-:/()]+", "", str(s).strip().lower())

    col_map = {canon(c): c for c in df.columns}
    for cand in candidates:
        key = canon(cand)
        if key in col_map:
            return col_map[key]

    # fuzzy contains fallback
    for cand in candidates:
        key = canon(cand)
        for k, c in col_map.items():
            if key and (key in k or k in key):
                return c

    if required:
        raise ValueError(f"Cannot find required column among candidates: {candidates}. Existing columns: {list(df.columns)}")
    return None


def read_table_auto(path: Path) -> pd.DataFrame:
    """
    Read csv/tsv/xlsx with minimal assumptions.
    """
    suffix = path.suffix.lower()
    if suffix in {".xlsx", ".xls"}:
        return pd.read_excel(path)
    if suffix in {".csv", ".txt", ".tsv"}:
        try:
            return pd.read_csv(path, sep=None, engine="python")
        except Exception:
            try:
                return pd.read_csv(path)
            except Exception:
                return pd.read_csv(path, sep="\t")
    raise ValueError(f"Unsupported table format: {path}")


def build_file_lookup(folder: Path) -> Dict[str, Path]:
    """
    Build a normalized filename lookup to match compound names to files.
    Supports:
        Compound Name.csv
        Compound_Name.csv
        Compound-Name.csv
        SZX_20um.csv
    """
    lookup: Dict[str, Path] = {}
    if not folder.exists():
        return lookup

    for p in folder.glob("*"):
        if not p.is_file() or p.suffix.lower() not in {".csv", ".txt", ".tsv", ".xlsx", ".xls"}:
            continue
        stem = p.stem
        keys = {
            norm_name(stem),
            norm_name(stem.replace("_", " ")),
            norm_name(stem.replace("-", " ")),
            norm_name(re.sub(r"[_\-]+", " ", stem)),
        }
        for k in keys:
            lookup.setdefault(k, p)
    return lookup


def find_compound_file(compound: str, folder: Path, file_lookup: Dict[str, Path]) -> Optional[Path]:
    keys = [
        norm_name(compound),
        norm_name(str(compound).replace("_", " ")),
        norm_name(str(compound).replace("-", " ")),
        norm_name(re.sub(r"[_\-]+", " ", str(compound))),
    ]
    for k in keys:
        if k in file_lookup:
            return file_lookup[k]

    # lenient fallback: normalized compound contained in normalized filename, or vice versa
    comp_key = norm_name(re.sub(r"[_\-]+", " ", str(compound)))
    for k, p in file_lookup.items():
        if comp_key and (comp_key in k or k in comp_key):
            return p
    return None


def _safe_stem(value: object) -> str:
    text = re.sub(r"[^A-Za-z0-9_.-]+", "_", str(value or "").strip())
    text = re.sub(r"_+", "_", text).strip(" ._")
    return text[:150] or "upload"


def _metadata_targets(metadata: dict) -> List[str]:
    for key in ("targets", "target", "targets_list", "known_targets"):
        if key not in metadata:
            continue
        value = metadata.get(key)
        if isinstance(value, (list, tuple, set)):
            return sorted({clean_gene_symbol(v) for v in value if clean_gene_symbol(v)})
        return split_targets(value)
    return []


def _first_nonempty(series: pd.Series):
    for value in series:
        if pd.notna(value) and str(value).strip() != "":
            return value
    return series.iloc[0] if len(series) else np.nan


def _dedup_gene_symbol(df: pd.DataFrame) -> Tuple[pd.DataFrame, int]:
    """
    Within each (dataset, compound), resolve duplicate Gene Symbols.

    If a per-row quality column is available, choose one representative row:
        1. Highest psm_count.
        2. Otherwise highest mean_abundance.

    Missing quality values are lowest priority, and ties keep the earlier input
    row. If no quality column is present, collapse duplicate rows by taking the
    median of numeric columns and the first non-empty value of non-numeric
    columns.

    Returns:
        deduped DataFrame, number of rows that were collapsed.
    """
    if df.empty:
        return df, 0

    key = ["dataset", "compound", "compound_norm", "protein"]
    # Only deduplicate on key columns that are actually present
    key = [c for c in key if c in df.columns]

    n_before = len(df)
    dup_mask = df.duplicated(subset=key, keep=False)
    if not dup_mask.any():
        return df, 0

    priority_col = None
    if "psm_count" in df.columns:
        priority_col = "psm_count"
    elif "mean_abundance" in df.columns:
        priority_col = "mean_abundance"

    if priority_col is not None:
        order_col = "__dedup_original_order"
        priority_sort_col = "__dedup_priority"
        working = df.copy()
        working[order_col] = np.arange(len(working))
        working[priority_sort_col] = pd.to_numeric(working[priority_col], errors="coerce").fillna(-np.inf)
        sorted_working = working.sort_values(
            key + [priority_sort_col, order_col],
            ascending=[True] * len(key) + [False, True],
            kind="mergesort",
        )
        out = (
            sorted_working.drop_duplicates(subset=key, keep="first")
            .sort_values(order_col, kind="mergesort")
            .drop(columns=[order_col, priority_sort_col])
            .reset_index(drop=True)
        )
        out = out[[c for c in df.columns if c in out.columns]]
        n_collapsed = n_before - len(out)
        return out, n_collapsed

    # Build per-column aggregation rules for inputs without representative
    # quality columns.
    agg: Dict[str, object] = {}
    for col in df.columns:
        if col in key:
            continue
        if pd.api.types.is_numeric_dtype(df[col]):
            agg[col] = "median"
        else:
            agg[col] = _first_nonempty

    out = df.groupby(key, as_index=False, dropna=False, sort=False).agg(agg)
    # Restore original column order
    out = out[[c for c in df.columns if c in out.columns]]
    n_collapsed = n_before - len(out)
    return out, n_collapsed


@st.cache_data(show_spinner=False)
def load_public_pisa(public_info_path: str, public_pisa_path: str) -> Tuple[pd.DataFrame, pd.DataFrame, Dict[str, Set[str]]]:
    """
    Load eLife PISA public lysate data.

    Returns:
        long_df: one row per protein-compound mean measurement
        compound_meta: compound-level metadata
        target_map: normalized compound -> set of target gene symbols
    """
    info_path = Path(public_info_path)
    pisa_path = Path(public_pisa_path)

    if not info_path.exists() or not pisa_path.exists():
        return pd.DataFrame(), pd.DataFrame(), {}

    info = pd.read_excel(info_path)
    compound_col = find_col(info, ["Compound"])
    target_col = find_col(info, ["Curated Targets", "Targets"], required=False)
    lysate_col = find_col(info, ["Assayed in lysates", "Assayed in lysate", "Lysates"], required=False)

    if lysate_col is not None:
        info = info[info[lysate_col].map(parse_yes)].copy()

    info["compound"] = info[compound_col].astype(str).str.strip()
    info["compound_norm"] = info["compound"].map(norm_name)
    info["targets_list"] = info[target_col].map(split_targets) if target_col else [[] for _ in range(len(info))]
    info["dataset"] = PUBLIC_SOURCE
    info["indications"] = ""
    info["source_file"] = str(info_path)

    target_map = {r["compound_norm"]: set(r["targets_list"]) for _, r in info.iterrows()}
    allowed_compounds = set(info["compound_norm"])

    # PISA matrix: first unnamed/index-like column contains protein IDs.
    raw = pd.read_excel(pisa_path)
    if raw.empty:
        return pd.DataFrame(), info, target_map

    first_col = raw.columns[0]
    # Some Excel files may use unnamed first column. Treat it as protein id unless it already looks like a replicate column.
    if re.search(r"_Log2FC_Rep\d+$", str(first_col)):
        raw = raw.reset_index().rename(columns={"index": "raw_protein_id"})
    else:
        raw = raw.rename(columns={first_col: "raw_protein_id"})

    rep_pattern = re.compile(r"^(.+)_Log2FC_Rep(\d+)$", re.IGNORECASE)
    compound_to_cols: Dict[str, List[str]] = {}
    compound_display: Dict[str, str] = {}

    for c in raw.columns:
        m = rep_pattern.match(str(c))
        if not m:
            continue
        comp = m.group(1).strip()
        comp_norm = norm_name(comp)
        if comp_norm in allowed_compounds:
            compound_to_cols.setdefault(comp_norm, []).append(c)
            # Prefer official spelling from info table when possible
            official = info.loc[info["compound_norm"] == comp_norm, "compound"]
            compound_display[comp_norm] = official.iloc[0] if len(official) else comp

    rows = []
    id_series = raw["raw_protein_id"].astype(str)
    protein_series = id_series.map(clean_gene_symbol)
    uniprot_series = id_series.map(extract_uniprot)

    for comp_norm, cols in compound_to_cols.items():
        vals = raw[cols].apply(pd.to_numeric, errors="coerce")
        mean_fc = vals.mean(axis=1, skipna=True)
        n_rep = vals.notna().sum(axis=1)
        tmp = pd.DataFrame({
            "dataset": PUBLIC_SOURCE,
            "compound": compound_display.get(comp_norm, comp_norm),
            "compound_norm": comp_norm,
            "protein": protein_series,
            "raw_protein_id": id_series,
            "uniprot": uniprot_series,
            "log2fc_mean": mean_fc,
            "log2fc_rep_count": n_rep,
            "log10_p": np.nan,
            "source_file": str(pisa_path),
        })
        for i, c in enumerate(cols, start=1):
            tmp[f"log2fc_rep{i}"] = pd.to_numeric(raw[c], errors="coerce")
        tmp = tmp[tmp["log2fc_mean"].notna() & tmp["protein"].ne("")]
        rows.append(tmp)

    long_df = pd.concat(rows, ignore_index=True) if rows else pd.DataFrame()
    long_df, n_collapsed_pisa = _dedup_gene_symbol(long_df)
    if n_collapsed_pisa > 0:
        warnings.warn(
            f"[Public PISA] Collapsed {n_collapsed_pisa} duplicate Gene Symbol rows "
            f"within compounds with the dashboard duplicate representative rule.",
            stacklevel=2,
        )
    return long_df, info, target_map


@st.cache_data(show_spinner=False)
def load_lab_itsa(lab_summary_path: str, lab_folder_path: str) -> Tuple[pd.DataFrame, pd.DataFrame, Dict[str, Set[str]], pd.DataFrame]:
    """
    Load in-house iTSA files.

    Returns:
        long_df
        compound_meta
        target_map
        file_status
    """
    summary_path = Path(lab_summary_path)
    folder = Path(lab_folder_path)

    if not summary_path.exists() or not folder.exists():
        return pd.DataFrame(), pd.DataFrame(), {}, pd.DataFrame()

    summary = read_table_auto(summary_path)
    compound_col = find_col(summary, ["Compound Name", "Compound"])
    target_col = find_col(summary, ["Targets", "Curated Targets"], required=False)
    indication_col = find_col(summary, ["Indications", "Indication"], required=False)
    cas_col = find_col(summary, ["cas", "CAS"], required=False)

    summary["compound"] = summary[compound_col].astype(str).str.strip()
    summary["compound_norm"] = summary["compound"].map(norm_name)
    summary["targets_list"] = summary[target_col].map(split_targets) if target_col else [[] for _ in range(len(summary))]
    summary["indications"] = summary[indication_col].fillna("").astype(str) if indication_col else ""
    summary["cas"] = summary[cas_col].fillna("").astype(str) if cas_col else ""
    summary["dataset"] = INHOUSE_SOURCE
    summary["source_file"] = str(summary_path)

    target_map = {r["compound_norm"]: set(r["targets_list"]) for _, r in summary.iterrows()}

    lookup = build_file_lookup(folder)

    rows = []
    status_rows = []
    for _, meta in summary.iterrows():
        compound = meta["compound"]
        comp_norm = meta["compound_norm"]
        path = find_compound_file(compound, folder, lookup)
        if path is None:
            status_rows.append({
                "compound": compound,
                "status": "missing_file",
                "file": "",
                "n_rows": 0,
                "message": "No matched CSV/XLSX file found.",
            })
            continue

        try:
            df = read_table_auto(path)
            gene_col = find_col(df, ["Gene Symbol", "Gene", "gene_symbol", "Symbol", "Protein"], required=True)
            fc_col = find_col(df, ["log2_FC", "log2FC", "Log2FC", "log2 fold change"], required=True)
            p_col = find_col(df, ["log10_p", "log10p", "-log10p", "neg_log10_p", "minus_log10_p"], required=False)
            psm_col = find_col(df, PSM_COUNT_COLUMNS, required=False)
            abundance_col = find_col(df, MEAN_ABUNDANCE_COLUMNS, required=False)

            tmp_data = {
                "dataset": INHOUSE_SOURCE,
                "compound": compound,
                "compound_norm": comp_norm,
                "protein": df[gene_col].map(clean_gene_symbol),
                "raw_protein_id": df[gene_col].astype(str),
                "uniprot": "",
                "log2fc_mean": pd.to_numeric(df[fc_col], errors="coerce"),
                "log2fc_rep_count": 1,
                "log10_p": pd.to_numeric(df[p_col], errors="coerce") if p_col else np.nan,
                "source_file": str(path),
            }
            if psm_col:
                tmp_data["psm_count"] = pd.to_numeric(df[psm_col], errors="coerce")
            if abundance_col:
                tmp_data["mean_abundance"] = pd.to_numeric(df[abundance_col], errors="coerce")

            tmp = pd.DataFrame(tmp_data)
            tmp = tmp[tmp["log2fc_mean"].notna() & tmp["protein"].ne("")]
            tmp, n_collapsed = _dedup_gene_symbol(tmp)
            dedup_note = f" ({n_collapsed} duplicate Gene Symbol rows resolved)" if n_collapsed > 0 else ""
            rows.append(tmp)
            status_rows.append({
                "compound": compound,
                "status": "ok",
                "file": str(path),
                "n_rows": int(len(tmp)),
                "message": dedup_note.strip(),
            })
        except Exception as e:
            status_rows.append({
                "compound": compound,
                "status": "read_error",
                "file": str(path),
                "n_rows": 0,
                "message": str(e),
            })

    long_df = pd.concat(rows, ignore_index=True) if rows else pd.DataFrame()
    file_status = pd.DataFrame(status_rows)
    return long_df, summary, target_map, file_status


def save_dashboard_upload(file, metadata: dict, user_upload_dir: Path):
    """
    Save a dashboard CSV upload and a same-stem JSON metadata file.

    The caller should pass a user-scoped directory such as
    data/user_uploads/<user_id>/dashboard. This function never writes to global
    data/processed/test or compounds_summary.csv.
    """
    user_upload_dir = Path(user_upload_dir)
    user_upload_dir.mkdir(parents=True, exist_ok=True)

    original_name = getattr(file, "name", None) or metadata.get("filename") or "upload.csv"
    if "/" in str(original_name) or "\\" in str(original_name) or Path(str(original_name)).name != str(original_name):
        raise ValueError("Filename must not contain path separators or parent directories.")
    if Path(str(original_name)).suffix.lower() != ".csv":
        raise ValueError("Only .csv dashboard uploads can be saved.")

    validated_safe_name = metadata.get("validated_safe_name")
    if validated_safe_name:
        stem = _safe_stem(Path(str(validated_safe_name)).stem)
    else:
        stem = _safe_stem(Path(original_name).stem)
    csv_path = user_upload_dir / f"{stem}.csv"
    if csv_path.exists():
        stem = f"{stem}_{datetime.now().strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:8]}"
        csv_path = user_upload_dir / f"{stem}.csv"

    if hasattr(file, "getvalue"):
        data = file.getvalue()
    elif hasattr(file, "read"):
        data = file.read()
    else:
        data = bytes(file)

    csv_path.write_bytes(data)

    metadata_path = csv_path.with_suffix(".json")
    out_metadata = dict(metadata or {})
    out_metadata.setdefault("filename", original_name)
    out_metadata.setdefault("compound_name", Path(original_name).stem)
    out_metadata.setdefault("dataset", USER_UPLOAD_SOURCE)
    out_metadata.setdefault("source_label", USER_UPLOAD_SOURCE)
    out_metadata.setdefault("saved_csv", str(csv_path))
    metadata_path.write_text(json.dumps(out_metadata, ensure_ascii=False, indent=2), encoding="utf-8")

    return {
        "csv_path": csv_path,
        "metadata_path": metadata_path,
    }


@st.cache_data(show_spinner=False)
def load_user_dashboard_uploads(upload_dir: Path) -> Tuple[pd.DataFrame, pd.DataFrame, Dict[str, Set[str]]]:
    """
    Load user dashboard uploads from a user-scoped directory.

    Each CSV must include Gene Symbol and log2_FC. log10_p is optional and is
    set to 0 when absent. Compound names come from the same-stem JSON metadata
    file when available, otherwise from the CSV filename.
    """
    upload_dir = Path(upload_dir)
    if not upload_dir.exists():
        return pd.DataFrame(), pd.DataFrame(), {}

    rows = []
    meta_rows = []
    target_map: Dict[str, Set[str]] = {}
    # Dashboard uploads are saved as direct children of
    # data/user_uploads/<user_id>/dashboard/uploads/. Do not recurse into other
    # directories; this keeps the loader scoped to the current user's upload set.
    csv_paths = sorted(p for p in upload_dir.glob("*.csv") if p.is_file())

    for csv_path in csv_paths:
        metadata_path = csv_path.with_suffix(".json")
        metadata: dict = {}
        if metadata_path.exists():
            metadata = json.loads(metadata_path.read_text(encoding="utf-8-sig"))

        df = read_table_auto(csv_path)
        gene_col = find_col(df, ["Gene Symbol", "Gene", "gene_symbol", "Symbol", "Protein"], required=True)
        fc_col = find_col(df, ["log2_FC", "log2FC", "Log2FC", "log2 fold change"], required=True)
        p_col = find_col(df, ["log10_p", "log10p", "-log10p", "neg_log10_p", "minus_log10_p"], required=False)
        psm_col = find_col(df, PSM_COUNT_COLUMNS, required=False)
        abundance_col = find_col(df, MEAN_ABUNDANCE_COLUMNS, required=False)

        compound = str(metadata.get("compound_name") or metadata.get("compound") or csv_path.stem).strip()
        compound_norm = norm_name(compound)
        targets_list = _metadata_targets(metadata)
        source_label = str(metadata.get("source_label") or metadata.get("source") or USER_UPLOAD_SOURCE).strip()

        tmp_data = {
            "dataset": USER_UPLOAD_SOURCE,
            "source": USER_UPLOAD_SOURCE,
            "source_label": source_label,
            "compound": compound,
            "compound_norm": compound_norm,
            "protein": df[gene_col].map(clean_gene_symbol),
            "raw_protein_id": df[gene_col].astype(str),
            "uniprot": "",
            "log2fc_mean": pd.to_numeric(df[fc_col], errors="coerce"),
            "log2fc_rep_count": 1,
            "log10_p": pd.to_numeric(df[p_col], errors="coerce") if p_col else 0.0,
            "source_file": str(csv_path),
        }
        if psm_col:
            tmp_data["psm_count"] = pd.to_numeric(df[psm_col], errors="coerce")
        if abundance_col:
            tmp_data["mean_abundance"] = pd.to_numeric(df[abundance_col], errors="coerce")

        tmp = pd.DataFrame(tmp_data)
        tmp = tmp[tmp["log2fc_mean"].notna() & tmp["protein"].ne("")]
        tmp, n_collapsed = _dedup_gene_symbol(tmp)
        if n_collapsed > 0:
            warnings.warn(
                f"[User upload] Collapsed {n_collapsed} duplicate Gene Symbol rows for {compound} "
                f"with the dashboard duplicate representative rule.",
                stacklevel=2,
            )
        rows.append(tmp)
        meta_rows.append({
            "dataset": USER_UPLOAD_SOURCE,
            "compound": compound,
            "compound_norm": compound_norm,
            "targets_list": targets_list,
            "indications": str(metadata.get("indications", metadata.get("indication", ""))),
            "source_label": source_label,
            "source_file": str(csv_path),
            "metadata_file": str(metadata_path) if metadata_path.exists() else "",
        })
        target_map[compound_norm] = set(targets_list)

    long_df = pd.concat(rows, ignore_index=True) if rows else pd.DataFrame()
    meta_df = pd.DataFrame(meta_rows)
    return long_df, meta_df, target_map


def combine_target_maps(*maps: Dict[str, Set[str]]) -> Dict[str, Set[str]]:
    out: Dict[str, Set[str]] = {}
    for m in maps:
        for k, v in m.items():
            out.setdefault(k, set()).update(v)
    return out


@st.cache_data(show_spinner=False)
def build_known_target_universe(public_meta: pd.DataFrame, lab_meta: pd.DataFrame) -> pd.DataFrame:
    """Build the denominator for known-target quantification coverage.

    One row = one source-compound-known target pair from the compound metadata,
    regardless of whether that target protein was quantified in the assay table.
    This is different from hit-rate denominators, which only include known targets
    that were already quantified.
    """
    rows = []
    for meta in [public_meta, lab_meta]:
        if meta is None or meta.empty:
            continue
        required = {"dataset", "compound", "compound_norm"}
        if not required.issubset(set(meta.columns)):
            continue

        for _, r in meta.iterrows():
            dataset = str(r.get("dataset", "")).strip()
            compound = str(r.get("compound", "")).strip()
            compound_norm = str(r.get("compound_norm", norm_name(compound))).strip()
            targets = r.get("targets_list", [])
            if isinstance(targets, str):
                targets = split_targets(targets)
            elif targets is None or (not isinstance(targets, (list, tuple, set))):
                targets = []
            targets = sorted({clean_gene_symbol(t) for t in targets if clean_gene_symbol(t)})

            for target in targets:
                rows.append({
                    "dataset": dataset,
                    "compound": compound,
                    "compound_norm": compound_norm,
                    "known_target": target,
                    "metadata_source_file": str(r.get("source_file", "")),
                })

    if not rows:
        return pd.DataFrame(columns=["dataset", "compound", "compound_norm", "known_target", "metadata_source_file"])

    return (
        pd.DataFrame(rows)
        .drop_duplicates(["dataset", "compound_norm", "known_target"])
        .sort_values(["dataset", "compound", "known_target"])
        .reset_index(drop=True)
    )


@st.cache_data(show_spinner=False)
def annotate_measurements(
    df: pd.DataFrame,
    target_map: Dict[str, Set[str]],
    center_by_protein_mean: bool = True,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Add known-target flags and protein-centric SD/nSD.
    """
    if df.empty:
        return df, pd.DataFrame()

    out = df.copy()
    # Avoid row-wise apply here. This can be a hotspot for large dashboards.
    target_sets = out["compound_norm"].map(lambda x: target_map.get(x, set()))
    out["targets"] = target_sets.map(lambda xs: sorted(xs))
    out["targets_str"] = out["targets"].map(lambda xs: ";".join(xs))
    out["is_known_target"] = [protein in targets for protein, targets in zip(out["protein"].values, target_sets.values)]

    stats = (
        out.groupby("protein", dropna=False)["log2fc_mean"]
        .agg(protein_mean="mean", protein_sd=lambda x: x.std(ddof=1), protein_n="count")
        .reset_index()
    )

    out = out.merge(stats, on="protein", how="left")
    out.loc[(out["protein_sd"] == 0) | (~np.isfinite(out["protein_sd"])), "protein_sd"] = np.nan

    if center_by_protein_mean:
        out["nSD_signed"] = (out["log2fc_mean"] - out["protein_mean"]) / out["protein_sd"]
    else:
        out["nSD_signed"] = out["log2fc_mean"] / out["protein_sd"]

    out["abs_nSD"] = out["nSD_signed"].abs()
    return out, stats


@st.cache_data(show_spinner=False)
def apply_thresholds(df: pd.DataFrame, nsd_threshold: float, log2fc_threshold: float) -> pd.DataFrame:
    out = df.copy()
    out["pass_nSD"] = out["abs_nSD"] > nsd_threshold
    out["pass_log2fc"] = out["log2fc_mean"].abs() > log2fc_threshold
    out["pass_both"] = out["pass_nSD"] & out["pass_log2fc"]
    out["thermal_direction"] = np.select(
        [
            out["pass_both"] & (out["log2fc_mean"] > 0),
            out["pass_both"] & (out["log2fc_mean"] < 0),
        ],
        ["Stabilizing / increased solubility", "Destabilizing / decreased solubility"],
        default="Not significant",
    )
    return out


def aggregate_pair_level(df: pd.DataFrame) -> pd.DataFrame:
    """
    If the same compound-protein appears in multiple sources, aggregate for display.
    """
    if df.empty:
        return df
    agg = (
        df.groupby(["compound", "compound_norm", "protein"], as_index=False)
        .agg(
            dataset=("dataset", lambda x: "; ".join(sorted(set(map(str, x))))),
            log2fc_mean=("log2fc_mean", "mean"),
            nSD_signed=("nSD_signed", "mean"),
            abs_nSD=("abs_nSD", "mean"),
            log10_p=("log10_p", "max"),
            is_known_target=("is_known_target", "max"),
            targets_str=("targets_str", lambda x: ";".join(sorted(set(";".join(map(str, x)).split(";")))).strip(";")),
            protein_sd=("protein_sd", "mean"),
            protein_mean=("protein_mean", "mean"),
            protein_n=("protein_n", "max"),
        )
    )
    return agg
