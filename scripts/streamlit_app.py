# -*- coding: utf-8 -*-
"""
Thermal proteome / PISA + iTSA dashboard

Run:
    pip install -r requirements.txt
    streamlit run streamlit_app.py

Default expected project layout:
    data/processed/elife-95595-supp1-v1.xlsx
    data/processed/elife-95595-supp4-v1.xlsx
    data/processed/compounds_summary.csv
    data/processed/test/*.csv
"""

from __future__ import annotations

import re
import math
import warnings
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Set, Tuple

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

try:
    from scipy.stats import pearsonr
except Exception:  # pragma: no cover
    pearsonr = None


PUBLIC_SOURCE = "Public PISA lysate"
INHOUSE_SOURCE = "In-house iTSA"
SOURCE_COLOR_MAP = {
    PUBLIC_SOURCE: "#1f77b4",  # high-contrast blue
    INHOUSE_SOURCE: "#d62728",  # high-contrast red
}


# -----------------------------
# Basic helpers
# -----------------------------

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


# -----------------------------
# Data loading
# -----------------------------

def _dedup_gene_symbol(df: pd.DataFrame) -> Tuple[pd.DataFrame, int]:
    """
    Within each (dataset, compound), collapse duplicate Gene Symbols by
    averaging all numeric columns and joining raw string ID columns with '; '.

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

    # Build per-column aggregation rules
    str_join = {"raw_protein_id", "uniprot", "source_file"}
    agg: Dict[str, object] = {}
    for col in df.columns:
        if col in key:
            continue
        if col in str_join:
            # Join unique non-empty values so raw IDs remain traceable
            agg[col] = lambda s: "; ".join(dict.fromkeys(v for v in s.astype(str) if v not in {"", "nan"}))
        elif pd.api.types.is_numeric_dtype(df[col]):
            agg[col] = "mean"
        else:
            agg[col] = "first"

    out = df.groupby(key, as_index=False, dropna=False).agg(agg)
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
            f"within compounds by averaging log2FC values.",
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

            tmp = pd.DataFrame({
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
            })
            tmp = tmp[tmp["log2fc_mean"].notna() & tmp["protein"].ne("")]
            tmp, n_collapsed = _dedup_gene_symbol(tmp)
            dedup_note = f" ({n_collapsed} duplicate Gene Symbol rows averaged)" if n_collapsed > 0 else ""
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



def format_p_value(p: float) -> str:
    if p is None or not np.isfinite(p):
        return "NA"
    if p == 0:
        return "< 1e-300"
    return f"{p:.3e}"


def pick_top_labels(df: pd.DataFrame, score_col: str, n: int = 12) -> pd.DataFrame:
    if df.empty or n <= 0 or score_col not in df.columns:
        return df.iloc[0:0].copy()
    tmp = df.copy()
    tmp = tmp[np.isfinite(tmp[score_col])]
    if tmp.empty:
        return tmp
    return tmp.sort_values(score_col, ascending=False).head(n).copy()


def add_text_labels(
    fig: go.Figure,
    df: pd.DataFrame,
    x_col: str,
    y_col: str,
    text_col: str,
    textposition: str = "top center",
) -> go.Figure:
    if df.empty:
        return fig
    fig.add_trace(
        go.Scatter(
            x=df[x_col],
            y=df[y_col],
            mode="text",
            text=df[text_col],
            textposition=textposition,
            textfont=dict(size=11, color="black"),
            showlegend=False,
            hoverinfo="skip",
        )
    )
    return fig


def filter_visible_range(
    df: pd.DataFrame,
    x_col: str,
    y_col: str,
    x_range: Optional[Sequence[float]] = None,
    y_range: Optional[Sequence[float]] = None,
) -> pd.DataFrame:
    out = df.copy()
    if x_range is not None and len(x_range) == 2:
        lo, hi = sorted([float(x_range[0]), float(x_range[1])])
        out = out[(out[x_col] >= lo) & (out[x_col] <= hi)]
    if y_range is not None and len(y_range) == 2:
        lo, hi = sorted([float(y_range[0]), float(y_range[1])])
        out = out[(out[y_col] >= lo) & (out[y_col] <= hi)]
    return out


def robust_outlier_score(
    df: pd.DataFrame,
    x_col: str,
    y_col: str,
    x_threshold: Optional[float] = None,
    y_threshold: Optional[float] = None,
) -> pd.Series:
    if df.empty:
        return pd.Series(dtype=float)

    def _mad_z(s: pd.Series) -> pd.Series:
        s = pd.to_numeric(s, errors="coerce")
        med = s.median()
        mad = (s - med).abs().median()
        if not np.isfinite(mad) or mad == 0:
            sd = s.std(ddof=1)
            if not np.isfinite(sd) or sd == 0:
                return pd.Series(np.zeros(len(s)), index=s.index)
            return (s - med).abs() / sd
        return (s - med).abs() / (1.4826 * mad)

    zx = _mad_z(df[x_col])
    zy = _mad_z(df[y_col])
    score = np.sqrt(zx.fillna(0) ** 2 + zy.fillna(0) ** 2)
    if x_threshold is not None and x_threshold > 0:
        score = score + (pd.to_numeric(df[x_col], errors="coerce").abs() / x_threshold).fillna(0)
    if y_threshold is not None and y_threshold > 0:
        score = score + (pd.to_numeric(df[y_col], errors="coerce").abs() / y_threshold).fillna(0)
    return score


# -----------------------------
# Plot helpers
# -----------------------------

def empty_fig(message: str = "No data available") -> go.Figure:
    fig = go.Figure()
    fig.add_annotation(text=message, x=0.5, y=0.5, showarrow=False, xref="paper", yref="paper")
    fig.update_layout(height=450)
    return fig


def add_fc_nsd_threshold_boxes(
    fig: go.Figure,
    x_min: float,
    x_max: float,
    y_max: float,
    fc_threshold: float,
    nsd_threshold: float,
    y_min: float = 0.0,
) -> go.Figure:
    fig.add_shape(
        type="rect",
        x0=fc_threshold,
        x1=x_max,
        y0=nsd_threshold,
        y1=y_max,
        line=dict(width=0),
        fillcolor="rgba(30, 144, 255, 0.13)",
        layer="below",
    )
    fig.add_shape(
        type="rect",
        x0=x_min,
        x1=-fc_threshold,
        y0=nsd_threshold,
        y1=y_max,
        line=dict(width=0),
        fillcolor="rgba(255, 140, 0, 0.16)",
        layer="below",
    )
    fig.add_vline(x=fc_threshold, line_dash="dash", line_color="rgba(30, 144, 255, 0.5)")
    fig.add_vline(x=-fc_threshold, line_dash="dash", line_color="rgba(255, 140, 0, 0.55)")
    fig.add_hline(y=nsd_threshold, line_dash="dash", line_color="rgba(34, 139, 34, 0.65)")
    return fig


def add_fc_signed_nsd_threshold_boxes(
    fig: go.Figure,
    x_min: float,
    x_max: float,
    y_min: float,
    y_max: float,
    fc_threshold: float,
    nsd_threshold: float,
) -> go.Figure:
    fig.add_shape(
        type="rect",
        x0=fc_threshold,
        x1=x_max,
        y0=nsd_threshold,
        y1=y_max,
        line=dict(width=0),
        fillcolor="rgba(30, 144, 255, 0.13)",
        layer="below",
    )
    fig.add_shape(
        type="rect",
        x0=x_min,
        x1=-fc_threshold,
        y0=y_min,
        y1=-nsd_threshold,
        line=dict(width=0),
        fillcolor="rgba(255, 140, 0, 0.16)",
        layer="below",
    )
    fig.add_vline(x=fc_threshold, line_dash="dash", line_color="rgba(30, 144, 255, 0.5)")
    fig.add_vline(x=-fc_threshold, line_dash="dash", line_color="rgba(255, 140, 0, 0.55)")
    fig.add_hline(y=nsd_threshold, line_dash="dash", line_color="rgba(34, 139, 34, 0.65)")
    fig.add_hline(y=-nsd_threshold, line_dash="dash", line_color="rgba(34, 139, 34, 0.65)")
    return fig

def _directional_hit_mask(df: pd.DataFrame, nsd_threshold: float, log2fc_threshold: float) -> pd.Series:
    """Directional hit used for known-target hit-rate plots.

    This is stricter than `pass_both`, because it requires log2FC and signed nSD
    to pass thresholds in the same direction.
    """
    if df.empty:
        return pd.Series(dtype=bool)
    return (
        ((df["nSD_signed"] > nsd_threshold) & (df["log2fc_mean"] > log2fc_threshold)) |
        ((df["nSD_signed"] < -nsd_threshold) & (df["log2fc_mean"] < -log2fc_threshold))
    ).fillna(False)


@st.cache_data(show_spinner=False)
def compute_known_target_pair_details(df: pd.DataFrame, nsd_threshold: float, log2fc_threshold: float) -> pd.DataFrame:
    """
    One row per source-compound-known-target protein pair.

    Columns intentionally include each intermediate flag so the hit-rate numbers
    can be audited directly from the table.
    """
    if df.empty:
        return pd.DataFrame()

    sub = df[df["is_known_target"]].copy()
    if sub.empty:
        return pd.DataFrame()

    sub["known_target_hit_directional"] = _directional_hit_mask(sub, nsd_threshold, log2fc_threshold)
    sub["pass_both_abs"] = sub["pass_both"].fillna(False).astype(bool)
    sub["direction_mismatch_after_abs_pass"] = sub["pass_both_abs"] & (~sub["known_target_hit_directional"])

    # In case duplicated rows exist for the same dataset-compound-protein, collapse them.
    detail = (
        sub.groupby(["dataset", "compound", "compound_norm", "protein"], observed=True, as_index=False)
        .agg(
            targets_str=("targets_str", lambda x: ";".join(sorted({p for s in x.fillna("").astype(str) for p in s.split(";") if p}))),
            n_source_rows=("protein", "size"),
            log2fc_mean=("log2fc_mean", "mean"),
            nSD_signed=("nSD_signed", "mean"),
            abs_nSD=("abs_nSD", "mean"),
            log10_p=("log10_p", "max"),
            pass_nSD=("pass_nSD", "max"),
            pass_log2fc=("pass_log2fc", "max"),
            pass_both_abs=("pass_both_abs", "max"),
            known_target_hit_directional=("known_target_hit_directional", "max"),
            direction_mismatch_after_abs_pass=("direction_mismatch_after_abs_pass", "max"),
            thermal_direction=("thermal_direction", lambda x: "; ".join(sorted(set(map(str, x))))),
            source_file=("source_file", lambda x: "; ".join(sorted(set(map(str, x))))),
        )
    )

    # Recompute the directional call from the displayed mean values as a sanity/audit column.
    detail["known_target_hit_from_displayed_mean"] = _directional_hit_mask(detail, nsd_threshold, log2fc_threshold)
    detail["hit_call"] = np.select(
        [
            detail["known_target_hit_directional"] & (detail["log2fc_mean"] > 0),
            detail["known_target_hit_directional"] & (detail["log2fc_mean"] < 0),
            detail["direction_mismatch_after_abs_pass"],
            detail["pass_log2fc"] & (~detail["pass_nSD"]),
            detail["pass_nSD"] & (~detail["pass_log2fc"]),
        ],
        [
            "Directional hit: stabilized",
            "Directional hit: destabilized",
            "Pass absolute filters, but direction mismatch",
            "Only |log2FC| passes",
            "Only |nSD| passes",
        ],
        default="Not hit",
    )
    detail["outlier_score"] = robust_outlier_score(detail, "log2fc_mean", "nSD_signed", log2fc_threshold, nsd_threshold)
    return detail.sort_values(["dataset", "known_target_hit_directional", "outlier_score"], ascending=[True, False, False])


@st.cache_data(show_spinner=False)
def compute_known_target_compound_details(pair_details: pd.DataFrame) -> pd.DataFrame:
    """Compound-level audit table built from known-target pair details."""
    if pair_details.empty:
        return pd.DataFrame()

    def _join_true_proteins(group: pd.DataFrame, flag_col: str) -> str:
        vals = group.loc[group[flag_col].fillna(False).astype(bool), "protein"].dropna().astype(str).unique().tolist()
        return ";".join(sorted(vals))

    rows = []
    for (dataset, compound), g in pair_details.groupby(["dataset", "compound"], observed=True):
        n_pairs = int(len(g))
        n_hit = int(g["known_target_hit_directional"].fillna(False).sum())
        n_abs_pass = int(g["pass_both_abs"].fillna(False).sum())
        rows.append({
            "dataset": dataset,
            "compound": compound,
            "n_quantified_known_target_pairs": n_pairs,
            "n_directional_hit_pairs": n_hit,
            "n_abs_pass_pairs": n_abs_pass,
            "n_abs_pass_direction_mismatch_pairs": int(g["direction_mismatch_after_abs_pass"].fillna(False).sum()),
            "any_known_target_hit": n_hit > 0,
            "known_target_hit_rate_within_compound": n_hit / n_pairs if n_pairs else np.nan,
            "hit_targets": _join_true_proteins(g, "known_target_hit_directional"),
            "abs_pass_targets": _join_true_proteins(g, "pass_both_abs"),
            "direction_mismatch_targets": _join_true_proteins(g, "direction_mismatch_after_abs_pass"),
            "all_quantified_known_targets": ";".join(sorted(g["protein"].dropna().astype(str).unique().tolist())),
            "max_abs_nSD": float(g["abs_nSD"].max()) if g["abs_nSD"].notna().any() else np.nan,
            "max_abs_log2fc": float(g["log2fc_mean"].abs().max()) if g["log2fc_mean"].notna().any() else np.nan,
        })
    return pd.DataFrame(rows).sort_values(["dataset", "any_known_target_hit", "n_directional_hit_pairs", "max_abs_nSD"], ascending=[True, False, False, False])


@st.cache_data(show_spinner=False)
def compute_known_target_hit_rate(df: pd.DataFrame, nsd_threshold: float, log2fc_threshold: float) -> pd.DataFrame:
    detail = compute_known_target_pair_details(df, nsd_threshold, log2fc_threshold)
    if detail.empty:
        return pd.DataFrame()
    tab = (
        detail.groupby("dataset", observed=True)
        .agg(
            quantified_known_target_pairs=("protein", "count"),
            hit_known_target_pairs=("known_target_hit_directional", lambda x: int(pd.Series(x).fillna(False).sum())),
            abs_pass_known_target_pairs=("pass_both_abs", lambda x: int(pd.Series(x).fillna(False).sum())),
            abs_pass_direction_mismatch_pairs=("direction_mismatch_after_abs_pass", lambda x: int(pd.Series(x).fillna(False).sum())),
        )
        .reset_index()
    )
    tab["known_target_hit_rate"] = np.where(
        tab["quantified_known_target_pairs"] > 0,
        tab["hit_known_target_pairs"] / tab["quantified_known_target_pairs"],
        np.nan,
    )
    return tab


@st.cache_data(show_spinner=False)
def plot_known_target_hit_rate_by_source(df: pd.DataFrame, nsd_threshold: float, log2fc_threshold: float) -> Tuple[go.Figure, pd.DataFrame]:
    tab = compute_known_target_hit_rate(df, nsd_threshold, log2fc_threshold)
    if tab.empty:
        return empty_fig("No quantified known target rows found."), tab
    fig = px.bar(
        tab,
        x="dataset",
        y="known_target_hit_rate",
        color="dataset",
        color_discrete_map=SOURCE_COLOR_MAP,
        text=tab["known_target_hit_rate"].map(lambda x: f"{x:.1%}" if np.isfinite(x) else "NA"),
        hover_data=[
            "quantified_known_target_pairs",
            "hit_known_target_pairs",
            "abs_pass_known_target_pairs",
            "abs_pass_direction_mismatch_pairs",
        ],
        title="Known target hit rate by source (pair level; directional)",
    )
    fig.update_traces(textposition="outside")
    fig.update_layout(yaxis_title="Hit rate", xaxis_title="Source", height=420, showlegend=False)
    fig.update_yaxes(tickformat=".0%", range=[0, 1])
    return fig, tab


@st.cache_data(show_spinner=False)
def compute_compound_level_known_target_hit_rate(df: pd.DataFrame, nsd_threshold: float, log2fc_threshold: float) -> pd.DataFrame:
    pair_detail = compute_known_target_pair_details(df, nsd_threshold, log2fc_threshold)
    compound_detail = compute_known_target_compound_details(pair_detail)
    if compound_detail.empty:
        return pd.DataFrame()
    tab = (
        compound_detail.groupby("dataset", observed=True)
        .agg(
            compounds_with_known_targets=("compound", "nunique"),
            hit_compounds=("any_known_target_hit", lambda x: int(pd.Series(x).fillna(False).sum())),
            total_quantified_known_target_pairs=("n_quantified_known_target_pairs", "sum"),
            total_directional_hit_pairs=("n_directional_hit_pairs", "sum"),
        )
        .reset_index()
    )
    tab["compound_level_known_target_hit_rate"] = np.where(
        tab["compounds_with_known_targets"] > 0,
        tab["hit_compounds"] / tab["compounds_with_known_targets"],
        np.nan,
    )
    return tab


@st.cache_data(show_spinner=False)
def plot_compound_level_known_target_hit_rate(df: pd.DataFrame, nsd_threshold: float, log2fc_threshold: float) -> Tuple[go.Figure, pd.DataFrame]:
    tab = compute_compound_level_known_target_hit_rate(df, nsd_threshold, log2fc_threshold)
    if tab.empty:
        return empty_fig("No compounds with quantified known targets found."), tab
    fig = px.bar(
        tab,
        x="dataset",
        y="compound_level_known_target_hit_rate",
        color="dataset",
        color_discrete_map=SOURCE_COLOR_MAP,
        text=tab["compound_level_known_target_hit_rate"].map(lambda x: f"{x:.1%}" if np.isfinite(x) else "NA"),
        hover_data=[
            "compounds_with_known_targets",
            "hit_compounds",
            "total_quantified_known_target_pairs",
            "total_directional_hit_pairs",
        ],
        title="Known target hit rate by source (compound level; directional)",
    )
    fig.update_traces(textposition="outside")
    fig.update_layout(yaxis_title="Hit rate", xaxis_title="Source", height=420, showlegend=False)
    fig.update_yaxes(tickformat=".0%", range=[0, 1])
    return fig, tab


@st.cache_data(show_spinner=False)
def compute_known_target_quantification_pair_details(known_target_universe: pd.DataFrame, df: pd.DataFrame) -> pd.DataFrame:
    """Audit table for known-target quantification coverage.

    Denominator: all source-compound-known target pairs from metadata.
    Numerator: those known-target proteins detected/quantified in that same source-compound table.
    """
    if known_target_universe is None or known_target_universe.empty:
        return pd.DataFrame()

    universe = known_target_universe.copy()
    universe["known_target"] = universe["known_target"].map(clean_gene_symbol)

    if df is None or df.empty:
        out = universe.copy()
        out["known_target_quantified"] = False
        out["n_measurement_rows"] = 0
        out["log2fc_mean"] = np.nan
        out["nSD_signed"] = np.nan
        out["abs_nSD"] = np.nan
        out["log10_p"] = np.nan
        out["measurement_source_file"] = ""
        return out

    quantified = (
        df.groupby(["dataset", "compound_norm", "protein"], observed=True, as_index=False)
        .agg(
            n_measurement_rows=("protein", "size"),
            log2fc_mean=("log2fc_mean", "mean"),
            nSD_signed=("nSD_signed", "mean"),
            abs_nSD=("abs_nSD", "mean"),
            log10_p=("log10_p", "max"),
            measurement_source_file=("source_file", lambda x: "; ".join(sorted(set(map(str, x))))),
        )
        .rename(columns={"protein": "known_target"})
    )

    out = universe.merge(
        quantified,
        on=["dataset", "compound_norm", "known_target"],
        how="left",
    )
    out["n_measurement_rows"] = out["n_measurement_rows"].fillna(0).astype(int)
    out["known_target_quantified"] = out["n_measurement_rows"] > 0
    out["measurement_source_file"] = out["measurement_source_file"].fillna("")
    return out.sort_values(["dataset", "known_target_quantified", "compound", "known_target"], ascending=[True, False, True, True])


@st.cache_data(show_spinner=False)
def compute_known_target_quantification_compound_details(pair_coverage: pd.DataFrame) -> pd.DataFrame:
    """Compound-level known-target coverage table built from pair coverage."""
    if pair_coverage is None or pair_coverage.empty:
        return pd.DataFrame()

    rows = []
    for (dataset, compound, compound_norm), g in pair_coverage.groupby(["dataset", "compound", "compound_norm"], observed=True):
        known_targets = sorted(g["known_target"].dropna().astype(str).unique().tolist())
        quantified_targets = sorted(g.loc[g["known_target_quantified"].fillna(False), "known_target"].dropna().astype(str).unique().tolist())
        missing_targets = sorted(set(known_targets) - set(quantified_targets))
        n_known = len(known_targets)
        n_quant = len(quantified_targets)
        rows.append({
            "dataset": dataset,
            "compound": compound,
            "compound_norm": compound_norm,
            "n_known_targets_from_metadata": n_known,
            "n_quantified_known_targets": n_quant,
            "known_target_quantification_rate_within_compound": n_quant / n_known if n_known else np.nan,
            "any_known_target_quantified": n_quant > 0,
            "all_known_targets_quantified": (n_known > 0 and n_quant == n_known),
            "all_known_targets_from_metadata": ";".join(known_targets),
            "quantified_known_targets": ";".join(quantified_targets),
            "missing_known_targets": ";".join(missing_targets),
        })

    return pd.DataFrame(rows).sort_values(
        ["dataset", "any_known_target_quantified", "known_target_quantification_rate_within_compound", "compound"],
        ascending=[True, False, False, True],
    )


@st.cache_data(show_spinner=False)
def compute_known_target_pair_quantification_rate(known_target_universe: pd.DataFrame, df: pd.DataFrame) -> pd.DataFrame:
    pair_coverage = compute_known_target_quantification_pair_details(known_target_universe, df)
    if pair_coverage.empty:
        return pd.DataFrame()
    tab = (
        pair_coverage.groupby("dataset", observed=True)
        .agg(
            all_known_target_pairs_from_metadata=("known_target", "count"),
            quantified_known_target_pairs=("known_target_quantified", lambda x: int(pd.Series(x).fillna(False).sum())),
        )
        .reset_index()
    )
    tab["known_target_pair_quantification_rate"] = np.where(
        tab["all_known_target_pairs_from_metadata"] > 0,
        tab["quantified_known_target_pairs"] / tab["all_known_target_pairs_from_metadata"],
        np.nan,
    )
    return tab


@st.cache_data(show_spinner=False)
def plot_known_target_pair_quantification_rate(known_target_universe: pd.DataFrame, df: pd.DataFrame) -> Tuple[go.Figure, pd.DataFrame]:
    tab = compute_known_target_pair_quantification_rate(known_target_universe, df)
    if tab.empty:
        return empty_fig("No known-target metadata available."), tab
    fig = px.bar(
        tab,
        x="dataset",
        y="known_target_pair_quantification_rate",
        color="dataset",
        color_discrete_map=SOURCE_COLOR_MAP,
        text=tab["known_target_pair_quantification_rate"].map(lambda x: f"{x:.1%}" if np.isfinite(x) else "NA"),
        hover_data=["all_known_target_pairs_from_metadata", "quantified_known_target_pairs"],
        title="Known-target quantification coverage by source (pair level)",
    )
    fig.update_traces(textposition="outside")
    fig.update_layout(yaxis_title="Quantified / all known target pairs", xaxis_title="Source", height=420, showlegend=False)
    fig.update_yaxes(tickformat=".0%", range=[0, 1])
    return fig, tab


@st.cache_data(show_spinner=False)
def compute_known_target_compound_quantification_rate(known_target_universe: pd.DataFrame, df: pd.DataFrame) -> pd.DataFrame:
    pair_coverage = compute_known_target_quantification_pair_details(known_target_universe, df)
    compound_coverage = compute_known_target_quantification_compound_details(pair_coverage)
    if compound_coverage.empty:
        return pd.DataFrame()
    tab = (
        compound_coverage.groupby("dataset", observed=True)
        .agg(
            all_compounds_with_known_targets_from_metadata=("compound", "nunique"),
            compounds_with_any_known_target_quantified=("any_known_target_quantified", lambda x: int(pd.Series(x).fillna(False).sum())),
            compounds_with_all_known_targets_quantified=("all_known_targets_quantified", lambda x: int(pd.Series(x).fillna(False).sum())),
            total_known_target_pairs_from_metadata=("n_known_targets_from_metadata", "sum"),
            total_quantified_known_target_pairs=("n_quantified_known_targets", "sum"),
            mean_within_compound_target_coverage=("known_target_quantification_rate_within_compound", "mean"),
        )
        .reset_index()
    )
    tab["compound_level_known_target_quantification_rate"] = np.where(
        tab["all_compounds_with_known_targets_from_metadata"] > 0,
        tab["compounds_with_any_known_target_quantified"] / tab["all_compounds_with_known_targets_from_metadata"],
        np.nan,
    )
    return tab


@st.cache_data(show_spinner=False)
def plot_known_target_compound_quantification_rate(known_target_universe: pd.DataFrame, df: pd.DataFrame) -> Tuple[go.Figure, pd.DataFrame]:
    tab = compute_known_target_compound_quantification_rate(known_target_universe, df)
    if tab.empty:
        return empty_fig("No compounds with known-target metadata available."), tab
    fig = px.bar(
        tab,
        x="dataset",
        y="compound_level_known_target_quantification_rate",
        color="dataset",
        color_discrete_map=SOURCE_COLOR_MAP,
        text=tab["compound_level_known_target_quantification_rate"].map(lambda x: f"{x:.1%}" if np.isfinite(x) else "NA"),
        hover_data=[
            "all_compounds_with_known_targets_from_metadata",
            "compounds_with_any_known_target_quantified",
            "compounds_with_all_known_targets_quantified",
            "total_known_target_pairs_from_metadata",
            "total_quantified_known_target_pairs",
            "mean_within_compound_target_coverage",
        ],
        title="Known-target quantification coverage by source (compound level)",
    )
    fig.update_traces(textposition="outside")
    fig.update_layout(yaxis_title="Compounds with ≥1 quantified known target", xaxis_title="Source", height=420, showlegend=False)
    fig.update_yaxes(tickformat=".0%", range=[0, 1])
    return fig, tab


@st.cache_data(show_spinner=False)
def plot_protein_counts(df: pd.DataFrame) -> Tuple[go.Figure, pd.DataFrame, float, float]:
    counts = (
        df.groupby(["dataset", "compound"], as_index=False)
        .agg(n_quantified_proteins=("protein", "nunique"))
        .sort_values("n_quantified_proteins", ascending=False)
    )
    if counts.empty:
        return empty_fig(), counts, np.nan, np.nan
    mu = counts["n_quantified_proteins"].mean()
    sd = counts["n_quantified_proteins"].std(ddof=1)
    fig = px.bar(
        counts,
        x="compound",
        y="n_quantified_proteins",
        color="dataset",
        color_discrete_map=SOURCE_COLOR_MAP,
        hover_data=["dataset", "compound", "n_quantified_proteins"],
        title="Quantified protein count per compound",
    )
    fig.add_hline(y=mu, line_dash="solid", annotation_text=f"mean={mu:.1f}", annotation_position="top left")
    if np.isfinite(sd):
        fig.add_hrect(y0=mu - sd, y1=mu + sd, line_width=0, fillcolor="gray", opacity=0.12)
    fig.update_layout(xaxis_title="Compound", yaxis_title="Number of quantified proteins", height=520)
    fig.update_xaxes(tickangle=60)
    return fig, counts, mu, sd


@st.cache_data(show_spinner=False)
def compute_source_protein_sets(df: pd.DataFrame) -> Tuple[pd.DataFrame, Dict[str, Set[str]]]:
    """Union quantified proteins within each source."""
    if df.empty:
        return pd.DataFrame(), {}
    sets = {
        dataset: set(sub["protein"].dropna().astype(str))
        for dataset, sub in df.groupby("dataset", observed=True)
    }
    rows = []
    datasets = sorted(sets)
    for dataset in datasets:
        other_sets = [sets[d] for d in datasets if d != dataset]
        other_union = set().union(*other_sets) if other_sets else set()
        rows.append({
            "dataset": dataset,
            "n_union_quantified_proteins": len(sets[dataset]),
            "n_unique_to_this_source": len(sets[dataset] - other_union),
            "n_shared_with_other_sources": len(sets[dataset] & other_union),
        })
    return pd.DataFrame(rows), sets


@st.cache_data(show_spinner=False)
def compute_source_overlap_tables(df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Precompute source-level protein-set overlap, quantified frequency and cross-compound SD.
    Frequency means number of distinct compounds in which the protein was quantified for that source.
    """
    if df.empty:
        return pd.DataFrame(), pd.DataFrame(), pd.DataFrame()

    pair = df[["dataset", "compound", "protein", "log2fc_mean"]].dropna(subset=["dataset", "compound", "protein"]).copy()
    pair["protein"] = pair["protein"].astype(str)
    pair_mean = (
        pair.groupby(["dataset", "protein", "compound"], observed=True, as_index=False)
        .agg(log2fc_mean=("log2fc_mean", "mean"))
    )

    source_sets = {
        dataset: set(sub["protein"].unique())
        for dataset, sub in pair_mean.groupby("dataset", observed=True)
    }
    if PUBLIC_SOURCE not in source_sets or INHOUSE_SOURCE not in source_sets:
        return pd.DataFrame(), pd.DataFrame(), pd.DataFrame()

    public_set = source_sets[PUBLIC_SOURCE]
    inhouse_set = source_sets[INHOUSE_SOURCE]
    overlap_summary = pd.DataFrame([{
        "Public PISA union": len(public_set),
        "In-house iTSA union": len(inhouse_set),
        "Intersection": len(public_set & inhouse_set),
        "Public only": len(public_set - inhouse_set),
        "In-house only": len(inhouse_set - public_set),
    }])

    freq = (
        pair_mean.groupby(["dataset", "protein"], observed=True)
        .agg(n_compounds_quantified=("compound", "nunique"))
        .reset_index()
        .pivot(index="protein", columns="dataset", values="n_compounds_quantified")
        .reset_index()
        .rename_axis(None, axis=1)
    )
    if PUBLIC_SOURCE in freq.columns and INHOUSE_SOURCE in freq.columns:
        freq_scatter = freq.dropna(subset=[PUBLIC_SOURCE, INHOUSE_SOURCE]).copy()
        freq_scatter = freq_scatter.rename(columns={PUBLIC_SOURCE: "Public PISA frequency", INHOUSE_SOURCE: "In-house iTSA frequency"})
        freq_scatter["total_frequency"] = freq_scatter["Public PISA frequency"] + freq_scatter["In-house iTSA frequency"]
    else:
        freq_scatter = pd.DataFrame()

    sd_tab = (
        pair_mean.groupby(["dataset", "protein"], observed=True)
        .agg(
            log2fc_sd_across_compounds=("log2fc_mean", lambda x: x.std(ddof=1)),
            n_compounds=("compound", "nunique"),
        )
        .reset_index()
    )
    sd_wide = sd_tab.pivot(index="protein", columns="dataset", values="log2fc_sd_across_compounds").reset_index().rename_axis(None, axis=1)
    n_wide = sd_tab.pivot(index="protein", columns="dataset", values="n_compounds").reset_index().rename_axis(None, axis=1)
    if PUBLIC_SOURCE in sd_wide.columns and INHOUSE_SOURCE in sd_wide.columns:
        sd_scatter = sd_wide.dropna(subset=[PUBLIC_SOURCE, INHOUSE_SOURCE]).copy()
        sd_scatter = sd_scatter.rename(columns={PUBLIC_SOURCE: "Public PISA SD", INHOUSE_SOURCE: "In-house iTSA SD"})
        if PUBLIC_SOURCE in n_wide.columns:
            sd_scatter = sd_scatter.merge(n_wide[["protein", PUBLIC_SOURCE]].rename(columns={PUBLIC_SOURCE: "Public PISA n_compounds"}), on="protein", how="left")
        if INHOUSE_SOURCE in n_wide.columns:
            sd_scatter = sd_scatter.merge(n_wide[["protein", INHOUSE_SOURCE]].rename(columns={INHOUSE_SOURCE: "In-house iTSA n_compounds"}), on="protein", how="left")
        sd_scatter["mean_sd"] = sd_scatter[["Public PISA SD", "In-house iTSA SD"]].mean(axis=1)
    else:
        sd_scatter = pd.DataFrame()

    return overlap_summary, freq_scatter, sd_scatter


def _add_identity_line(fig: go.Figure, x: pd.Series, y: pd.Series) -> go.Figure:
    vals = pd.concat([pd.to_numeric(x, errors="coerce"), pd.to_numeric(y, errors="coerce")]).dropna()
    if vals.empty:
        return fig
    lo = 0.0 if vals.min() >= 0 else float(vals.min())
    hi = float(vals.max())
    fig.add_trace(
        go.Scatter(
            x=[lo, hi],
            y=[lo, hi],
            mode="lines",
            line=dict(color="rgba(0,0,0,0.35)", dash="dash"),
            showlegend=False,
            hoverinfo="skip",
        )
    )
    return fig


@st.cache_data(show_spinner=False)
def plot_source_protein_venn(df: pd.DataFrame) -> Tuple[go.Figure, pd.DataFrame]:
    overlap_summary, _, _ = compute_source_overlap_tables(df)
    if overlap_summary.empty:
        return empty_fig("Need both Public PISA and In-house iTSA data for source overlap."), overlap_summary

    row = overlap_summary.iloc[0]
    public_only = int(row["Public only"])
    inhouse_only = int(row["In-house only"])
    intersection = int(row["Intersection"])

    fig = go.Figure()
    fig.add_shape(type="circle", xref="x", yref="y", x0=0.0, y0=0.0, x1=1.25, y1=1.25,
                  fillcolor="rgba(31,119,180,0.35)", line=dict(color=SOURCE_COLOR_MAP[PUBLIC_SOURCE], width=3))
    fig.add_shape(type="circle", xref="x", yref="y", x0=0.75, y0=0.0, x1=2.0, y1=1.25,
                  fillcolor="rgba(214,39,40,0.35)", line=dict(color=SOURCE_COLOR_MAP[INHOUSE_SOURCE], width=3))
    fig.add_trace(go.Scatter(x=[0.45, 1.0, 1.55], y=[0.62, 0.62, 0.62], mode="text",
                             text=[f"Public only<br><b>{public_only:,}</b>", f"Intersection<br><b>{intersection:,}</b>", f"In-house only<br><b>{inhouse_only:,}</b>"],
                             textfont=dict(size=18), showlegend=False, hoverinfo="skip"))
    fig.add_annotation(x=0.25, y=1.28, text=f"Public PISA union: {int(row['Public PISA union']):,}", showarrow=False,
                       font=dict(color=SOURCE_COLOR_MAP[PUBLIC_SOURCE], size=14))
    fig.add_annotation(x=1.75, y=1.28, text=f"In-house iTSA union: {int(row['In-house iTSA union']):,}", showarrow=False,
                       font=dict(color=SOURCE_COLOR_MAP[INHOUSE_SOURCE], size=14))
    fig.update_xaxes(visible=False, range=[-0.15, 2.15])
    fig.update_yaxes(visible=False, range=[-0.1, 1.45], scaleanchor="x", scaleratio=1)
    fig.update_layout(title="Union quantified proteins by source", height=430, margin=dict(l=20, r=20, t=70, b=20), plot_bgcolor="white")
    return fig, overlap_summary


@st.cache_data(show_spinner=False)
def plot_source_quant_frequency_scatter(df: pd.DataFrame) -> Tuple[go.Figure, pd.DataFrame]:
    _, freq_scatter, _ = compute_source_overlap_tables(df)
    if freq_scatter.empty:
        return empty_fig("No intersection proteins quantified in both sources."), freq_scatter
    fig = go.Figure()
    fig.add_trace(
        go.Scattergl(
            x=freq_scatter["Public PISA frequency"],
            y=freq_scatter["In-house iTSA frequency"],
            mode="markers",
            marker=dict(size=7, color="rgba(70,70,70,0.65)", line=dict(width=0.2, color="black")),
            text=freq_scatter["protein"],
            customdata=np.column_stack([freq_scatter["total_frequency"]]),
            hovertemplate="Protein=%{text}<br>Public PISA frequency=%{x}<br>In-house iTSA frequency=%{y}<br>Total frequency=%{customdata[0]}<extra></extra>",
            showlegend=False,
        )
    )
    fig = _add_identity_line(fig, freq_scatter["Public PISA frequency"], freq_scatter["In-house iTSA frequency"])
    fig.update_layout(
        title="Quantified frequency for intersection proteins across compounds",
        xaxis_title="Public PISA: # compounds quantified",
        yaxis_title="In-house iTSA: # compounds quantified",
        height=520,
    )
    return fig, freq_scatter


@st.cache_data(show_spinner=False)
def plot_all_log2fc_hist(df: pd.DataFrame) -> Tuple[go.Figure, pd.DataFrame]:
    vals = df["log2fc_mean"].dropna()
    if vals.empty:
        return empty_fig(), pd.DataFrame()

    stats_rows = [{"dataset": "Overall", "mu": vals.mean(), "sd": vals.std(ddof=1), "n": int(vals.shape[0])}]
    for dataset, sub in df.groupby("dataset", observed=True):
        sub_vals = sub["log2fc_mean"].dropna()
        stats_rows.append({
            "dataset": dataset,
            "mu": sub_vals.mean() if len(sub_vals) else np.nan,
            "sd": sub_vals.std(ddof=1) if len(sub_vals) > 1 else np.nan,
            "n": int(sub_vals.shape[0]),
        })
    stats_df = pd.DataFrame(stats_rows)

    fig = px.histogram(
        df,
        x="log2fc_mean",
        color="dataset",
        color_discrete_map=SOURCE_COLOR_MAP,
        nbins=120,
        marginal="box",
        barmode="overlay",
        opacity=0.70,
        title="Histogram of log2 fold-change values across all measurements",
    )
    overall_mu = stats_rows[0]["mu"]
    overall_sd = stats_rows[0]["sd"]
    # With marginal='box', Plotly subplots can duplicate add_vline annotation_text.
    # Use plain lines plus one paper-level annotation instead.
    fig.add_vline(x=overall_mu, line_dash="solid", line_color="black")
    if np.isfinite(overall_sd):
        fig.add_vline(x=overall_mu + overall_sd, line_dash="dash", line_color="rgba(0,0,0,0.55)")
        fig.add_vline(x=overall_mu - overall_sd, line_dash="dash", line_color="rgba(0,0,0,0.55)")
    fig.add_annotation(
        x=0.99,
        y=0.98,
        xref="paper",
        yref="paper",
        xanchor="right",
        yanchor="top",
        showarrow=False,
        align="left",
        bgcolor="rgba(255,255,255,0.85)",
        bordercolor="rgba(0,0,0,0.25)",
        borderwidth=1,
        text=f"Overall μ={overall_mu:.4f}<br>Overall SD={overall_sd:.4f}" if np.isfinite(overall_sd) else f"Overall μ={overall_mu:.4f}",
    )
    fig.update_layout(xaxis_title="mean log2FC", yaxis_title="Number of measurements", height=520)
    return fig, stats_df


@st.cache_data(show_spinner=False)
def plot_source_sd_scatter(df: pd.DataFrame) -> Tuple[go.Figure, pd.DataFrame]:
    _, _, sd_scatter = compute_source_overlap_tables(df)
    if sd_scatter.empty:
        return empty_fig("No intersection proteins with cross-compound SD in both sources."), sd_scatter
    fig = go.Figure()
    custom_cols = ["Public PISA n_compounds", "In-house iTSA n_compounds"]
    for col in custom_cols:
        if col not in sd_scatter.columns:
            sd_scatter[col] = np.nan
    fig.add_trace(
        go.Scattergl(
            x=sd_scatter["Public PISA SD"],
            y=sd_scatter["In-house iTSA SD"],
            mode="markers",
            marker=dict(size=7, color="rgba(70,70,70,0.65)", line=dict(width=0.2, color="black")),
            text=sd_scatter["protein"],
            customdata=np.column_stack([sd_scatter["Public PISA n_compounds"], sd_scatter["In-house iTSA n_compounds"]]),
            hovertemplate=(
                "Protein=%{text}<br>Public PISA SD=%{x:.4f}<br>In-house iTSA SD=%{y:.4f}"
                "<br>Public n compounds=%{customdata[0]}<br>In-house n compounds=%{customdata[1]}<extra></extra>"
            ),
            showlegend=False,
        )
    )
    fig = _add_identity_line(fig, sd_scatter["Public PISA SD"], sd_scatter["In-house iTSA SD"])
    fig.update_layout(
        title="Cross-compound log2FC SD for intersection proteins",
        xaxis_title="Public PISA: SD(log2FC across compounds)",
        yaxis_title="In-house iTSA: SD(log2FC across compounds)",
        height=520,
    )
    return fig, sd_scatter


@st.cache_data(show_spinner=False)
def filter_pie(df: pd.DataFrame, flag_col: str, title: str) -> go.Figure:
    tab = df[flag_col].fillna(False).map({True: "Pass", False: "Fail"}).value_counts().reset_index()
    tab.columns = ["status", "count"]
    fig = px.pie(tab, names="status", values="count", title=title, hole=0.35)
    fig.update_traces(textposition="inside", textinfo="percent+label")
    fig.update_layout(height=360)
    return fig


@st.cache_data(show_spinner=False)
def plot_known_target_pairs(
    df: pd.DataFrame,
    nsd_threshold: float,
    log2fc_threshold: float,
    dataset_filter: str = "All",
    show_labels: bool = True,
    label_top_n: int = 30,
) -> go.Figure:
    sub_raw = df[df["is_known_target"]].copy()
    if dataset_filter != "All":
        sub_raw = sub_raw[sub_raw["dataset"] == dataset_filter].copy()
    sub = aggregate_pair_level(sub_raw)
    if sub.empty:
        return empty_fig("No quantified known compound-target pairs found.")

    x_min = min(float(sub["log2fc_mean"].min()), -log2fc_threshold * 1.5)
    x_max = max(float(sub["log2fc_mean"].max()), log2fc_threshold * 1.5)
    y_min = min(float(sub["nSD_signed"].min(skipna=True) * 1.08), -nsd_threshold * 1.4)
    y_max = max(float(sub["nSD_signed"].max(skipna=True) * 1.08), nsd_threshold * 1.4)

    sub["hit_status"] = np.select(
        [
            (sub["nSD_signed"] > nsd_threshold) & (sub["log2fc_mean"] > log2fc_threshold),
            (sub["nSD_signed"] < -nsd_threshold) & (sub["log2fc_mean"] < -log2fc_threshold),
        ],
        ["Known target stabilized", "Known target destabilized"],
        default="Known target not passing thresholds",
    )
    sub["outlier_score"] = robust_outlier_score(sub, "log2fc_mean", "nSD_signed", log2fc_threshold, nsd_threshold)

    fig = px.scatter(
        sub,
        x="log2fc_mean",
        y="nSD_signed",
        color="hit_status",
        render_mode="webgl",
        hover_name="protein",
        hover_data=["compound", "dataset", "targets_str", "log2fc_mean", "nSD_signed", "outlier_score"],
        title="Known compound-target pairs quantified in lysate-based screens",
    )
    fig.update_traces(marker=dict(size=7, line=dict(width=0.3, color="black")))

    if show_labels and label_top_n > 0:
        # Label the strongest known-target outliers, regardless of whether they pass the strict directional hit call.
        label_df = sub.sort_values("outlier_score", ascending=False).head(label_top_n).copy()
        label_df["label_text"] = label_df["compound"].astype(str) + " | " + label_df["protein"].astype(str)
        fig = add_text_labels(fig, label_df, "log2fc_mean", "nSD_signed", "label_text")

    fig = add_fc_signed_nsd_threshold_boxes(fig, x_min, x_max, y_min, y_max, log2fc_threshold, nsd_threshold)
    fig.update_layout(xaxis_title="Mean log2FC", yaxis_title="Mean nSD", height=560)
    return fig


@st.cache_data(show_spinner=False)
def plot_protein_centric(df: pd.DataFrame, protein: str, nsd_threshold: float, log2fc_threshold: float) -> go.Figure:
    if not protein:
        return empty_fig("Select a protein.")
    sub = df[df["protein"] == protein].copy()
    if sub.empty:
        return empty_fig(f"No data found for protein {protein}.")

    sub = sub.sort_values("log2fc_mean")
    pmean = sub["protein_mean"].dropna().iloc[0] if sub["protein_mean"].notna().any() else 0.0
    psd = sub["protein_sd"].dropna().iloc[0] if sub["protein_sd"].notna().any() else np.nan
    upper = pmean + nsd_threshold * psd if np.isfinite(psd) else np.nan
    lower = pmean - nsd_threshold * psd if np.isfinite(psd) else np.nan

    sub["point_class"] = "Other compounds"
    sub.loc[sub["pass_both"] & (sub["log2fc_mean"] < 0) & (~sub["is_known_target"]), "point_class"] = "Other significant destabilization"
    sub.loc[sub["pass_both"] & (sub["log2fc_mean"] > 0) & (~sub["is_known_target"]), "point_class"] = "Other significant stabilization"
    sub.loc[sub["is_known_target"], "point_class"] = "Known compound targeting this protein"

    color_map = {
        "Known compound targeting this protein": "orange",
        "Other significant destabilization": "dodgerblue",
        "Other significant stabilization": "deepskyblue",
        "Other compounds": "lightgray",
    }

    fig = px.scatter(
        sub,
        x="compound",
        y="log2fc_mean",
        color="point_class",
        color_discrete_map=color_map,
        render_mode="webgl",
        hover_name="compound",
        hover_data=["dataset", "protein", "targets_str", "log2fc_mean", "nSD_signed", "abs_nSD"],
        title=f"Protein-centric thermal-stability view: {protein}",
    )
    fig.update_traces(marker=dict(size=9, line=dict(width=0.5, color="black")))

    if np.isfinite(upper):
        fig.add_hline(y=upper, line_dash="dash", line_color="green", annotation_text=f"+{nsd_threshold:g} SD")
    if np.isfinite(lower):
        fig.add_hline(y=lower, line_dash="dash", line_color="green", annotation_text=f"-{nsd_threshold:g} SD")
    fig.add_hline(y=log2fc_threshold, line_dash="dot", line_color="rgba(0,0,0,0.35)", annotation_text=f"+|log2FC| {log2fc_threshold:g}")
    fig.add_hline(y=-log2fc_threshold, line_dash="dot", line_color="rgba(0,0,0,0.35)", annotation_text=f"-|log2FC| {log2fc_threshold:g}")

    known_df = sub[sub["is_known_target"]].copy()
    known_df["label_text"] = known_df["compound"]
    sig_df = sub[sub["pass_both"] & (~sub["is_known_target"])].copy()
    sig_df["label_text"] = sig_df["compound"]
    label_df = pd.concat([known_df, sig_df], ignore_index=True)
    fig = add_text_labels(fig, label_df, "compound", "log2fc_mean", "label_text")

    fig.update_layout(xaxis_title="Compound", yaxis_title="Mean log2FC", height=650)
    fig.update_xaxes(tickangle=60)
    return fig

@st.cache_data(show_spinner=False)
def plot_compound_scatter(
    df: pd.DataFrame,
    compound: str,
    nsd_threshold: float,
    log2fc_threshold: float,
    x_range: Optional[Sequence[float]] = None,
    y_range: Optional[Sequence[float]] = None,
    label_top_n: int = 15,
) -> go.Figure:
    if not compound:
        return empty_fig("Select a compound.")
    sub = df[df["compound"] == compound].copy()
    if sub.empty:
        return empty_fig(f"No data found for compound {compound}.")

    x_min = min(float(sub["log2fc_mean"].min()), -log2fc_threshold * 1.5)
    x_max = max(float(sub["log2fc_mean"].max()), log2fc_threshold * 1.5)
    y_min = min(float(sub["nSD_signed"].min(skipna=True) * 1.08), -nsd_threshold * 1.4)
    y_max = max(float(sub["nSD_signed"].max(skipna=True) * 1.08), nsd_threshold * 1.4)

    sub["point_class"] = "Other proteins"
    sub.loc[(sub["nSD_signed"] > nsd_threshold) & (sub["log2fc_mean"] > log2fc_threshold), "point_class"] = "Significant stabilization"
    sub.loc[(sub["nSD_signed"] < -nsd_threshold) & (sub["log2fc_mean"] < -log2fc_threshold), "point_class"] = "Significant destabilization"
    sub.loc[sub["is_known_target"], "point_class"] = "Known target"

    color_map = {
        "Known target": "orange",
        "Significant stabilization": "dodgerblue",
        "Significant destabilization": "royalblue",
        "Other proteins": "lightgray",
    }

    fig = px.scatter(
        sub,
        x="log2fc_mean",
        y="nSD_signed",
        color="point_class",
        color_discrete_map=color_map,
        render_mode="webgl",
        hover_name="protein",
        hover_data=["dataset", "targets_str", "log2fc_mean", "nSD_signed", "abs_nSD", "log10_p"],
        title=f"Compound-centric significant solubility changes: {compound}",
    )
    fig.update_traces(marker=dict(size=8, line=dict(width=0.4, color="black")))

    visible = filter_visible_range(sub, "log2fc_mean", "nSD_signed", x_range, y_range)

    # Always label quantified known targets in the selected compound, even if they do not pass
    # the current nSD/log2FC thresholds. Additional labels still use the outlier slider below.
    known_label_df = visible[visible["is_known_target"].fillna(False)].copy()
    if not known_label_df.empty:
        known_label_df["label_text"] = known_label_df["protein"].astype(str)

    sig_label_df = visible[
        ((visible["nSD_signed"] > nsd_threshold) & (visible["log2fc_mean"] > log2fc_threshold)) |
        ((visible["nSD_signed"] < -nsd_threshold) & (visible["log2fc_mean"] < -log2fc_threshold))
    ].copy()
    if not sig_label_df.empty and label_top_n > 0:
        sig_label_df["outlier_score"] = robust_outlier_score(sig_label_df, "log2fc_mean", "nSD_signed", log2fc_threshold, nsd_threshold)
        sig_label_df = pick_top_labels(sig_label_df, "outlier_score", n=label_top_n)
        sig_label_df["label_text"] = sig_label_df["protein"].astype(str)
    else:
        sig_label_df = sig_label_df.iloc[0:0].copy()

    label_df = pd.concat([known_label_df, sig_label_df], ignore_index=True)
    if not label_df.empty:
        label_df = label_df.drop_duplicates(subset=["protein", "log2fc_mean", "nSD_signed"])
        fig = add_text_labels(fig, label_df, "log2fc_mean", "nSD_signed", "label_text")

    fig = add_fc_signed_nsd_threshold_boxes(fig, x_min, x_max, y_min, y_max, log2fc_threshold, nsd_threshold)
    if x_range is not None and len(x_range) == 2:
        fig.update_xaxes(range=sorted([float(x_range[0]), float(x_range[1])]))
    if y_range is not None and len(y_range) == 2:
        fig.update_yaxes(range=sorted([float(y_range[0]), float(y_range[1])]))
    fig.update_layout(xaxis_title="Mean log2FC", yaxis_title="nSD", height=600)
    return fig

@st.cache_data(show_spinner=False)
def plot_volcano(
    df: pd.DataFrame,
    compound: str,
    log2fc_threshold: float,
    nsd_threshold: float,
    neglog10p_threshold: float,
    x_range: Optional[Sequence[float]] = None,
    y_range: Optional[Sequence[float]] = None,
    label_top_n: int = 15,
) -> go.Figure:
    if not compound:
        return empty_fig("Select a compound.")
    sub = df[df["compound"] == compound].copy()
    if sub.empty:
        return empty_fig(f"No data found for compound {compound}.")

    uses_pvalue = sub["log10_p"].notna().sum() > 0
    if uses_pvalue:
        sub["volcano_y"] = sub["log10_p"]
        y_title = "-log10(p)"
        y_threshold = neglog10p_threshold
        title_extra = ""
        sub["pass_y"] = sub["volcano_y"] > y_threshold
    else:
        sub["volcano_y"] = sub["abs_nSD"]
        y_title = "|nSD|"
        y_threshold = nsd_threshold
        title_extra = " (fallback to |nSD|)"
        sub["pass_y"] = sub["volcano_y"] > y_threshold

    sub["point_class"] = "Other proteins"
    sub.loc[sub["pass_y"] & (sub["log2fc_mean"].abs() > log2fc_threshold), "point_class"] = "Pass thresholds"
    sub.loc[sub["is_known_target"], "point_class"] = "Known target"

    fig = px.scatter(
        sub,
        x="log2fc_mean",
        y="volcano_y",
        color="point_class",
        render_mode="webgl",
        hover_name="protein",
        hover_data=["dataset", "targets_str", "log2fc_mean", "abs_nSD", "log10_p"],
        title=f"Volcano plot for {compound}{title_extra}",
    )

    visible = filter_visible_range(sub, "log2fc_mean", "volcano_y", x_range, y_range)

    # Always label quantified known targets in the selected compound, even if they do not pass
    # the current volcano thresholds. Additional labels still use the outlier slider below.
    known_label_df = visible[visible["is_known_target"].fillna(False)].copy()
    if not known_label_df.empty:
        known_label_df["label_text"] = known_label_df["protein"].astype(str)

    sig_label_df = visible[visible["pass_y"] & (visible["log2fc_mean"].abs() > log2fc_threshold)].copy()
    if not sig_label_df.empty and label_top_n > 0:
        sig_label_df["outlier_score"] = robust_outlier_score(sig_label_df, "log2fc_mean", "volcano_y", log2fc_threshold, y_threshold)
        sig_label_df = pick_top_labels(sig_label_df, "outlier_score", n=label_top_n)
        sig_label_df["label_text"] = sig_label_df["protein"].astype(str)
    else:
        sig_label_df = sig_label_df.iloc[0:0].copy()

    label_df = pd.concat([known_label_df, sig_label_df], ignore_index=True)
    if not label_df.empty:
        label_df = label_df.drop_duplicates(subset=["protein", "log2fc_mean", "volcano_y"])
        fig = add_text_labels(fig, label_df, "log2fc_mean", "volcano_y", "label_text")

    fig.add_vline(x=log2fc_threshold, line_dash="dash", line_color="gray")
    fig.add_vline(x=-log2fc_threshold, line_dash="dash", line_color="gray")
    fig.add_hline(y=y_threshold, line_dash="dot", line_color="gray")
    if x_range is not None and len(x_range) == 2:
        fig.update_xaxes(range=sorted([float(x_range[0]), float(x_range[1])]))
    if y_range is not None and len(y_range) == 2:
        fig.update_yaxes(range=sorted([float(y_range[0]), float(y_range[1])]))
    fig.update_layout(xaxis_title="Mean log2FC", yaxis_title=y_title, height=580)
    return fig

@st.cache_data(show_spinner=False)
def plot_selected_proteins_compounds(df: pd.DataFrame, proteins: Sequence[str], compounds: Sequence[str]) -> go.Figure:
    if not proteins or not compounds:
        return empty_fig("Select at least one protein and one compound.")
    sub = df[df["protein"].isin(proteins) & df["compound"].isin(compounds)].copy()
    if sub.empty:
        return empty_fig("No overlap found for selected proteins and compounds.")

    protein_to_idx = {p: i for i, p in enumerate(proteins)}
    compound_to_idx = {c: i for i, c in enumerate(compounds)}
    n_comp = max(len(compounds), 1)
    offset_step = 0.6 / max(n_comp, 1)
    center = (n_comp - 1) / 2
    sub["x_pos"] = sub["protein"].map(protein_to_idx).astype(float) + (sub["compound"].map(compound_to_idx).astype(float) - center) * offset_step

    fig = go.Figure()
    datasets = sorted(sub["dataset"].dropna().unique().tolist())
    symbol_map = {ds: sym for ds, sym in zip(datasets, ["circle", "diamond", "square", "x", "cross"])}

    for compound in compounds:
        comp_df = sub[sub["compound"] == compound].copy()
        if comp_df.empty:
            continue
        for dataset in sorted(comp_df["dataset"].dropna().unique().tolist()):
            ds_df = comp_df[comp_df["dataset"] == dataset].copy()
            if ds_df.empty:
                continue
            customdata = np.column_stack([
                ds_df["dataset"].astype(str),
                ds_df["compound"].astype(str),
                ds_df["targets_str"].fillna("").astype(str),
                ds_df["abs_nSD"].astype(float),
            ])
            fig.add_trace(
                go.Scatter(
                    x=ds_df["x_pos"],
                    y=ds_df["log2fc_mean"],
                    mode="markers",
                    name=f"{compound} ({dataset})",
                    marker=dict(size=10, symbol=symbol_map.get(dataset, "circle"), line=dict(width=0.5, color="black")),
                    text=ds_df["protein"],
                    customdata=customdata,
                    hovertemplate="Protein=%{text}<br>Dataset=%{customdata[0]}<br>Compound=%{customdata[1]}<br>log2FC=%{y:.4f}<br>Targets=%{customdata[2]}<br>|nSD|=%{customdata[3]:.3f}<extra></extra>",
                )
            )

    fig.update_layout(title="Log2 fold changes for selected proteins across selected compounds", xaxis_title="Protein / target", yaxis_title="Mean log2FC", height=560)
    fig.update_xaxes(tickmode="array", tickvals=list(range(len(proteins))), ticktext=list(proteins))
    return fig

@st.cache_data(show_spinner=False)
def plot_total_changes(
    df: pd.DataFrame,
    x_range: Optional[Sequence[float]] = None,
    y_range: Optional[Sequence[float]] = None,
    label_top_n: int = 10,
) -> Tuple[go.Figure, pd.DataFrame]:
    tab = (
        df.groupby(["dataset", "compound"], as_index=False)
        .agg(
            stabilizing_events=("thermal_direction", lambda x: int((x == "Stabilizing / increased solubility").sum())),
            destabilizing_events=("thermal_direction", lambda x: int((x == "Destabilizing / decreased solubility").sum())),
            quantified_proteins=("protein", "nunique"),
            known_target_hits=("is_known_target", lambda x: int(x.sum())),
        )
    )
    if tab.empty:
        return empty_fig(), tab

    fig = px.scatter(
        tab,
        x="stabilizing_events",
        y="destabilizing_events",
        color="dataset",
        color_discrete_map=SOURCE_COLOR_MAP,
        size="quantified_proteins",
        hover_name="compound",
        hover_data=["stabilizing_events", "destabilizing_events", "quantified_proteins", "known_target_hits"],
        title="Total solubility changes quantified upon treatment with each compound",
    )

    visible = filter_visible_range(tab, "stabilizing_events", "destabilizing_events", x_range, y_range)
    if not visible.empty and label_top_n > 0:
        label_df = visible.copy()
        label_df["outlier_score"] = robust_outlier_score(label_df, "stabilizing_events", "destabilizing_events")
        label_df = pick_top_labels(label_df, "outlier_score", n=label_top_n)
        label_df["label_text"] = label_df["compound"]
        fig = add_text_labels(fig, label_df, "stabilizing_events", "destabilizing_events", "label_text")

    if x_range is not None and len(x_range) == 2:
        fig.update_xaxes(range=sorted([float(x_range[0]), float(x_range[1])]))
    if y_range is not None and len(y_range) == 2:
        fig.update_yaxes(range=sorted([float(y_range[0]), float(y_range[1])]))

    fig.update_layout(xaxis_title="Number of stabilizing events", yaxis_title="Number of destabilizing events", height=580)
    return fig, tab

@st.cache_data(show_spinner=False)
def plot_two_compound_correlation(
    df: pd.DataFrame,
    compound_a: str,
    compound_b: str,
    label_top_n: int = 20,
    show_ols: bool = False,
) -> Tuple[go.Figure, pd.DataFrame, float, float]:
    if not compound_a or not compound_b or compound_a == compound_b:
        return empty_fig("Select two different compounds."), pd.DataFrame(), np.nan, np.nan

    a = df[df["compound"] == compound_a][["protein", "log2fc_mean", "is_known_target"]].rename(columns={"log2fc_mean": "log2fc_A", "is_known_target": "is_target_A"})
    b = df[df["compound"] == compound_b][["protein", "log2fc_mean", "is_known_target"]].rename(columns={"log2fc_mean": "log2fc_B", "is_known_target": "is_target_B"})
    m = a.merge(b, on="protein", how="inner")
    if m.empty:
        return empty_fig("No overlapping quantified proteins between the selected compounds."), m, np.nan, np.nan

    m["target_class"] = np.select(
        [m["is_target_A"] & m["is_target_B"], m["is_target_A"], m["is_target_B"]],
        ["Known target of both", f"Known target of {compound_a}", f"Known target of {compound_b}"],
        default="Other shared proteins",
    )
    m["delta_B_minus_A"] = m["log2fc_B"] - m["log2fc_A"]
    m["abs_delta_log2fc"] = m["delta_B_minus_A"].abs()
    m["outlier_score"] = robust_outlier_score(m, "log2fc_A", "log2fc_B") + m["abs_delta_log2fc"].fillna(0)

    if len(m) >= 3:
        if pearsonr is not None:
            r, p = pearsonr(m["log2fc_A"], m["log2fc_B"])
        else:
            r = float(m["log2fc_A"].corr(m["log2fc_B"]))
            p = np.nan
    else:
        r, p = np.nan, np.nan

    fig = px.scatter(
        m,
        x="log2fc_A",
        y="log2fc_B",
        color="target_class",
        render_mode="webgl",
        hover_name="protein",
        hover_data=["log2fc_A", "log2fc_B", "delta_B_minus_A", "abs_delta_log2fc", "outlier_score"],
        trendline="ols" if show_ols and len(m) >= 3 else None,
        title=f"Shared-protein log2FC correlation: {compound_a} vs {compound_b}",
    )
    fig.add_hline(y=0, line_dash="dot", line_color="gray")
    fig.add_vline(x=0, line_dash="dot", line_color="gray")
    fig = _add_identity_line(fig, m["log2fc_A"], m["log2fc_B"])

    # Always label known targets of either selected compound. Additional labels are the strongest
    # correlation outlier proteins controlled by the slider.
    known_label_df = m[m["target_class"].ne("Other shared proteins")].copy()
    if not known_label_df.empty:
        known_label_df["label_text"] = known_label_df["protein"].astype(str)

    if label_top_n > 0:
        outlier_label_df = m.sort_values("outlier_score", ascending=False).head(label_top_n).copy()
        outlier_label_df["label_text"] = outlier_label_df["protein"].astype(str)
    else:
        outlier_label_df = m.iloc[0:0].copy()

    label_df = pd.concat([known_label_df, outlier_label_df], ignore_index=True)
    if not label_df.empty:
        label_df = label_df.drop_duplicates(subset=["protein", "log2fc_A", "log2fc_B"])
        fig = add_text_labels(fig, label_df, "log2fc_A", "log2fc_B", "label_text")

    fig.update_layout(xaxis_title=f"{compound_a} mean log2FC", yaxis_title=f"{compound_b} mean log2FC", height=600)
    if np.isfinite(r):
        fig.add_annotation(
            text=f"Pearson R={r:.3f}<br>p={format_p_value(p)}" if np.isfinite(p) else f"Pearson R={r:.3f}",
            x=0.02,
            y=0.98,
            xref="paper",
            yref="paper",
            showarrow=False,
            align="left",
            bgcolor="rgba(255,255,255,0.85)",
        )
    return fig, m.sort_values("outlier_score", ascending=False), r, p


# -----------------------------
# Streamlit app
# -----------------------------

try:
    import sys

    SRC_DIR = Path(__file__).resolve().parents[1] / "src"
    if str(SRC_DIR) not in sys.path:
        sys.path.insert(0, str(SRC_DIR))

    from dashboard_data import (  # type: ignore
        aggregate_pair_level,
        annotate_measurements,
        apply_thresholds,
        build_file_lookup,
        build_known_target_universe,
        clean_gene_symbol,
        combine_target_maps,
        extract_uniprot,
        find_col,
        find_compound_file,
        load_lab_itsa,
        load_public_pisa,
        norm_name,
        parse_yes,
        read_table_auto,
        split_targets,
    )
except Exception as exc:  # pragma: no cover
    warnings.warn(f"Using local dashboard data helpers because shared module import failed: {exc}", stacklevel=2)

st.set_page_config(
    page_title="Thermal Proteome PISA/iTSA Dashboard",
    page_icon="🔥",
    layout="wide",
)

st.title("🔥 Thermal proteome PISA/iTSA dashboard")
st.caption(
    "Merges public lysate PISA duplicate log2FC data with in-house iTSA data, "
    "then computes protein-centric SD/nSD and interactive hit views."
)

with st.sidebar:
    st.header("Input paths")
    public_info_path = st.text_input(
        "Public PISA compound table",
        value=r"data\processed\elife-95595-supp1-v1.xlsx",
    )
    public_pisa_path = st.text_input(
        "Public PISA log2FC matrix",
        value=r"data\processed\elife-95595-supp4-v1.xlsx",
    )
    lab_summary_path = st.text_input(
        "In-house compound summary",
        value=r"data\processed\compounds_summary.csv",
    )
    lab_folder_path = st.text_input(
        "In-house compound CSV folder",
        value=r"data\processed\test",
    )

    st.header("Thresholds")
    nsd_threshold = st.number_input("nSD threshold", min_value=0.0, max_value=20.0, value=3.0, step=0.1)
    log2fc_threshold = st.number_input("|log2FC| threshold", min_value=0.0, max_value=5.0, value=0.2, step=0.01)
    neglog10p_threshold = st.number_input("-log10(p) threshold", min_value=0.0, max_value=50.0, value=float(-math.log10(0.05)), step=0.1)

    st.header("nSD definition")
    center_by_protein_mean = st.checkbox(
        "Center by each protein's across-compound mean",
        value=True,
        help="Default: nSD=(log2FC - protein_mean)/protein_SD. Uncheck for nSD=log2FC/protein_SD.",
    )

    st.header("Data source")
    source_filter = st.radio(
        "Include data from",
        options=["Both", INHOUSE_SOURCE, PUBLIC_SOURCE],
        index=0,
        help=(
            "**Both**: merge In-house iTSA and Public PISA lysate (default).\n\n"
            f"**{INHOUSE_SOURCE}**: compute nSD and show all plots using only in-house iTSA data.\n\n"
            f"**{PUBLIC_SOURCE}**: compute nSD and show all plots using only public PISA lysate data."
        ),
    )

    load_button = st.button("Load / refresh data", type="primary")

if load_button:
    st.cache_data.clear()

# Data load
with st.spinner("Loading and harmonizing data..."):
    public_df, public_meta, public_targets = load_public_pisa(public_info_path, public_pisa_path)
    lab_df, lab_meta, lab_targets, file_status = load_lab_itsa(lab_summary_path, lab_folder_path)

combined_raw = pd.concat([x for x in [public_df, lab_df] if not x.empty], ignore_index=True) if (not public_df.empty or not lab_df.empty) else pd.DataFrame()

# ── Data-source filter ──────────────────────────────────────────────────────
# Applied *before* annotate_measurements so that nSD statistics, protein-
# centric SD, and every downstream chart are all recomputed on the chosen
# subset only.
if not combined_raw.empty and source_filter != "Both":
    combined_raw = combined_raw[combined_raw["dataset"] == source_filter].copy()

# Restrict metadata / target maps to the selected sources so that the
# known-target universe and hit-rate denominators are also filtered.
if source_filter == INHOUSE_SOURCE:
    _public_meta_used = pd.DataFrame()
    _lab_meta_used = lab_meta
    target_map = combine_target_maps(lab_targets)
elif source_filter == PUBLIC_SOURCE:
    _public_meta_used = public_meta
    _lab_meta_used = pd.DataFrame()
    target_map = combine_target_maps(public_targets)
else:
    _public_meta_used = public_meta
    _lab_meta_used = lab_meta
    target_map = combine_target_maps(public_targets, lab_targets)

known_target_universe = build_known_target_universe(_public_meta_used, _lab_meta_used)

if combined_raw.empty:
    st.error(
        "No data loaded. Check whether the paths in the sidebar exist from the directory where you run `streamlit run streamlit_app.py`."
        + (f"\n\nNote: **Data source** is set to *{source_filter}* — make sure the corresponding files are configured above." if source_filter != "Both" else "")
    )
    st.stop()

combined, protein_stats = annotate_measurements(combined_raw, target_map, center_by_protein_mean=center_by_protein_mean)
combined = apply_thresholds(combined, nsd_threshold, log2fc_threshold)

# Global controls
all_compounds = sorted(combined["compound"].dropna().unique().tolist())
all_proteins = sorted(combined["protein"].dropna().unique().tolist())
known_proteins = sorted(combined.loc[combined["is_known_target"], "protein"].dropna().unique().tolist())

st.success(
    f"Loaded {len(combined):,} protein-compound measurements from "
    f"{combined['compound'].nunique():,} compounds and {combined['protein'].nunique():,} proteins"
    + (f" — **source filter: {source_filter}**." if source_filter != "Both" else ".")
)

m1, m2, m3, m4, m5 = st.columns(5)
m1.metric("Measurements", f"{len(combined):,}")
m2.metric("Compounds", f"{combined['compound'].nunique():,}")
m3.metric("Proteins", f"{combined['protein'].nunique():,}")
m4.metric("Known target rows", f"{int(combined['is_known_target'].sum()):,}")
m5.metric("Pass both filters", f"{int(combined['pass_both'].sum()):,}")

page_options = [
    "1 Protein counts",
    "2 FC histogram",
    "3 Filter fractions",
    "4 Known target pairs",
    "5 Protein-centric",
    "6 Compound-centric",
    "8 Selected proteins",
    "9 Event totals",
    "10 Compound correlation",
    "Data tables",
]
active_page = st.radio("Page", page_options, horizontal=True, label_visibility="collapsed")

if active_page == "1 Protein counts":
    fig, counts, mu_count, sd_count = plot_protein_counts(combined)
    c1, c2 = st.columns(2)
    c1.metric("Mean quantified proteins / compound", f"{mu_count:.1f}" if np.isfinite(mu_count) else "NA")
    c2.metric("1 SD", f"{sd_count:.1f}" if np.isfinite(sd_count) else "NA")
    st.plotly_chart(fig, use_container_width=True)
    st.dataframe(counts, use_container_width=True)

    st.markdown("### Source-level quantified protein overlap")
    v1, v2 = st.columns([1, 1])
    with v1:
        fig_venn, venn_summary = plot_source_protein_venn(combined)
        st.plotly_chart(fig_venn, use_container_width=True)
    with v2:
        fig_freq, freq_table = plot_source_quant_frequency_scatter(combined)
        st.plotly_chart(fig_freq, use_container_width=True)
    if not venn_summary.empty:
        st.dataframe(venn_summary, use_container_width=True)
    with st.expander("Intersection protein quantified-frequency table", expanded=False):
        st.dataframe(freq_table.sort_values("total_frequency", ascending=False) if not freq_table.empty else freq_table, use_container_width=True, height=360)

if active_page == "2 FC histogram":
    fig, hist_stats = plot_all_log2fc_hist(combined)
    st.plotly_chart(fig, use_container_width=True)
    if not hist_stats.empty:
        overall_row = hist_stats[hist_stats["dataset"] == "Overall"]
        dataset_rows = hist_stats[hist_stats["dataset"] != "Overall"].copy()
        if not overall_row.empty:
            c1, c2, c3 = st.columns(3)
            c1.metric("Overall μ of log2FC", f"{overall_row.iloc[0]['mu']:.5f}" if np.isfinite(overall_row.iloc[0]['mu']) else "NA")
            c2.metric("Overall SD of log2FC", f"{overall_row.iloc[0]['sd']:.5f}" if np.isfinite(overall_row.iloc[0]['sd']) else "NA")
            c3.metric("Overall n", f"{int(overall_row.iloc[0]['n']):,}")
        st.markdown("**Per-dataset μ / SD / n**")
        st.dataframe(dataset_rows, use_container_width=True)

    st.markdown("### Cross-compound SD comparison for intersection proteins")
    fig_sd, sd_table = plot_source_sd_scatter(combined)
    st.plotly_chart(fig_sd, use_container_width=True)
    with st.expander("Intersection protein cross-compound SD table", expanded=False):
        st.dataframe(sd_table.sort_values("mean_sd", ascending=False) if not sd_table.empty else sd_table, use_container_width=True, height=360)

if active_page == "3 Filter fractions":
    st.write(f"Current filters: **|nSD| > {nsd_threshold:g}** and **|log2FC| > {log2fc_threshold:g}**")
    st.caption(
        "Known target hit rate now uses a directional hit definition: "
        "`log2FC > threshold AND nSD > threshold` or `log2FC < -threshold AND nSD < -threshold`. "
        "The detail tables below also show the looser absolute `pass_both` call so you can audit differences."
    )
    c1, c2, c3 = st.columns(3)
    with c1:
        st.plotly_chart(filter_pie(combined, "pass_nSD", f"Fraction passing |nSD| > {nsd_threshold:g}"), use_container_width=True)
    with c2:
        st.plotly_chart(filter_pie(combined, "pass_log2fc", f"Fraction passing |log2FC| > {log2fc_threshold:g}"), use_container_width=True)
    with c3:
        st.plotly_chart(filter_pie(combined, "pass_both", "Fraction passing absolute filters"), use_container_width=True)

    c4, c5 = st.columns(2)
    with c4:
        fig_hit_pair, hit_pair_table = plot_known_target_hit_rate_by_source(combined, nsd_threshold, log2fc_threshold)
        st.plotly_chart(fig_hit_pair, use_container_width=True)
        if not hit_pair_table.empty:
            hit_pair_table = hit_pair_table.copy()
            hit_pair_table["known_target_hit_rate"] = hit_pair_table["known_target_hit_rate"].map(lambda x: f"{x:.2%}" if np.isfinite(x) else "NA")
            st.dataframe(hit_pair_table, use_container_width=True)
    with c5:
        fig_hit_compound, hit_compound_table = plot_compound_level_known_target_hit_rate(combined, nsd_threshold, log2fc_threshold)
        st.plotly_chart(fig_hit_compound, use_container_width=True)
        st.caption("Compound-level definition: if a compound has at least one directional known-target hit pair, that compound is counted as hit.")
        if not hit_compound_table.empty:
            hit_compound_table = hit_compound_table.copy()
            hit_compound_table["compound_level_known_target_hit_rate"] = hit_compound_table["compound_level_known_target_hit_rate"].map(lambda x: f"{x:.2%}" if np.isfinite(x) else "NA")
            st.dataframe(hit_compound_table, use_container_width=True)

    st.markdown("### Known-target quantification coverage")
    st.caption(
        "This second dimension uses the known-target metadata as the denominator. "
        "Pair level = all source × compound × known-target pairs; compound level = all compounds with at least one metadata known target, counted as covered if ≥1 known target was quantified."
    )
    c6, c7 = st.columns(2)
    with c6:
        fig_cov_pair, cov_pair_table = plot_known_target_pair_quantification_rate(known_target_universe, combined)
        st.plotly_chart(fig_cov_pair, use_container_width=True)
        if not cov_pair_table.empty:
            cov_pair_table = cov_pair_table.copy()
            cov_pair_table["known_target_pair_quantification_rate"] = cov_pair_table["known_target_pair_quantification_rate"].map(lambda x: f"{x:.2%}" if np.isfinite(x) else "NA")
            st.dataframe(cov_pair_table, use_container_width=True)
    with c7:
        fig_cov_compound, cov_compound_table = plot_known_target_compound_quantification_rate(known_target_universe, combined)
        st.plotly_chart(fig_cov_compound, use_container_width=True)
        if not cov_compound_table.empty:
            cov_compound_table = cov_compound_table.copy()
            for col in ["compound_level_known_target_quantification_rate", "mean_within_compound_target_coverage"]:
                if col in cov_compound_table.columns:
                    cov_compound_table[col] = cov_compound_table[col].map(lambda x: f"{x:.2%}" if np.isfinite(x) else "NA")
            st.dataframe(cov_compound_table, use_container_width=True)

    pair_detail = compute_known_target_pair_details(combined, nsd_threshold, log2fc_threshold)
    compound_detail = compute_known_target_compound_details(pair_detail)
    pair_coverage_detail = compute_known_target_quantification_pair_details(known_target_universe, combined)
    compound_coverage_detail = compute_known_target_quantification_compound_details(pair_coverage_detail)

    st.markdown("### Audit tables for known-target hit rates")
    with st.expander("Pair-level known target details: source × compound × target", expanded=True):
        st.caption("Use `known_target_hit_directional`, `pass_both_abs`, and `direction_mismatch_after_abs_pass` to verify the numerator/denominator of the pair-level hit rate.")
        if not pair_detail.empty:
            st.dataframe(pair_detail, use_container_width=True, height=420)
            st.download_button(
                "Download pair-level known target details as CSV",
                data=pair_detail.to_csv(index=False).encode("utf-8-sig"),
                file_name="known_target_pair_hit_rate_audit_details.csv",
                mime="text/csv",
            )
        else:
            st.info("No known target pair details available.")

    with st.expander("Compound-level known target details", expanded=True):
        st.caption("Use `any_known_target_hit` to verify the numerator of the compound-level hit rate.")
        if not compound_detail.empty:
            st.dataframe(compound_detail, use_container_width=True, height=420)
            st.download_button(
                "Download compound-level known target details as CSV",
                data=compound_detail.to_csv(index=False).encode("utf-8-sig"),
                file_name="known_target_compound_hit_rate_audit_details.csv",
                mime="text/csv",
            )
        else:
            st.info("No compound-level known target details available.")

    st.markdown("### Audit tables for known-target quantification coverage")
    with st.expander("Pair-level known-target quantification coverage: source × compound × target", expanded=True):
        st.caption("Denominator includes known targets from metadata even when the target protein was not quantified. Use `known_target_quantified` to verify the numerator.")
        if not pair_coverage_detail.empty:
            st.dataframe(pair_coverage_detail, use_container_width=True, height=420)
            st.download_button(
                "Download pair-level known-target quantification coverage as CSV",
                data=pair_coverage_detail.to_csv(index=False).encode("utf-8-sig"),
                file_name="known_target_pair_quantification_coverage_details.csv",
                mime="text/csv",
            )
        else:
            st.info("No known-target quantification coverage details available.")

    with st.expander("Compound-level known-target quantification coverage", expanded=True):
        st.caption("Compound-level coverage counts a compound as covered when at least one metadata known target was quantified; the within-compound rate also shows how many of its known targets were quantified.")
        if not compound_coverage_detail.empty:
            st.dataframe(compound_coverage_detail, use_container_width=True, height=420)
            st.download_button(
                "Download compound-level known-target quantification coverage as CSV",
                data=compound_coverage_detail.to_csv(index=False).encode("utf-8-sig"),
                file_name="known_target_compound_quantification_coverage_details.csv",
                mime="text/csv",
            )
        else:
            st.info("No compound-level known-target quantification coverage details available.")

if active_page == "4 Known target pairs":
    dataset_options = ["All"] + sorted(combined["dataset"].dropna().unique().tolist())
    known_target_dataset = st.radio("Dataset", options=dataset_options, horizontal=True, key="known_target_dataset")
    c_label1, c_label2 = st.columns([1, 1])
    show_pair_labels = c_label1.checkbox(
        "Show compound | target labels for outliers",
        value=True,
        help="Labels the strongest known-target outliers by combined log2FC/nSD robust outlier score.",
    )
    pair_label_top_n = c_label2.slider("Max labeled known-target outliers", min_value=0, max_value=100, value=30, step=5, key="known_pair_label_top_n")
    st.plotly_chart(
        plot_known_target_pairs(
            combined,
            nsd_threshold,
            log2fc_threshold,
            known_target_dataset,
            show_labels=show_pair_labels,
            label_top_n=pair_label_top_n,
        ),
        use_container_width=True,
    )
    target_pair_table = compute_known_target_pair_details(combined, nsd_threshold, log2fc_threshold)
    if known_target_dataset != "All" and not target_pair_table.empty:
        target_pair_table = target_pair_table[target_pair_table["dataset"] == known_target_dataset].copy()
    st.caption("For stability, only the top 500 rows are shown below by default. Use the download button for the full table.")
    st.dataframe(target_pair_table.head(500), use_container_width=True, height=420)
    st.download_button(
        "Download full known target pair table as CSV",
        data=target_pair_table.to_csv(index=False).encode("utf-8-sig"),
        file_name="known_target_pairs_filtered.csv",
        mime="text/csv",
    )

if active_page == "5 Protein-centric":
    default_protein = known_proteins[0] if known_proteins else (all_proteins[0] if all_proteins else "")
    protein = st.selectbox("Select a protein", options=all_proteins, index=all_proteins.index(default_protein) if default_protein in all_proteins else 0)
    st.plotly_chart(plot_protein_centric(combined, protein, nsd_threshold, log2fc_threshold), use_container_width=True)
    st.dataframe(
        combined[combined["protein"] == protein].sort_values("log2fc_mean"),
        use_container_width=True,
    )

if active_page == "6 Compound-centric":
    compound = st.selectbox("Select a compound", options=all_compounds, index=0, key="compound_scatter")
    label_top_n_compound = st.slider("Max labels for significant outliers", min_value=0, max_value=50, value=15, step=1, key="compound_label_top_n")

    sub_compound = combined[combined["compound"] == compound]
    fc_min = float(sub_compound["log2fc_mean"].min()) if not sub_compound.empty else -1.0
    fc_max = float(sub_compound["log2fc_mean"].max()) if not sub_compound.empty else 1.0
    nsd_min = float(sub_compound["nSD_signed"].min()) if not sub_compound.empty else -5.0
    nsd_max = float(sub_compound["nSD_signed"].max()) if not sub_compound.empty else 5.0

    compound_view = st.radio("Compound-centric view", ["nSD scatter", "Volcano", "Table"], horizontal=True)

    if compound_view == "nSD scatter":
        with st.expander("Visible range for nSD scatter; labels are re-evaluated inside this range", expanded=False):
            use_compound_range = st.checkbox("Use custom visible range for nSD scatter", value=False, key="use_compound_range")
            c1, c2 = st.columns(2)
            comp_x_min = c1.number_input("Scatter x min", value=float(np.floor(fc_min * 10) / 10), key="comp_x_min")
            comp_x_max = c2.number_input("Scatter x max", value=float(np.ceil(fc_max * 10) / 10), key="comp_x_max")
            c3, c4 = st.columns(2)
            comp_y_min = c3.number_input("Scatter y min", value=float(np.floor(nsd_min)), key="comp_y_min")
            comp_y_max = c4.number_input("Scatter y max", value=float(np.ceil(nsd_max)), key="comp_y_max")
        compound_x_range = [comp_x_min, comp_x_max] if use_compound_range else None
        compound_y_range = [comp_y_min, comp_y_max] if use_compound_range else None
        st.plotly_chart(plot_compound_scatter(combined, compound, nsd_threshold, log2fc_threshold, x_range=compound_x_range, y_range=compound_y_range, label_top_n=label_top_n_compound), use_container_width=True)

    if compound_view == "Volcano":
        if combined.loc[combined["compound"] == compound, "log10_p"].notna().sum() == 0:
            st.info("This compound has no `log10_p` values, so the plot falls back to |nSD| on the y-axis.")
        sub_vol = combined[combined["compound"] == compound].copy()
        if sub_vol["log10_p"].notna().sum() > 0:
            vol_y = sub_vol["log10_p"].dropna()
        else:
            vol_y = sub_vol["abs_nSD"].dropna()
        vol_y_min_default = float(np.floor(vol_y.min())) if len(vol_y) else 0.0
        vol_y_max_default = float(np.ceil(vol_y.max())) if len(vol_y) else 5.0
        with st.expander("Visible range for Volcano; labels are re-evaluated inside this range", expanded=False):
            use_volcano_range = st.checkbox("Use custom visible range for Volcano", value=False, key="use_volcano_range")
            v1, v2 = st.columns(2)
            vol_x_min = v1.number_input("Volcano x min", value=float(np.floor(fc_min * 10) / 10), key="vol_x_min")
            vol_x_max = v2.number_input("Volcano x max", value=float(np.ceil(fc_max * 10) / 10), key="vol_x_max")
            v3, v4 = st.columns(2)
            vol_y_min = v3.number_input("Volcano y min", value=vol_y_min_default, key="vol_y_min")
            vol_y_max = v4.number_input("Volcano y max", value=vol_y_max_default, key="vol_y_max")
        volcano_x_range = [vol_x_min, vol_x_max] if use_volcano_range else None
        volcano_y_range = [vol_y_min, vol_y_max] if use_volcano_range else None
        st.plotly_chart(plot_volcano(combined, compound, log2fc_threshold, nsd_threshold, neglog10p_threshold, x_range=volcano_x_range, y_range=volcano_y_range, label_top_n=label_top_n_compound), use_container_width=True)

    if compound_view == "Table":
        st.dataframe(combined[combined["compound"] == compound].sort_values("nSD_signed", ascending=False), use_container_width=True)

if active_page == "8 Selected proteins":
    default_proteins = known_proteins[:8] if len(known_proteins) else all_proteins[:8]
    selected_proteins = st.multiselect("Select proteins / targets", options=all_proteins, default=default_proteins)
    selected_compounds = st.multiselect("Select compounds", options=all_compounds, default=all_compounds[: min(6, len(all_compounds))])
    st.plotly_chart(plot_selected_proteins_compounds(combined, selected_proteins, selected_compounds), use_container_width=True)
    if selected_proteins and selected_compounds:
        st.dataframe(
            combined[combined["protein"].isin(selected_proteins) & combined["compound"].isin(selected_compounds)]
            .sort_values(["protein", "compound"]),
            use_container_width=True,
        )

if active_page == "9 Event totals":
    tmp_fig, event_totals_preview = plot_total_changes(combined)
    if not event_totals_preview.empty:
        x_min_event = int(event_totals_preview["stabilizing_events"].min())
        x_max_event = int(event_totals_preview["stabilizing_events"].max())
        y_min_event = int(event_totals_preview["destabilizing_events"].min())
        y_max_event = int(event_totals_preview["destabilizing_events"].max())
    else:
        x_min_event, x_max_event, y_min_event, y_max_event = 0, 1, 0, 1

    label_top_n_events = st.slider("Max labels for event-total outliers", min_value=0, max_value=50, value=10, step=1, key="event_label_top_n")
    with st.expander("Visible range for Event totals; labels are re-evaluated inside this range", expanded=False):
        use_event_range = st.checkbox("Use custom visible range for Event totals", value=False, key="use_event_range")
        e1, e2 = st.columns(2)
        ev_x_min = e1.number_input("Event x min", value=float(x_min_event), key="event_x_min")
        ev_x_max = e2.number_input("Event x max", value=float(x_max_event), key="event_x_max")
        e3, e4 = st.columns(2)
        ev_y_min = e3.number_input("Event y min", value=float(y_min_event), key="event_y_min")
        ev_y_max = e4.number_input("Event y max", value=float(y_max_event), key="event_y_max")
    event_x_range = [ev_x_min, ev_x_max] if use_event_range else None
    event_y_range = [ev_y_min, ev_y_max] if use_event_range else None

    fig, event_totals = plot_total_changes(combined, x_range=event_x_range, y_range=event_y_range, label_top_n=label_top_n_events)
    st.plotly_chart(fig, use_container_width=True)
    st.dataframe(event_totals.sort_values(["stabilizing_events", "destabilizing_events"], ascending=False), use_container_width=True)

if active_page == "10 Compound correlation":
    c1, c2 = st.columns(2)
    compound_a = c1.selectbox("Compound A", options=all_compounds, index=0, key="corr_a")
    default_b_index = 1 if len(all_compounds) > 1 else 0
    compound_b = c2.selectbox("Compound B", options=all_compounds, index=default_b_index, key="corr_b")
    label_top_n_corr = st.slider("Max additional correlation outlier protein labels", min_value=0, max_value=100, value=20, step=5, key="corr_label_top_n")
    show_ols_trendline = st.checkbox(
        "Show OLS regression line",
        value=False,
        help="Disabled by default because the Pearson R value already summarizes global correlation; the fitted line can be visually confused with a biological threshold or the y=x identity line.",
        key="corr_show_ols",
    )
    fig, shared, r, p = plot_two_compound_correlation(combined, compound_a, compound_b, label_top_n=label_top_n_corr, show_ols=show_ols_trendline)
    if np.isfinite(r):
        st.write(f"**Pearson R = {r:.4f}**, **p = {format_p_value(p)}**, shared proteins = **{len(shared):,}**")
    st.plotly_chart(fig, use_container_width=True)
    st.caption("Known targets of either selected compound are always labeled. The gray dashed diagonal is y=x; the OLS regression line is optional and disabled by default.")
    st.caption("The table is sorted by `outlier_score`, which combines distance from the main cloud and absolute log2FC difference between the two compounds.")
    st.dataframe(shared, use_container_width=True)

if active_page == "Data tables":
    st.subheader("Merged measurement table")
    st.download_button(
        "Download merged table as CSV",
        data=combined.to_csv(index=False).encode("utf-8-sig"),
        file_name="merged_thermal_proteome_measurements_with_nSD.csv",
        mime="text/csv",
    )
    st.dataframe(combined, use_container_width=True, height=520)

    st.subheader("Protein-centric statistics")
    st.download_button(
        "Download protein stats as CSV",
        data=protein_stats.to_csv(index=False).encode("utf-8-sig"),
        file_name="protein_centric_sd_stats.csv",
        mime="text/csv",
    )
    st.dataframe(protein_stats, use_container_width=True, height=360)

    st.subheader("In-house file matching status")
    if not file_status.empty:
        st.dataframe(file_status, use_container_width=True)
        st.download_button(
            "Download file status as CSV",
            data=file_status.to_csv(index=False).encode("utf-8-sig"),
            file_name="inhouse_file_matching_status.csv",
            mime="text/csv",
        )
    else:
        st.info("No in-house file status available.")
