"""Parquet knowledge-graph loader for the thermal-proteomics prioritization pipeline.

Expected full KG files:
  - datasets/nodes.parquet
  - datasets/edges.parquet

Relevant schema (as observed in user-provided samples):
  nodes: id, label, properties
  edges: from, to, label, relation, undirected, properties

Relevant labels:
  - GEN: gene node; properties.symbol is the human gene symbol
  - DIS: disease node; properties.name is the disease display name
  - GEN-GEN / INTERACTS_WITH: gene-gene interaction
  - DIS-GEN / ASSOCIATED_WITH: disease-gene association;
    properties.evidence_score is the disease-gene edge score

The loader normalizes the parquet KG into the legacy in-memory edge table used by
this project: x_name, y_name, x_type, y_type, relation, score, distance.
"""
from __future__ import annotations

import json
import math
import os
import re
from collections import defaultdict
from typing import Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import networkx as nx


NULL_STRINGS = {"", "nan", "none", "null", "unknown", "na", "n/a"}


def _json_obj(value):
    if isinstance(value, dict):
        return value
    if value is None:
        return {}
    try:
        if pd.isna(value):
            return {}
    except Exception:
        pass
    if isinstance(value, (bytes, bytearray)):
        try:
            value = value.decode("utf-8")
        except Exception:
            return {}
    if isinstance(value, str):
        value = value.strip()
        if not value:
            return {}
        try:
            obj = json.loads(value)
            return obj if isinstance(obj, dict) else {}
        except Exception:
            return {}
    return {}


def _clean_text(value) -> str:
    if value is None:
        return ""
    try:
        if pd.isna(value):
            return ""
    except Exception:
        pass
    s = str(value).strip()
    return "" if s.lower() in NULL_STRINGS else s


def normalize_disease_alias(value) -> str:
    """Normalize a disease name/synonym for robust exact alias matching."""
    s = _clean_text(value).casefold()
    if not s:
        return ""
    s = s.replace("&", " and ")
    s = re.sub(r"[_/\\]+", " ", s)
    s = re.sub(r"[^\w\s-]+", " ", s, flags=re.UNICODE)
    s = re.sub(r"[-\s]+", " ", s).strip()
    return s


def _iter_listlike(value) -> Iterable[str]:
    if value is None:
        return []
    if isinstance(value, (list, tuple, set)):
        return [str(x) for x in value if _clean_text(x)]
    return []


def _require_pyarrow_dataset():
    try:
        import pyarrow.dataset as ds  # type: ignore
        return ds
    except Exception as exc:  # pragma: no cover - dependency message
        raise ImportError(
            "Reading the parquet KG requires pyarrow. Install it with `pip install pyarrow`."
        ) from exc


def _scan_batches(path: str, columns: Sequence[str], label_values: Sequence[str], batch_size: int = 65536):
    ds = _require_pyarrow_dataset()
    dataset = ds.dataset(path, format="parquet")
    schema_names = set(dataset.schema.names)
    missing = [c for c in columns if c not in schema_names]
    if missing:
        raise ValueError(f"Parquet file {path} is missing required columns: {missing}")
    filt = None
    if label_values and "label" in schema_names:
        for val in label_values:
            expr = ds.field("label") == val
            filt = expr if filt is None else (filt | expr)
    scanner = dataset.scanner(columns=list(columns), filter=filt, batch_size=int(batch_size))
    yield from scanner.to_batches()


def load_parquet_node_maps(nodes_path: str, batch_size: int = 32768):
    """Stream GEN/DIS nodes and build Ensembl->symbol and disease ID->name maps."""
    gene_id_to_symbol: Dict[str, str] = {}
    disease_id_to_name: Dict[str, str] = {}
    disease_alias_candidates: Dict[str, set] = defaultdict(set)
    node_rows = {"GEN": 0, "DIS": 0}
    invalid_gene_symbol = 0
    invalid_disease_name = 0

    synonym_keys = [
        "exact_synonyms", "related_synonyms", "narrow_synonyms", "broad_synonyms",
        "concept_names", "snomed_full_names", "obsolete_terms",
    ]

    for batch in _scan_batches(nodes_path, ["id", "label", "properties"], ["GEN", "DIS"], batch_size=batch_size):
        pdf = batch.to_pandas()
        for row in pdf.itertuples(index=False):
            node_id = _clean_text(getattr(row, "id"))
            label = _clean_text(getattr(row, "label")).upper()
            props = _json_obj(getattr(row, "properties"))
            if not node_id or label not in {"GEN", "DIS"}:
                continue
            node_rows[label] += 1
            if label == "GEN":
                symbol = _clean_text(props.get("symbol"))
                if not symbol:
                    invalid_gene_symbol += 1
                    continue
                # Prefer the first non-empty symbol for a stable ID mapping.
                gene_id_to_symbol.setdefault(node_id, symbol)
            else:
                name = _clean_text(props.get("name"))
                if not name:
                    invalid_disease_name += 1
                    name = node_id
                disease_id_to_name.setdefault(node_id, name)

                aliases = {node_id, name, _clean_text(props.get("code")), _clean_text(props.get("umls_cui"))}
                for key in synonym_keys:
                    aliases.update(_iter_listlike(props.get(key)))
                for alias in aliases:
                    norm = normalize_disease_alias(alias)
                    if norm:
                        disease_alias_candidates[norm].add(name)

    # Unique aliases are safe for automatic resolution. Ambiguous aliases are retained in a QC table.
    disease_alias_to_name = {
        alias: next(iter(names))
        for alias, names in disease_alias_candidates.items()
        if len(names) == 1
    }
    ambiguity_rows = [
        {"Normalized_Alias": alias, "Candidate_Diseases": ";".join(sorted(names)), "N_Candidates": len(names)}
        for alias, names in disease_alias_candidates.items()
        if len(names) > 1
    ]
    ambiguity_df = pd.DataFrame(ambiguity_rows)

    report = {
        "Gene_Node_Rows": node_rows["GEN"],
        "Disease_Node_Rows": node_rows["DIS"],
        "Mapped_Gene_IDs": len(gene_id_to_symbol),
        "Mapped_Disease_IDs": len(disease_id_to_name),
        "Unique_Disease_Aliases": len(disease_alias_to_name),
        "Ambiguous_Disease_Aliases": len(ambiguity_rows),
        "Gene_Nodes_Missing_Symbol": invalid_gene_symbol,
        "Disease_Nodes_Missing_Name": invalid_disease_name,
    }
    return gene_id_to_symbol, disease_id_to_name, disease_alias_to_name, ambiguity_df, report


def _positive_float(value, default=np.nan):
    try:
        x = float(value)
    except Exception:
        return default
    if not np.isfinite(x) or x <= 0:
        return default
    return x


def load_normalized_parquet_edges(
    edges_path: str,
    gene_id_to_symbol: Mapping[str, str],
    disease_id_to_name: Mapping[str, str],
    ppi_edge_weight: float = 1.0,
    min_disease_evidence_score: float = 0.0,
    batch_size: int = 65536,
):
    """Stream relevant parquet edges and normalize them for the existing pipeline.

    Disease-gene score = properties.evidence_score (raw positive value).
    Gene-gene score = constant ``ppi_edge_weight`` because the sample GEN-GEN
    edges contain provenance but no numeric confidence score.

    Duplicate pairs are collapsed by retaining the maximum positive score.
    """
    ppi_edge_weight = float(ppi_edge_weight)
    if not np.isfinite(ppi_edge_weight) or ppi_edge_weight <= 0:
        raise ValueError("ppi_edge_weight must be a positive finite number")
    min_disease_evidence_score = max(0.0, float(min_disease_evidence_score))

    ppi_scores: Dict[Tuple[str, str], float] = {}
    disease_scores: Dict[Tuple[str, str], float] = {}
    stats = defaultdict(int)

    columns = ["from", "to", "label", "relation", "undirected", "properties"]
    for batch in _scan_batches(edges_path, columns, ["GEN-GEN", "DIS-GEN"], batch_size=batch_size):
        pdf = batch.to_pandas()
        for src_raw, dst_raw, label_raw, props_raw in zip(
            pdf["from"].tolist(), pdf["to"].tolist(), pdf["label"].tolist(), pdf["properties"].tolist()
        ):
            src = _clean_text(src_raw)
            dst = _clean_text(dst_raw)
            label = _clean_text(label_raw).upper()
            if not src or not dst:
                stats["Missing_Endpoint_ID"] += 1
                continue

            if label == "GEN-GEN":
                stats["GEN_GEN_Rows"] += 1
                g1 = gene_id_to_symbol.get(src)
                g2 = gene_id_to_symbol.get(dst)
                if not g1 or not g2:
                    stats["GEN_GEN_Unmapped_Endpoint"] += 1
                    continue
                if g1 == g2:
                    stats["GEN_GEN_Self_Loop"] += 1
                    continue
                pair = tuple(sorted((str(g1), str(g2))))
                ppi_scores[pair] = max(ppi_scores.get(pair, 0.0), ppi_edge_weight)

            elif label == "DIS-GEN":
                stats["DIS_GEN_Rows"] += 1
                disease_id = gene_id = None
                if src in disease_id_to_name and dst in gene_id_to_symbol:
                    disease_id, gene_id = src, dst
                elif dst in disease_id_to_name and src in gene_id_to_symbol:
                    disease_id, gene_id = dst, src
                else:
                    stats["DIS_GEN_Unmapped_Endpoint"] += 1
                    continue
                props = _json_obj(props_raw)
                score = _positive_float(props.get("evidence_score"), default=np.nan)
                if not np.isfinite(score):
                    stats["DIS_GEN_Missing_Nonpositive_Evidence"] += 1
                    continue
                if score < min_disease_evidence_score:
                    stats["DIS_GEN_Below_Min_Evidence"] += 1
                    continue
                disease = disease_id_to_name[disease_id]
                gene = gene_id_to_symbol[gene_id]
                pair = (str(disease), str(gene))
                disease_scores[pair] = max(disease_scores.get(pair, 0.0), float(score))

    rows: List[dict] = []
    for (g1, g2), score in ppi_scores.items():
        rows.append({
            "x_name": g1, "y_name": g2,
            "x_type": "gene", "y_type": "gene",
            "relation": "protein_protein",
            "score": float(score),
            "source_label": "GEN-GEN",
            "source_relation": "INTERACTS_WITH",
        })
    for (disease, gene), score in disease_scores.items():
        rows.append({
            "x_name": disease, "y_name": gene,
            "x_type": "disease", "y_type": "gene",
            "relation": "disease_protein",
            "score": float(score),
            "source_label": "DIS-GEN",
            "source_relation": "ASSOCIATED_WITH",
        })

    df_kg = pd.DataFrame(rows)
    if df_kg.empty:
        df_kg = pd.DataFrame(columns=[
            "x_name", "y_name", "x_type", "y_type", "relation", "score",
            "source_label", "source_relation", "weight", "distance"
        ])
    else:
        df_kg["score"] = pd.to_numeric(df_kg["score"], errors="coerce")
        df_kg = df_kg[np.isfinite(df_kg["score"]) & (df_kg["score"] > 0)].copy()
        df_kg["weight"] = df_kg["score"]
        df_kg["distance"] = 1.0 / df_kg["score"]
        df_kg = df_kg.reset_index(drop=True)

    stats.update({
        "Normalized_PPI_Edges": len(ppi_scores),
        "Normalized_Disease_Gene_Edges": len(disease_scores),
        "Normalized_Total_Edges": len(df_kg),
    })
    return df_kg, dict(stats)


def resolve_disease_name(value, disease_alias_to_name: Mapping[str, str], graph_nodes: Optional[set] = None) -> Optional[str]:
    """Resolve a disease ID/name/synonym to the canonical graph disease name."""
    raw = _clean_text(value)
    if not raw:
        return None
    if graph_nodes is not None and raw in graph_nodes:
        return raw
    norm = normalize_disease_alias(raw)
    resolved = disease_alias_to_name.get(norm)
    if resolved and (graph_nodes is None or resolved in graph_nodes):
        return resolved
    return None


def build_parquet_kg_context(
    edges_path: str,
    nodes_path: str,
    ppi_edge_weight: float = 1.0,
    min_disease_evidence_score: float = 0.0,
):
    """Load parquet KG and build the reusable NetworkX context."""
    if not os.path.exists(edges_path):
        raise FileNotFoundError(f"KG edges parquet not found: {edges_path}")
    if not os.path.exists(nodes_path):
        raise FileNotFoundError(f"KG nodes parquet not found: {nodes_path}")

    gene_map, disease_map, alias_map, ambiguity_df, node_report = load_parquet_node_maps(nodes_path)
    df_kg, edge_report = load_normalized_parquet_edges(
        edges_path,
        gene_id_to_symbol=gene_map,
        disease_id_to_name=disease_map,
        ppi_edge_weight=ppi_edge_weight,
        min_disease_evidence_score=min_disease_evidence_score,
    )
    if df_kg.empty:
        raise ValueError("No usable GEN-GEN or DIS-GEN edges remained after parquet KG normalization.")

    df_prot = df_kg[df_kg["relation"].eq("protein_protein")]
    G_prot = nx.from_pandas_edgelist(df_prot, source="x_name", target="y_name")
    protein_degree_dict = dict(G_prot.degree())

    G_kg = nx.from_pandas_edgelist(
        df_kg,
        source="x_name",
        target="y_name",
        edge_attr=["relation", "score", "distance", "source_label", "source_relation"],
        create_using=nx.Graph(),
    )
    node_to_idx = {node: i for i, node in enumerate(G_kg.nodes())}
    all_diseases = sorted({
        str(x) for x in df_kg.loc[df_kg["relation"].eq("disease_protein"), "x_name"].dropna().tolist()
    })

    report = {
        **node_report,
        **edge_report,
        "Graph_Nodes": G_kg.number_of_nodes(),
        "Graph_Edges": G_kg.number_of_edges(),
        "Graph_Protein_Nodes_With_PPI_Degree": len(protein_degree_dict),
        "Graph_Disease_Nodes": len(all_diseases),
        "PPI_Constant_Edge_Weight": float(ppi_edge_weight),
        "Min_Disease_Evidence_Score_Filter": float(min_disease_evidence_score),
    }

    return {
        "df_kg": df_kg,
        "G_kg": G_kg,
        "node_to_idx": node_to_idx,
        "protein_degree_dict": protein_degree_dict,
        "all_diseases_in_kg": all_diseases,
        "gene_id_to_symbol": gene_map,
        "disease_id_to_name": disease_map,
        "disease_alias_to_name": alias_map,
        "disease_alias_ambiguities": ambiguity_df,
        "loading_report": pd.DataFrame([report]),
    }


def save_parquet_kg_qc(context: Mapping, output_dir: str):
    os.makedirs(output_dir, exist_ok=True)
    report = context.get("loading_report")
    if isinstance(report, pd.DataFrame):
        report.to_csv(os.path.join(output_dir, "Parquet_KG_Loading_Report.csv"), index=False)
    ambiguities = context.get("disease_alias_ambiguities")
    if isinstance(ambiguities, pd.DataFrame) and not ambiguities.empty:
        ambiguities.to_csv(os.path.join(output_dir, "Parquet_KG_Disease_Alias_Ambiguities.csv"), index=False)
