"""Parquet knowledge-graph loading utilities for the TIDPC benchmark.

The benchmark reads the native KG layout directly:

* nodes.parquet: id, label, properties
* edges.parquet: from, to, label, relation, undirected, properties

Disease-gene priors are taken only from
``edges.properties.evidence_score``.  No legacy ``kg.csv`` or generic
``score`` fallback is used for disease association scores.
"""
from __future__ import annotations

import json
import math
import re
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, Iterable, Mapping, Optional, Sequence

import numpy as np
import pandas as pd

NULL_STRINGS = {"", "nan", "none", "null", "unknown", "na", "n/a"}
SYNONYM_KEYS = (
    "exact_synonyms",
    "related_synonyms",
    "narrow_synonyms",
    "broad_synonyms",
    "concept_names",
    "snomed_full_names",
    "obsolete_terms",
)


def _clean_text(value: Any) -> str:
    if value is None:
        return ""
    text = str(value).strip()
    return "" if text.casefold() in NULL_STRINGS else text


def normalize_disease_key(value: Any) -> str:
    """Normalize disease names/synonyms for case-insensitive KG matching."""
    text = _clean_text(value).casefold()
    if not text:
        return ""
    text = text.replace("&", " and ")
    text = re.sub(r"[_/\\]+", " ", text)
    text = re.sub(r"[^\w\s-]+", " ", text, flags=re.UNICODE)
    return re.sub(r"[-\s]+", " ", text).strip()


def normalize_gene_key(value: Any) -> str:
    """Normalize a gene/protein symbol for lookup."""
    return _clean_text(value).upper()


def _as_dict(value: Any) -> Dict[str, Any]:
    """Parse struct/map/JSON-string Parquet properties into a plain dict."""
    if isinstance(value, Mapping):
        return dict(value)
    if value is None:
        return {}
    if isinstance(value, (bytes, bytearray)):
        try:
            value = value.decode("utf-8")
        except Exception:
            return {}
    if isinstance(value, str):
        text = value.strip()
        if not text:
            return {}
        try:
            parsed = json.loads(text)
        except Exception:
            return {}
        return dict(parsed) if isinstance(parsed, Mapping) else {}
    if isinstance(value, list):
        try:
            return dict(value)
        except Exception:
            return {}
    # pandas/pyarrow scalars may expose as_py().
    if hasattr(value, "as_py"):
        try:
            return _as_dict(value.as_py())
        except Exception:
            return {}
    return {}


def _iter_strings(value: Any) -> Iterable[str]:
    if value is None:
        return []
    if isinstance(value, str):
        # Synonym fields in the user's KG are normally arrays.  Preserve a
        # scalar string as one alias rather than splitting on punctuation.
        text = _clean_text(value)
        return [text] if text else []
    if isinstance(value, (list, tuple, set, np.ndarray)):
        return [_clean_text(item) for item in value if _clean_text(item)]
    if hasattr(value, "as_py"):
        try:
            return _iter_strings(value.as_py())
        except Exception:
            return []
    return []


def _positive_float(value: Any) -> Optional[float]:
    try:
        number = float(value)
    except Exception:
        return None
    return number if math.isfinite(number) and number > 0 else None


def _require_pyarrow_dataset():
    try:
        import pyarrow.dataset as ds  # type: ignore
    except Exception as exc:  # pragma: no cover - environment dependency
        raise ImportError(
            "Reading the native KG requires pyarrow. Install it with: pip install pyarrow"
        ) from exc
    return ds


def _dataset_rows(path: str, required_columns: Sequence[str], batch_size: int = 65536):
    ds = _require_pyarrow_dataset()
    dataset = ds.dataset(str(path), format="parquet")
    missing = sorted(set(required_columns) - set(dataset.schema.names))
    if missing:
        raise ValueError(f"{path} is missing required Parquet columns: {missing}")
    scanner = dataset.scanner(columns=list(required_columns), batch_size=int(batch_size))
    for batch in scanner.to_batches():
        yield from batch.to_pylist()


def _node_record(row: Mapping[str, Any]) -> Dict[str, Any]:
    node_id = _clean_text(row.get("id"))
    label = _clean_text(row.get("label")).upper()
    props = _as_dict(row.get("properties"))
    symbol = _clean_text(props.get("symbol"))
    name = _clean_text(props.get("name"))

    if label == "GEN":
        display = symbol or name or node_id
        node_type = "protein"
        aliases = {node_id, display, symbol, name}
    elif label == "DIS":
        display = name or _clean_text(props.get("code")) or node_id
        node_type = "disease"
        aliases = {
            node_id,
            display,
            name,
            _clean_text(props.get("code")),
            _clean_text(props.get("umls_cui")),
        }
        for key in SYNONYM_KEYS:
            aliases.update(_iter_strings(props.get(key)))
    else:
        display = name or symbol or node_id
        node_type = label.casefold() if label else "other"
        aliases = {node_id, display, symbol, name}

    aliases = tuple(sorted({_clean_text(alias) for alias in aliases if _clean_text(alias)}))
    return {
        "id": node_id,
        "label": label,
        "type": node_type,
        "display": display,
        "symbol": symbol,
        "name": name,
        "aliases": aliases,
    }


def _ppi_score_from_properties(props: Mapping[str, Any]) -> Optional[float]:
    # PPI evidence is allowed to use a native positive edge weight when one is
    # present. Missing values are later replaced by --ppi_default_weight.
    for key in (
        "score",
        "weight",
        "confidence",
        "combined_score",
        "interaction_score",
        "evidence_score",
    ):
        value = _positive_float(props.get(key))
        if value is not None:
            return value
    return None


def load_kg_from_parquet(
    nodes_path: str = "datasets/nodes.parquet",
    edges_path: str = "datasets/edges.parquet",
    batch_size: int = 65536,
) -> pd.DataFrame:
    """Load the native Parquet KG into the benchmark's normalized edge table.

    Returned columns include ``x_name``, ``y_name``, endpoint types,
    ``relation`` and ``score``.  For disease-gene rows, ``score`` and
    ``evidence_score`` are *strictly* the positive value from
    ``edges.properties.evidence_score``; missing/non-positive values become 0.
    For PPI rows, an available native score is retained and missing scores are
    left as NaN so the caller can apply ``--ppi_default_weight``.
    """
    nodes_path = str(Path(nodes_path))
    edges_path = str(Path(edges_path))
    if not Path(nodes_path).exists():
        raise FileNotFoundError(f"nodes.parquet not found: {nodes_path}")
    if not Path(edges_path).exists():
        raise FileNotFoundError(f"edges.parquet not found: {edges_path}")

    id_to_node: Dict[str, Dict[str, Any]] = {}
    protein_nodes = set()
    disease_names = set()
    disease_alias_to_names: Dict[str, set[str]] = defaultdict(set)

    for row in _dataset_rows(nodes_path, ["id", "label", "properties"], batch_size):
        record = _node_record(row)
        node_id = record["id"]
        if not node_id:
            continue
        id_to_node[node_id] = record
        if record["type"] == "protein" and record["display"]:
            protein_nodes.add(record["display"])
        elif record["type"] == "disease" and record["display"]:
            disease_names.add(record["display"])
            for alias in record["aliases"]:
                key = normalize_disease_key(alias)
                if key:
                    disease_alias_to_names[key].add(record["display"])

    edge_rows = []
    required_edge_columns = ["from", "to", "label", "relation", "undirected", "properties"]
    for row in _dataset_rows(edges_path, required_edge_columns, batch_size):
        source_id = _clean_text(row.get("from"))
        target_id = _clean_text(row.get("to"))
        source = id_to_node.get(source_id)
        target = id_to_node.get(target_id)
        if source is None or target is None:
            continue

        edge_label = _clean_text(row.get("label")).upper()
        raw_relation = _clean_text(row.get("relation"))
        relation_key = raw_relation.upper()
        props = _as_dict(row.get("properties"))

        source_type = source["type"]
        target_type = target["type"]
        is_ppi = (
            edge_label in {"GEN-GEN", "PROTEIN-PROTEIN"}
            or relation_key in {"INTERACTS_WITH", "PROTEIN_PROTEIN", "PPI"}
            or (source_type == "protein" and target_type == "protein")
        )
        is_disease_gene = (
            edge_label in {"DIS-GEN", "GEN-DIS", "DISEASE-GENE", "GENE-DISEASE"}
            or relation_key in {"ASSOCIATED_WITH", "DISEASE_PROTEIN", "DISEASE_GENE"}
            or {source_type, target_type} == {"disease", "protein"}
        )

        if is_ppi and source_type == "protein" and target_type == "protein":
            x_name, y_name = sorted((source["display"], target["display"]))
            ppi_score = _ppi_score_from_properties(props)
            edge_rows.append(
                {
                    "x_name": x_name,
                    "y_name": y_name,
                    "x_type": "protein",
                    "y_type": "protein",
                    "x_aliases": tuple(),
                    "y_aliases": tuple(),
                    "relation": "protein_protein",
                    "score": np.nan if ppi_score is None else float(ppi_score),
                    "evidence_score": np.nan,
                    "source_id": source_id,
                    "target_id": target_id,
                    "edge_label": edge_label,
                    "raw_relation": raw_relation,
                }
            )
            continue

        if is_disease_gene and {source_type, target_type} == {"disease", "protein"}:
            disease = source if source_type == "disease" else target
            protein = target if target_type == "protein" else source
            evidence_score = _positive_float(props.get("evidence_score"))
            evidence_score = 0.0 if evidence_score is None else float(evidence_score)
            edge_rows.append(
                {
                    # Standardize orientation to disease -> protein regardless of
                    # physical storage direction in edges.parquet.
                    "x_name": disease["display"],
                    "y_name": protein["display"],
                    "x_type": "disease",
                    "y_type": "protein",
                    "x_aliases": tuple(disease["aliases"]),
                    "y_aliases": tuple(protein["aliases"]),
                    "relation": "disease_protein",
                    "score": evidence_score,
                    "evidence_score": evidence_score,
                    "source_id": source_id,
                    "target_id": target_id,
                    "edge_label": edge_label,
                    "raw_relation": raw_relation,
                }
            )

    columns = [
        "x_name",
        "y_name",
        "x_type",
        "y_type",
        "x_aliases",
        "y_aliases",
        "relation",
        "score",
        "evidence_score",
        "source_id",
        "target_id",
        "edge_label",
        "raw_relation",
    ]
    df = pd.DataFrame(edge_rows, columns=columns)
    if df.empty:
        raise ValueError(
            "No GEN-GEN/PPI or DIS-GEN disease-gene edges were recognized in edges.parquet."
        )

    # Make PPI edges deterministic.  Native positive scores take precedence;
    # otherwise keep one NaN row and let the runner apply its configured default.
    ppi = df[df["relation"].eq("protein_protein")].copy()
    disease_gene = df[df["relation"].eq("disease_protein")].copy()
    if not ppi.empty:
        ppi["_score_sort"] = pd.to_numeric(ppi["score"], errors="coerce").fillna(-np.inf)
        ppi = (
            ppi.sort_values("_score_sort", ascending=False)
            .drop_duplicates(subset=["x_name", "y_name", "relation"], keep="first")
            .drop(columns=["_score_sort"])
        )
    df = pd.concat([ppi, disease_gene], ignore_index=True, sort=False)

    df.attrs["protein_nodes"] = tuple(sorted(protein_nodes))
    df.attrs["disease_names"] = tuple(sorted(disease_names))
    df.attrs["disease_alias_to_names"] = {
        key: tuple(sorted(values)) for key, values in disease_alias_to_names.items()
    }
    df.attrs["kg_nodes_path"] = nodes_path
    df.attrs["kg_edges_path"] = edges_path
    df.attrs["disease_score_source"] = "edges.properties.evidence_score"

    print(
        "[Info] Loaded native Parquet KG: "
        f"protein nodes={len(protein_nodes):,}, disease nodes={len(disease_names):,}, "
        f"PPI edges={len(ppi):,}, disease-gene edges={len(disease_gene):,}."
    )
    return df


def build_disease_protein_score_lookup(df_kg: pd.DataFrame) -> Dict[str, Dict[str, float]]:
    """Build alias-aware disease -> gene -> direct evidence-score lookup."""
    if df_kg is None or df_kg.empty:
        return {}
    required = {"x_name", "y_name", "relation", "evidence_score"}
    if not required.issubset(df_kg.columns):
        missing = sorted(required - set(df_kg.columns))
        raise ValueError(f"Normalized Parquet KG is missing columns: {missing}")

    lookup: Dict[str, Dict[str, float]] = {}
    sub = df_kg[df_kg["relation"].astype(str).eq("disease_protein")]
    for row in sub.itertuples(index=False):
        disease_name = _clean_text(getattr(row, "x_name", ""))
        gene = normalize_gene_key(getattr(row, "y_name", ""))
        score = _positive_float(getattr(row, "evidence_score", None))
        if not disease_name or not gene or score is None:
            continue

        aliases = set(_iter_strings(getattr(row, "x_aliases", ())))
        aliases.add(disease_name)
        for alias in aliases:
            disease_key = normalize_disease_key(alias)
            if not disease_key:
                continue
            gene_scores = lookup.setdefault(disease_key, {})
            gene_scores[gene] = max(float(score), float(gene_scores.get(gene, 0.0)))
    return lookup


def get_disease_protein_score(
    score_lookup: Mapping[str, Mapping[str, float]], disease_name: Any, gene: Any
) -> float:
    """Return the direct Parquet evidence_score for a disease-gene pair."""
    disease_key = normalize_disease_key(disease_name)
    gene_key = normalize_gene_key(gene)
    try:
        value = float(score_lookup.get(disease_key, {}).get(gene_key, 0.0))
    except Exception:
        return 0.0
    return value if math.isfinite(value) and value > 0 else 0.0
