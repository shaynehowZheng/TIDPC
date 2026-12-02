#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Small editor/query tool for a Parquet knowledge graph.

Expected KG layout
------------------
  datasets/nodes.parquet
  datasets/edges.parquet

Observed schema from the user's KG samples:
  nodes: id, label, properties
  edges: from, to, label, relation, undirected, properties

Important conventions
---------------------
  GEN node symbol:              nodes.properties.symbol
  DIS node display name:        nodes.properties.name
  DIS synonyms:                 nodes.properties.*_synonyms
  Disease-gene evidence score:  edges.properties.evidence_score

The script is intentionally self-contained. It supports:
  1) schema/info inspection
  2) node queries by ID, gene symbol, disease name or synonym
  3) edge queries by endpoint/relation/label/evidence score; ambiguous names search all matches
  4) adding a specified relationship
  5) modifying specified relationships
  6) batch-modifying many relationships from CSV/TSV in one run
  7) saving a schema-preserving edited KG to a new directory

Dependencies:
  pip install pyarrow pandas

Examples
--------
# Inspect KG
python parquet_kg_editor.py info --nodes datasets/nodes.parquet --edges datasets/edges.parquet

# Query a disease or gene
python parquet_kg_editor.py query-node --nodes datasets/nodes.parquet --edges datasets/edges.parquet --term cancer
python parquet_kg_editor.py query-node --nodes datasets/nodes.parquet --edges datasets/edges.parquet --term TP53 --exact

# Query DIS-GEN edges
python parquet_kg_editor.py query-edge --nodes datasets/nodes.parquet --edges datasets/edges.parquet \
  --source "lung cancer" --source-label DIS --label DIS-GEN \
  --relation ASSOCIATED_WITH --min-evidence-score 0.05

# Add a disease-gene relationship
python parquet_kg_editor.py add-edge --nodes datasets/nodes.parquet --edges datasets/edges.parquet \
  --source "lung cancer" --target TP53 --relation ASSOCIATED_WITH --label DIS-GEN \
  --undirected true --evidence-score 0.72 --out-dir datasets_edited

# Modify evidence_score on a specified relationship.  Ambiguous disease names
# are resolved against existing matching edges.  If exactly one edge matches,
# it is edited automatically; multiple matches require an exact node ID or
# --modify-all-matches.
python parquet_kg_editor.py modify-edge --nodes datasets/nodes.parquet --edges datasets/edges.parquet \
  --source "lung cancer" --source-label DIS --target TP53 --target-label GEN \
  --relation ASSOCIATED_WITH --label DIS-GEN \
  --set-evidence-score 0.85 --out-dir datasets_edited

# Batch modify from CSV/TSV with columns gene,disease,evidence_score
python parquet_kg_editor.py batch-modify-edge --input relationship_updates.csv \
  --out-dir datasets_edited
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import os
import re
import shutil
import sys
import tempfile
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, Iterable, Iterator, List, Mapping, Optional, Sequence, Set, Tuple

NULL_STRINGS = {"", "nan", "none", "null", "unknown", "na", "n/a"}
SCRIPT_VERSION = "1.3-batch-edge-modify"

SYNONYM_KEYS = (
    "exact_synonyms",
    "related_synonyms",
    "narrow_synonyms",
    "broad_synonyms",
    "concept_names",
    "snomed_full_names",
    "obsolete_terms",
)


def _require_pyarrow():
    try:
        import pyarrow as pa  # type: ignore
        import pyarrow.dataset as ds  # type: ignore
        import pyarrow.parquet as pq  # type: ignore
        return pa, ds, pq
    except Exception as exc:
        raise ImportError(
            "This script requires pyarrow. Install it with: pip install pyarrow pandas"
        ) from exc


def _clean_text(value: Any) -> str:
    if value is None:
        return ""
    s = str(value).strip()
    return "" if s.casefold() in NULL_STRINGS else s


def _norm(value: Any) -> str:
    s = _clean_text(value).casefold()
    if not s:
        return ""
    s = s.replace("&", " and ")
    s = re.sub(r"[_/\\]+", " ", s)
    s = re.sub(r"[^\w\s-]+", " ", s, flags=re.UNICODE)
    return re.sub(r"[-\s]+", " ", s).strip()


def _as_dict(value: Any) -> Dict[str, Any]:
    """Parse a Parquet struct/map/JSON-string properties field into a dict."""
    if isinstance(value, dict):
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
            obj = json.loads(text)
            return dict(obj) if isinstance(obj, dict) else {}
        except Exception:
            return {}
    # pyarrow MapScalar converted through pandas can occasionally appear list-like.
    if isinstance(value, list):
        try:
            return dict(value)
        except Exception:
            return {}
    return {}


def _iter_strings(value: Any) -> Iterable[str]:
    if value is None:
        return []
    if isinstance(value, (list, tuple, set)):
        return [_clean_text(x) for x in value if _clean_text(x)]
    return []


def _positive_float(value: Any) -> Optional[float]:
    try:
        x = float(value)
    except Exception:
        return None
    return x if math.isfinite(x) and x > 0 else None


def _parse_bool(value: str) -> bool:
    s = str(value).strip().casefold()
    if s in {"1", "true", "t", "yes", "y"}:
        return True
    if s in {"0", "false", "f", "no", "n"}:
        return False
    raise argparse.ArgumentTypeError(f"Invalid boolean value: {value!r}")


def _json_mapping(text: Optional[str]) -> Dict[str, Any]:
    if text is None or str(text).strip() == "":
        return {}
    try:
        obj = json.loads(text)
    except Exception as exc:
        raise argparse.ArgumentTypeError(f"Invalid JSON object: {text}") from exc
    if not isinstance(obj, dict):
        raise argparse.ArgumentTypeError("Expected a JSON object, e.g. '{\"source\": \"manual\"}'")
    return obj



def _header_key(value: Any) -> str:
    """Normalize a tabular column name for tolerant CSV/TSV parsing."""
    s = _clean_text(value).casefold()
    s = re.sub(r"[^a-z0-9]+", "_", s)
    return s.strip("_")


def _first_present(row: Mapping[str, Any], aliases: Sequence[str]) -> str:
    for alias in aliases:
        value = row.get(_header_key(alias))
        if _clean_text(value):
            return _clean_text(value)
    return ""


def _optional_bool(value: Any, default: bool = False) -> bool:
    text = _clean_text(value)
    return default if not text else _parse_bool(text)


def _detect_delimiter(path: str, delimiter: str = "auto") -> str:
    key = _clean_text(delimiter).casefold()
    if key in {"tab", "tsv", "\\t"}:
        return "\t"
    if key in {"comma", "csv", ","}:
        return ","
    if key in {"semicolon", ";"}:
        return ";"
    if key not in {"", "auto"}:
        if len(delimiter) != 1:
            raise ValueError("--delimiter must be auto, csv, tsv, comma, tab, semicolon, or one character")
        return delimiter

    suffix = Path(path).suffix.casefold()
    if suffix in {".tsv", ".tab"}:
        return "\t"
    if suffix == ".csv":
        return ","
    with open(path, "r", encoding="utf-8-sig", newline="") as handle:
        sample = handle.read(8192)
    try:
        return csv.Sniffer().sniff(sample, delimiters=",\t;").delimiter
    except csv.Error:
        return "\t" if "\t" in sample else ","


def _load_batch_modify_requests(
    path: str,
    mode: str = "auto",
    delimiter: str = "auto",
    default_label: str = "DIS-GEN",
    default_relation: str = "ASSOCIATED_WITH",
    default_include_reverse: bool = True,
    default_modify_all_matches: bool = False,
) -> List[Dict[str, Any]]:
    """Read batch edge modifications from CSV/TSV.

    Supported convenient format:
        gene,disease,evidence_score
        CDK4,cancer,0.8483692730390453

    Generic source/target columns are also supported.  In gene-disease mode the
    physical selector is normalized to disease -> gene with DIS/GEN labels.
    """
    input_path = Path(path)
    if not input_path.exists():
        raise FileNotFoundError(f"Batch input not found: {input_path}")
    sep = _detect_delimiter(str(input_path), delimiter)
    with input_path.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle, delimiter=sep)
        if not reader.fieldnames:
            raise ValueError(f"Batch input has no header: {input_path}")
        raw_rows = list(reader)

    if not raw_rows:
        raise ValueError(f"Batch input contains no data rows: {input_path}")

    requests: List[Dict[str, Any]] = []
    mode_key = _clean_text(mode).casefold().replace("_", "-") or "auto"
    for row_number, raw in enumerate(raw_rows, start=2):
        row = {_header_key(k): v for k, v in raw.items() if k is not None}
        gene = _first_present(row, ["gene", "gene_symbol", "protein", "protein_symbol"])
        disease = _first_present(row, ["disease", "disease_name", "condition", "phenotype"])
        source = _first_present(row, ["source", "source_term", "from"])
        target = _first_present(row, ["target", "target_term", "to"])
        score_text = _first_present(
            row,
            ["evidence_score", "score", "new_evidence_score", "set_evidence_score", "weight"],
        )
        if not score_text:
            raise ValueError(f"Row {row_number}: missing evidence_score/score")
        score = _positive_float(score_text)
        if score is None:
            raise ValueError(f"Row {row_number}: invalid positive evidence score {score_text!r}")

        row_mode = mode_key
        if row_mode == "auto":
            row_mode = "gene-disease" if gene and disease else "source-target"

        if row_mode == "gene-disease":
            if not gene or not disease:
                raise ValueError(
                    f"Row {row_number}: gene-disease mode requires gene and disease columns"
                )
            # The KG convention is DIS-GEN, so normalize user-friendly
            # 'gene - disease' rows to disease as source and gene as target.
            source = disease
            target = gene
            source_label = _first_present(row, ["source_label", "disease_label"]) or "DIS"
            target_label = _first_present(row, ["target_label", "gene_label"]) or "GEN"
        elif row_mode == "source-target":
            if not source or not target:
                raise ValueError(
                    f"Row {row_number}: source-target mode requires source and target columns"
                )
            source_label = _first_present(row, ["source_label"])
            target_label = _first_present(row, ["target_label"])
        else:
            raise ValueError(f"Unsupported batch mode: {mode!r}")

        request = {
            "row_number": row_number,
            "gene": gene,
            "disease": disease,
            "source": source,
            "target": target,
            "source_label": source_label,
            "target_label": target_label,
            "label": _first_present(row, ["label", "edge_label"]) or default_label,
            "relation": _first_present(row, ["relation", "edge_relation"]) or default_relation,
            "include_reverse": _optional_bool(
                _first_present(row, ["include_reverse"]), default_include_reverse
            ),
            "modify_all_matches": _optional_bool(
                _first_present(row, ["modify_all_matches"]), default_modify_all_matches
            ),
            "set_evidence_score": score,
        }
        requests.append(request)
    return requests


def _write_batch_report(path: str, rows: Sequence[Mapping[str, Any]]) -> None:
    report_path = Path(path)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    keys = [
        "row_number",
        "gene",
        "disease",
        "source",
        "target",
        "resolved_source_ids",
        "resolved_target_ids",
        "label",
        "relation",
        "new_evidence_score",
        "matched_edge_rows",
        "auto_narrowed_to_unique_edge",
        "modify_all_matches",
        "status",
        "matching_edge_preview",
    ]
    with report_path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=keys)
        writer.writeheader()
        for rec in rows:
            out: Dict[str, Any] = {}
            for key in keys:
                value = rec.get(key)
                if isinstance(value, (dict, list, tuple, set)):
                    value = json.dumps(value, ensure_ascii=False, default=str)
                out[key] = value
            writer.writerow(out)

def _dataset(path: str):
    _, ds, _ = _require_pyarrow()
    return ds.dataset(path, format="parquet")


def _iter_batches(path: str, columns: Optional[Sequence[str]] = None, batch_size: int = 65536):
    dataset = _dataset(path)
    if columns is not None:
        missing = [c for c in columns if c not in dataset.schema.names]
        if missing:
            raise ValueError(f"{path} is missing required columns: {missing}")
    scanner = dataset.scanner(columns=list(columns) if columns else None, batch_size=int(batch_size))
    yield from scanner.to_batches()


def _copy_parquet_source(src: str, dst: str, overwrite: bool = False) -> None:
    src_path = Path(src)
    dst_path = Path(dst)
    if dst_path.exists():
        if not overwrite:
            raise FileExistsError(f"Output already exists: {dst_path}. Use --overwrite to replace it.")
        if dst_path.is_dir():
            shutil.rmtree(dst_path)
        else:
            dst_path.unlink()
    dst_path.parent.mkdir(parents=True, exist_ok=True)
    if src_path.is_dir():
        shutil.copytree(src_path, dst_path)
    else:
        shutil.copy2(src_path, dst_path)


class ParquetKGEditor:
    """Query and edit the user's Parquet KG while preserving edge schema."""

    def __init__(self, nodes_path: str, edges_path: str, batch_size: int = 65536):
        self.nodes_path = str(nodes_path)
        self.edges_path = str(edges_path)
        self.batch_size = int(batch_size)
        if not os.path.exists(self.nodes_path):
            raise FileNotFoundError(f"Nodes parquet not found: {self.nodes_path}")
        if not os.path.exists(self.edges_path):
            raise FileNotFoundError(f"Edges parquet not found: {self.edges_path}")

        self.node_ds = _dataset(self.nodes_path)
        self.edge_ds = _dataset(self.edges_path)
        self._validate_schema()

        self.id_to_node: Dict[str, Dict[str, Any]] = {}
        self.alias_to_ids: Dict[str, Set[str]] = defaultdict(set)
        self._node_index_built = False

        # Staged edits are applied only when save() is called.
        self.pending_additions: List[Dict[str, Any]] = []
        self.pending_modifications: List[Tuple[Dict[str, Any], Dict[str, Any]]] = []

    def _validate_schema(self) -> None:
        node_required = {"id", "label", "properties"}
        edge_required = {"from", "to", "label", "relation", "undirected", "properties"}
        missing_nodes = sorted(node_required - set(self.node_ds.schema.names))
        missing_edges = sorted(edge_required - set(self.edge_ds.schema.names))
        if missing_nodes:
            raise ValueError(f"Nodes parquet missing columns: {missing_nodes}")
        if missing_edges:
            raise ValueError(f"Edges parquet missing columns: {missing_edges}")

    def info(self) -> Dict[str, Any]:
        return {
            "nodes_path": self.nodes_path,
            "edges_path": self.edges_path,
            "nodes_schema": str(self.node_ds.schema),
            "edges_schema": str(self.edge_ds.schema),
            "node_fragments": len(list(self.node_ds.get_fragments())),
            "edge_fragments": len(list(self.edge_ds.get_fragments())),
        }

    def _build_node_index(self) -> None:
        if self._node_index_built:
            return
        columns = ["id", "label", "properties"]
        for batch in _iter_batches(self.nodes_path, columns, self.batch_size):
            for row in batch.to_pylist():
                node_id = _clean_text(row.get("id"))
                label = _clean_text(row.get("label")).upper()
                props = _as_dict(row.get("properties"))
                if not node_id:
                    continue

                symbol = _clean_text(props.get("symbol"))
                name = _clean_text(props.get("name"))
                display = symbol if label == "GEN" and symbol else (name or node_id)
                rec = {
                    "id": node_id,
                    "label": label,
                    "display": display,
                    "symbol": symbol,
                    "name": name,
                    "properties": props,
                }
                self.id_to_node[node_id] = rec

                aliases = {node_id, display, symbol, name}
                if label == "DIS":
                    aliases.update({_clean_text(props.get("code")), _clean_text(props.get("umls_cui"))})
                    for key in SYNONYM_KEYS:
                        aliases.update(_iter_strings(props.get(key)))
                for alias in aliases:
                    key = _norm(alias)
                    if key:
                        self.alias_to_ids[key].add(node_id)
        self._node_index_built = True

    def resolve_nodes(self, term: str, label: Optional[str] = None) -> List[str]:
        """Resolve a term to every matching node ID.

        Query operations may legitimately match multiple ontology nodes with the
        same disease name (for example EFO and MONDO records).  Returning all
        matches lets edge queries search across those equivalent/overlapping
        records instead of failing before the edge table is scanned.
        """
        self._build_node_index()
        raw = _clean_text(term)
        label_u = _clean_text(label).upper()
        candidates: Set[str] = set()
        if raw in self.id_to_node:
            candidates.add(raw)
        candidates.update(self.alias_to_ids.get(_norm(raw), set()))
        if label_u:
            candidates = {
                x for x in candidates
                if self.id_to_node.get(x, {}).get("label") == label_u
            }
        if not candidates:
            raise KeyError(
                f"No node matched {term!r}"
                + (f" with label {label_u}" if label_u else "")
            )
        return sorted(candidates)

    def resolve_nodes_primary_first(self, term: str, label: Optional[str] = None) -> List[str]:
        """Resolve exact IDs/primary names before falling back to synonyms.

        This prevents a broad term such as ``leukemia`` from selecting
        ``childhood leukemia`` solely because the latter contains ``leukemia``
        as a synonym.  Duplicate primary ontology records (for example EFO and
        MONDO) are still retained and are narrowed safely against existing
        edges during preflight.
        """
        self._build_node_index()
        raw = _clean_text(term)
        q = _norm(raw)
        label_u = _clean_text(label).upper()
        if raw in self.id_to_node:
            rec = self.id_to_node[raw]
            if not label_u or rec.get("label") == label_u:
                return [raw]

        primary: List[str] = []
        for node_id, rec in self.id_to_node.items():
            if label_u and rec.get("label") != label_u:
                continue
            values = [rec.get("id"), rec.get("display"), rec.get("symbol"), rec.get("name")]
            if any(_norm(value) == q for value in values if _clean_text(value)):
                primary.append(node_id)
        if primary:
            return sorted(set(primary))
        return self.resolve_nodes(term, label=label)

    def resolve_node(self, term: str, label: Optional[str] = None) -> str:
        """Resolve a term to one unambiguous node ID.

        Editing operations still require one exact endpoint.  When several
        nodes match, pass the ontology/node ID directly, such as EFO_0000182.
        """
        candidates = self.resolve_nodes(term, label=label)
        if len(candidates) > 1:
            preview = [self.id_to_node[x] for x in candidates[:10]]
            raise ValueError(
                f"Ambiguous node term {term!r}; candidates: {preview}. "
                "For add/modify operations, pass an exact node ID."
            )
        return candidates[0]

    def query_nodes(
        self,
        term: Optional[str] = None,
        label: Optional[str] = None,
        exact: bool = False,
        limit: int = 50,
    ) -> List[Dict[str, Any]]:
        self._build_node_index()
        q = _norm(term) if term else ""
        label_u = _clean_text(label).upper()
        out: List[Dict[str, Any]] = []
        for rec in self.id_to_node.values():
            if label_u and rec["label"] != label_u:
                continue
            if q:
                aliases = {
                    _norm(rec.get("id")),
                    _norm(rec.get("display")),
                    _norm(rec.get("symbol")),
                    _norm(rec.get("name")),
                }
                props = rec.get("properties", {})
                if rec["label"] == "DIS":
                    for key in SYNONYM_KEYS:
                        aliases.update(_norm(x) for x in _iter_strings(props.get(key)))
                aliases.discard("")
                matched = q in aliases if exact else any(q in x for x in aliases)
                if not matched:
                    continue
            out.append(rec)
            if limit > 0 and len(out) >= limit:
                break
        return out

    def _resolve_optional_endpoint(self, term: Optional[str], label: Optional[str] = None) -> Optional[str]:
        return self.resolve_node(term, label=label) if term else None

    def _resolve_optional_endpoint_set(
        self,
        term: Optional[str],
        label: Optional[str] = None,
    ) -> Optional[Set[str]]:
        return set(self.resolve_nodes(term, label=label)) if term else None

    def _display_for_id(self, node_id: str) -> str:
        self._build_node_index()
        rec = self.id_to_node.get(node_id)
        return rec.get("display", node_id) if rec else node_id

    def query_edges(
        self,
        source: Optional[str] = None,
        target: Optional[str] = None,
        source_label: Optional[str] = None,
        target_label: Optional[str] = None,
        label: Optional[str] = None,
        relation: Optional[str] = None,
        min_evidence_score: Optional[float] = None,
        include_reverse: bool = False,
        limit: int = 100,
    ) -> List[Dict[str, Any]]:
        # Unlike add/modify operations, a query is allowed to resolve one term
        # to several ontology nodes.  The edge scan searches the union of all
        # matching endpoint IDs.
        src_ids = self._resolve_optional_endpoint_set(source, label=source_label)
        dst_ids = self._resolve_optional_endpoint_set(target, label=target_label)
        label_u = _clean_text(label).upper()
        relation_q = _clean_text(relation)
        out: List[Dict[str, Any]] = []

        for batch in _iter_batches(
            self.edges_path,
            ["from", "to", "label", "relation", "undirected", "properties"],
            self.batch_size,
        ):
            for row in batch.to_pylist():
                a = _clean_text(row.get("from"))
                b = _clean_text(row.get("to"))
                direct = (src_ids is None or a in src_ids) and (dst_ids is None or b in dst_ids)
                reverse = include_reverse and (src_ids is None or b in src_ids) and (dst_ids is None or a in dst_ids)
                if not (direct or reverse):
                    continue
                if label_u and _clean_text(row.get("label")).upper() != label_u:
                    continue
                if relation_q and _clean_text(row.get("relation")) != relation_q:
                    continue
                props = _as_dict(row.get("properties"))
                ev = _positive_float(props.get("evidence_score"))
                if min_evidence_score is not None and (ev is None or ev < float(min_evidence_score)):
                    continue
                rec = dict(row)
                rec["properties"] = props
                rec["source_display"] = self._display_for_id(a)
                rec["target_display"] = self._display_for_id(b)
                rec["evidence_score"] = ev
                out.append(rec)
                if limit > 0 and len(out) >= limit:
                    return out
        return out

    def _infer_edge_label(self, source_id: str, target_id: str) -> str:
        self._build_node_index()
        a = self.id_to_node.get(source_id, {}).get("label", "")
        b = self.id_to_node.get(target_id, {}).get("label", "")
        return f"{a}-{b}" if a and b else ""

    def stage_add_edge(
        self,
        source: str,
        target: str,
        relation: str,
        label: Optional[str] = None,
        undirected: bool = False,
        evidence_score: Optional[float] = None,
        properties: Optional[Mapping[str, Any]] = None,
    ) -> Dict[str, Any]:
        src_id = self.resolve_node(source)
        dst_id = self.resolve_node(target)
        props = dict(properties or {})
        if evidence_score is not None:
            score = _positive_float(evidence_score)
            if score is None:
                raise ValueError("evidence_score must be a positive finite number")
            props["evidence_score"] = score
        row = {
            "from": src_id,
            "to": dst_id,
            "label": _clean_text(label) or self._infer_edge_label(src_id, dst_id),
            "relation": _clean_text(relation),
            "undirected": bool(undirected),
            "properties": props,
        }
        if not row["relation"]:
            raise ValueError("relation cannot be empty")
        if not row["label"]:
            raise ValueError("Could not infer edge label; provide --label explicitly")
        self.pending_additions.append(row)
        return row

    def _preview_edge(self, row: Mapping[str, Any]) -> Dict[str, Any]:
        a = _clean_text(row.get("from"))
        b = _clean_text(row.get("to"))
        props = _as_dict(row.get("properties"))
        return {
            "from": a,
            "from_display": self._display_for_id(a),
            "to": b,
            "to_display": self._display_for_id(b),
            "label": _clean_text(row.get("label")),
            "relation": _clean_text(row.get("relation")),
            "undirected": bool(row.get("undirected")),
            "evidence_score": _positive_float(props.get("evidence_score")),
        }

    def _find_matching_edges(
        self,
        selector: Mapping[str, Any],
        preview_limit: int = 20,
    ) -> Tuple[int, List[Dict[str, Any]]]:
        """Count existing edges matched by an edit selector.

        The scan is a safety preflight.  It allows an ambiguous disease name to
        resolve to several ontology IDs, then determines which of those IDs
        actually participates in the requested relationship.
        """
        count = 0
        previews: List[Dict[str, Any]] = []
        columns = ["from", "to", "label", "relation", "undirected", "properties"]
        for batch in _iter_batches(self.edges_path, columns, self.batch_size):
            for row in batch.to_pylist():
                if not self._edge_matches(row, selector):
                    continue
                count += 1
                if len(previews) < int(preview_limit):
                    previews.append(self._preview_edge(row))
        return count, previews

    def stage_modify_edges(
        self,
        source: Optional[str] = None,
        target: Optional[str] = None,
        source_label: Optional[str] = None,
        target_label: Optional[str] = None,
        label: Optional[str] = None,
        relation: Optional[str] = None,
        include_reverse: bool = False,
        new_source: Optional[str] = None,
        new_target: Optional[str] = None,
        new_label: Optional[str] = None,
        new_relation: Optional[str] = None,
        new_undirected: Optional[bool] = None,
        set_evidence_score: Optional[float] = None,
        set_properties: Optional[Mapping[str, Any]] = None,
        replace_properties: bool = False,
        modify_all_matches: bool = False,
    ) -> Dict[str, Any]:
        # Modification selectors may resolve to several existing ontology nodes.
        # Safety is enforced by scanning the edge table before any output is
        # written: one matching edge is narrowed automatically; several matching
        # edges require --modify-all-matches or an exact node ID.
        src_ids = self._resolve_optional_endpoint_set(source, label=source_label)
        dst_ids = self._resolve_optional_endpoint_set(target, label=target_label)
        selector: Dict[str, Any] = {
            "source_ids": sorted(src_ids) if src_ids is not None else None,
            "target_ids": sorted(dst_ids) if dst_ids is not None else None,
            "label": _clean_text(label).upper(),
            "relation": _clean_text(relation),
            "include_reverse": bool(include_reverse),
        }
        if not any([
            selector["source_ids"],
            selector["target_ids"],
            selector["label"],
            selector["relation"],
        ]):
            raise ValueError("Refusing to modify all edges. Provide at least one selector.")

        updates: Dict[str, Any] = {
            # Changing an endpoint is inherently destructive, so new endpoints
            # must still resolve to one exact node.
            "new_source_id": self.resolve_node(new_source) if new_source else None,
            "new_target_id": self.resolve_node(new_target) if new_target else None,
            "new_label": _clean_text(new_label) if new_label is not None else None,
            "new_relation": _clean_text(new_relation) if new_relation is not None else None,
            "new_undirected": new_undirected,
            "set_properties": dict(set_properties or {}),
            "replace_properties": bool(replace_properties),
        }
        if set_evidence_score is not None:
            score = _positive_float(set_evidence_score)
            if score is None:
                raise ValueError("set_evidence_score must be a positive finite number")
            updates["set_properties"]["evidence_score"] = score

        has_update = any(
            updates[k] is not None
            for k in ["new_source_id", "new_target_id", "new_label", "new_relation", "new_undirected"]
        ) or bool(updates["set_properties"])
        if not has_update:
            raise ValueError("No modifications specified")

        matched_count, matched_preview = self._find_matching_edges(selector)
        if matched_count == 0:
            raise KeyError(
                "No existing edge matched the modify selector. "
                f"Resolved source IDs={selector['source_ids']}, "
                f"target IDs={selector['target_ids']}, "
                f"label={selector['label']!r}, relation={selector['relation']!r}."
            )

        auto_narrowed = False
        if matched_count == 1:
            # Use the physical orientation stored in edges.parquet.  This also
            # prevents a broad synonym selector from touching a future edge if
            # the source data changes between preflight and save.
            match = matched_preview[0]
            selector = {
                "source_ids": [match["from"]],
                "target_ids": [match["to"]],
                "label": _clean_text(match["label"]).upper(),
                "relation": _clean_text(match["relation"]),
                "include_reverse": False,
            }
            auto_narrowed = True
        elif not modify_all_matches:
            raise ValueError(
                f"Modify selector matched {matched_count} existing edges. "
                "No changes were written. Pass an exact source/target node ID, "
                "or add --modify-all-matches to modify every listed edge. "
                f"Matching edge preview: {matched_preview}"
            )

        self.pending_modifications.append((selector, updates))
        return {
            "selector": selector,
            "updates": updates,
            "matched_edge_rows": matched_count,
            "auto_narrowed_to_unique_edge": auto_narrowed,
            "modify_all_matches": bool(modify_all_matches),
            "matching_edge_preview": matched_preview,
        }

    def stage_batch_modify_edges(
        self,
        requests: Sequence[Mapping[str, Any]],
        prefer_primary_names: bool = True,
        preview_limit: int = 20,
    ) -> List[Dict[str, Any]]:
        """Preflight and stage many relationship modifications in one edge scan.

        All requests are validated before any modification is staged.  Thus a
        missing or ambiguous row aborts the whole batch and no partial KG is
        written.  The expensive edge table is scanned only once.
        """
        if not requests:
            raise ValueError("No batch modification requests were supplied")

        prepared: List[Dict[str, Any]] = []
        id_to_request_indices: Dict[str, Set[int]] = defaultdict(set)
        for index, req in enumerate(requests):
            source = _clean_text(req.get("source"))
            target = _clean_text(req.get("target"))
            if not source or not target:
                raise ValueError(f"Batch row {req.get('row_number', index + 1)} lacks source or target")
            resolver = self.resolve_nodes_primary_first if prefer_primary_names else self.resolve_nodes
            src_ids = set(resolver(source, label=req.get("source_label")))
            dst_ids = set(resolver(target, label=req.get("target_label")))
            selector = {
                "source_ids": sorted(src_ids),
                "target_ids": sorted(dst_ids),
                "label": _clean_text(req.get("label")).upper(),
                "relation": _clean_text(req.get("relation")),
                "include_reverse": bool(req.get("include_reverse")),
            }
            score = _positive_float(req.get("set_evidence_score"))
            if score is None:
                raise ValueError(
                    f"Batch row {req.get('row_number', index + 1)} has invalid evidence score"
                )
            updates = {
                "new_source_id": None,
                "new_target_id": None,
                "new_label": None,
                "new_relation": None,
                "new_undirected": None,
                "set_properties": {"evidence_score": score},
                "replace_properties": False,
            }
            prepared.append({
                "request": dict(req),
                "selector": selector,
                "updates": updates,
                "matched_count": 0,
                "previews": [],
                "matched_keys": set(),
            })
            for node_id in src_ids | dst_ids:
                id_to_request_indices[node_id].add(index)

        columns = ["from", "to", "label", "relation", "undirected", "properties"]
        for batch in _iter_batches(self.edges_path, columns, self.batch_size):
            for row in batch.to_pylist():
                a = _clean_text(row.get("from"))
                b = _clean_text(row.get("to"))
                candidate_indices = id_to_request_indices.get(a, set()) | id_to_request_indices.get(b, set())
                if not candidate_indices:
                    continue
                for index in candidate_indices:
                    item = prepared[index]
                    if not self._edge_matches(row, item["selector"]):
                        continue
                    item["matched_count"] += 1
                    item["matched_keys"].add(
                        (a, b, _clean_text(row.get("label")).upper(), _clean_text(row.get("relation")))
                    )
                    if len(item["previews"]) < int(preview_limit):
                        item["previews"].append(self._preview_edge(row))

        errors: List[Dict[str, Any]] = []
        report: List[Dict[str, Any]] = []
        staged: List[Tuple[Dict[str, Any], Dict[str, Any]]] = []
        edge_update_owners: Dict[Tuple[str, str, str, str], Tuple[int, str]] = {}

        for index, item in enumerate(prepared):
            req = item["request"]
            selector = item["selector"]
            updates = item["updates"]
            count = int(item["matched_count"])
            modify_all = bool(req.get("modify_all_matches"))
            auto_narrowed = False
            status = "ready"

            if count == 0:
                status = "error_no_matching_edge"
                errors.append({
                    "row_number": req.get("row_number"),
                    "source": req.get("source"),
                    "target": req.get("target"),
                    "resolved_source_ids": selector.get("source_ids"),
                    "resolved_target_ids": selector.get("target_ids"),
                    "error": "No existing edge matched",
                })
            elif count == 1:
                match = item["previews"][0]
                selector = {
                    "source_ids": [match["from"]],
                    "target_ids": [match["to"]],
                    "label": _clean_text(match["label"]).upper(),
                    "relation": _clean_text(match["relation"]),
                    "include_reverse": False,
                }
                auto_narrowed = True
            elif not modify_all:
                status = "error_multiple_matching_edges"
                errors.append({
                    "row_number": req.get("row_number"),
                    "source": req.get("source"),
                    "target": req.get("target"),
                    "matched_edge_rows": count,
                    "error": "Multiple existing edges matched; use exact node IDs or set modify_all_matches=true",
                    "matching_edge_preview": item["previews"],
                })

            update_signature = json.dumps(updates, sort_keys=True, default=str)
            for edge_key in item["matched_keys"]:
                previous = edge_update_owners.get(edge_key)
                if previous is not None and previous[1] != update_signature:
                    status = "error_conflicting_duplicate_request"
                    errors.append({
                        "row_number": req.get("row_number"),
                        "edge": edge_key,
                        "error": f"Conflicting update with batch request index {previous[0] + 1}",
                    })
                else:
                    edge_update_owners[edge_key] = (index, update_signature)

            if status == "ready":
                staged.append((selector, updates))

            report.append({
                "row_number": req.get("row_number"),
                "gene": req.get("gene"),
                "disease": req.get("disease"),
                "source": req.get("source"),
                "target": req.get("target"),
                "resolved_source_ids": item["selector"].get("source_ids"),
                "resolved_target_ids": item["selector"].get("target_ids"),
                "label": req.get("label"),
                "relation": req.get("relation"),
                "new_evidence_score": req.get("set_evidence_score"),
                "matched_edge_rows": count,
                "auto_narrowed_to_unique_edge": auto_narrowed,
                "modify_all_matches": modify_all,
                "status": status,
                "matching_edge_preview": item["previews"],
            })

        if errors:
            raise ValueError(
                "Batch preflight failed; no modifications were staged. Details: "
                + json.dumps(errors, ensure_ascii=False, indent=2, default=str)
            )

        self.pending_modifications.extend(staged)
        return report

    @staticmethod
    def _edge_matches(row: Mapping[str, Any], selector: Mapping[str, Any]) -> bool:
        a = _clean_text(row.get("from"))
        b = _clean_text(row.get("to"))

        src_values = selector.get("source_ids")
        dst_values = selector.get("target_ids")
        # Backward compatibility with selectors staged by older code.
        if src_values is None and selector.get("source_id") is not None:
            src_values = [selector.get("source_id")]
        if dst_values is None and selector.get("target_id") is not None:
            dst_values = [selector.get("target_id")]
        src_ids = set(src_values) if src_values is not None else None
        dst_ids = set(dst_values) if dst_values is not None else None

        direct = (src_ids is None or a in src_ids) and (dst_ids is None or b in dst_ids)
        reverse = bool(selector.get("include_reverse")) and \
            (src_ids is None or b in src_ids) and (dst_ids is None or a in dst_ids)
        if not (direct or reverse):
            return False
        label = selector.get("label")
        relation = selector.get("relation")
        if label and _clean_text(row.get("label")).upper() != label:
            return False
        if relation and _clean_text(row.get("relation")) != relation:
            return False
        return True

    @staticmethod
    def _apply_updates(row: Dict[str, Any], updates: Mapping[str, Any]) -> Dict[str, Any]:
        row = dict(row)
        if updates.get("new_source_id") is not None:
            row["from"] = updates["new_source_id"]
        if updates.get("new_target_id") is not None:
            row["to"] = updates["new_target_id"]
        if updates.get("new_label") is not None:
            row["label"] = updates["new_label"]
        if updates.get("new_relation") is not None:
            row["relation"] = updates["new_relation"]
        if updates.get("new_undirected") is not None:
            row["undirected"] = bool(updates["new_undirected"])

        new_props = dict(updates.get("set_properties") or {})
        if new_props:
            props = {} if updates.get("replace_properties") else _as_dict(row.get("properties"))
            props.update(new_props)
            row["properties"] = props
        return row

    def _coerce_properties_for_schema(self, row: Dict[str, Any]) -> Dict[str, Any]:
        """Adapt a Python properties dict to the original Arrow properties field type."""
        pa, _, _ = _require_pyarrow()
        field = self.edge_ds.schema.field("properties")
        value = row.get("properties")
        props = _as_dict(value)
        if pa.types.is_string(field.type) or pa.types.is_large_string(field.type):
            row["properties"] = json.dumps(props, ensure_ascii=False, separators=(",", ":"))
        elif pa.types.is_binary(field.type) or pa.types.is_large_binary(field.type):
            row["properties"] = json.dumps(props, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
        else:
            # Struct/map schemas accept a dict; unknown keys are rejected by Arrow,
            # so trim to known struct keys when applicable.
            if pa.types.is_struct(field.type):
                allowed = {f.name for f in field.type}
                unknown = sorted(set(props) - allowed)
                if unknown:
                    raise ValueError(
                        f"properties contains keys absent from original Parquet schema: {unknown}. "
                        f"Allowed keys include: {sorted(allowed)}"
                    )
                row["properties"] = props
            else:
                row["properties"] = props
        return row

    def save(
        self,
        out_dir: str,
        overwrite: bool = False,
        compression: str = "zstd",
    ) -> Dict[str, Any]:
        """Save edited nodes.parquet and edges.parquet to a new directory.

        Edges are rewritten batch-by-batch, so the full edge table is not loaded
        into memory. Original Arrow schema is preserved.
        """
        pa, _, pq = _require_pyarrow()
        out = Path(out_dir)
        if out.exists() and any(out.iterdir()):
            if not overwrite:
                raise FileExistsError(f"Output directory is not empty: {out}. Use --overwrite.")
            shutil.rmtree(out)
        out.mkdir(parents=True, exist_ok=True)

        out_nodes = out / "nodes.parquet"
        out_edges = out / "edges.parquet"
        _copy_parquet_source(self.nodes_path, str(out_nodes), overwrite=True)

        schema = self.edge_ds.schema
        modified_count = 0
        original_count = 0
        written_count = 0

        # Write to a temporary file, then atomically replace the final edge file.
        fd, tmp_name = tempfile.mkstemp(prefix="edges_edited_", suffix=".parquet", dir=str(out))
        os.close(fd)
        writer = None
        try:
            writer = pq.ParquetWriter(tmp_name, schema=schema, compression=compression)
            for batch in self.edge_ds.scanner(batch_size=self.batch_size).to_batches():
                rows = batch.to_pylist()
                original_count += len(rows)
                out_rows: List[Dict[str, Any]] = []
                for row in rows:
                    changed = False
                    for selector, updates in self.pending_modifications:
                        if self._edge_matches(row, selector):
                            row = self._apply_updates(row, updates)
                            changed = True
                    if changed:
                        modified_count += 1
                    out_rows.append(self._coerce_properties_for_schema(dict(row)))
                table = pa.Table.from_pylist(out_rows, schema=schema)
                writer.write_table(table)
                written_count += len(out_rows)

            if self.pending_additions:
                additions = [self._coerce_properties_for_schema(dict(x)) for x in self.pending_additions]
                add_table = pa.Table.from_pylist(additions, schema=schema)
                writer.write_table(add_table)
                written_count += len(additions)
        finally:
            if writer is not None:
                writer.close()

        os.replace(tmp_name, out_edges)
        return {
            "out_nodes": str(out_nodes),
            "out_edges": str(out_edges),
            "original_edges": original_count,
            "modified_edge_rows": modified_count,
            "added_edge_rows": len(self.pending_additions),
            "written_edges": written_count,
        }


def _print_rows(rows: Sequence[Mapping[str, Any]], fmt: str = "json") -> None:
    if fmt == "json":
        print(json.dumps(list(rows), ensure_ascii=False, indent=2, default=str))
        return
    # TSV output without requiring pandas.
    if not rows:
        return
    keys: List[str] = []
    seen: Set[str] = set()
    for row in rows:
        for k in row.keys():
            if k not in seen:
                seen.add(k)
                keys.append(k)
    print("\t".join(keys))
    for row in rows:
        vals = []
        for k in keys:
            v = row.get(k)
            if isinstance(v, (dict, list, tuple)):
                v = json.dumps(v, ensure_ascii=False, default=str)
            vals.append("" if v is None else str(v))
        print("\t".join(vals))


def _base_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Query, add, modify and save the Parquet knowledge graph.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    sub = p.add_subparsers(dest="command", required=True)

    def add_paths(sp):
        sp.add_argument("--nodes", default="datasets/nodes.parquet", help="nodes.parquet path")
        sp.add_argument("--edges", default="datasets/edges.parquet", help="edges.parquet path")
        sp.add_argument("--batch-size", type=int, default=65536)

    sp = sub.add_parser("info", help="Show Parquet paths and schemas")
    add_paths(sp)

    sp = sub.add_parser("query-node", help="Query nodes by ID/symbol/name/synonym")
    add_paths(sp)
    sp.add_argument("--term", default=None)
    sp.add_argument("--label", default=None, help="e.g. GEN or DIS")
    sp.add_argument("--exact", action="store_true")
    sp.add_argument("--limit", type=int, default=50)
    sp.add_argument("--format", choices=["json", "tsv"], default="json")

    sp = sub.add_parser("query-edge", help="Query edges")
    add_paths(sp)
    sp.add_argument("--source", default=None, help="Node ID, gene symbol, disease name or synonym")
    sp.add_argument("--target", default=None)
    sp.add_argument("--source-label", default=None, help="Optional endpoint node label, e.g. DIS")
    sp.add_argument("--target-label", default=None, help="Optional endpoint node label, e.g. GEN")
    sp.add_argument("--label", default=None, help="e.g. DIS-GEN or GEN-GEN")
    sp.add_argument("--relation", default=None, help="e.g. ASSOCIATED_WITH")
    sp.add_argument("--min-evidence-score", type=float, default=None)
    sp.add_argument("--include-reverse", action="store_true")
    sp.add_argument("--limit", type=int, default=100)
    sp.add_argument("--format", choices=["json", "tsv"], default="json")

    sp = sub.add_parser("add-edge", help="Add one specified relationship and save edited KG")
    add_paths(sp)
    sp.add_argument("--source", required=True)
    sp.add_argument("--target", required=True)
    sp.add_argument("--relation", required=True)
    sp.add_argument("--label", default=None, help="Auto-inferred from node labels when omitted")
    sp.add_argument("--undirected", type=_parse_bool, default=False)
    sp.add_argument("--evidence-score", type=float, default=None)
    sp.add_argument("--properties-json", type=_json_mapping, default={})
    sp.add_argument("--out-dir", required=True)
    sp.add_argument("--overwrite", action="store_true")

    sp = sub.add_parser("modify-edge", help="Modify specified relationship rows and save edited KG")
    add_paths(sp)
    sp.add_argument("--source", default=None)
    sp.add_argument("--target", default=None)
    sp.add_argument("--source-label", default=None, help="Optional source node label, e.g. DIS")
    sp.add_argument("--target-label", default=None, help="Optional target node label, e.g. GEN")
    sp.add_argument("--label", default=None)
    sp.add_argument("--relation", default=None)
    sp.add_argument("--include-reverse", action="store_true")
    sp.add_argument(
        "--modify-all-matches",
        action="store_true",
        help=(
            "Allow one ambiguous selector to modify every matching existing edge. "
            "Without this flag, exactly one edge must match."
        ),
    )
    sp.add_argument("--new-source", default=None)
    sp.add_argument("--new-target", default=None)
    sp.add_argument("--new-label", default=None)
    sp.add_argument("--new-relation", default=None)
    sp.add_argument("--new-undirected", type=_parse_bool, default=None)
    sp.add_argument("--set-evidence-score", type=float, default=None)
    sp.add_argument("--set-properties-json", type=_json_mapping, default={})
    sp.add_argument("--replace-properties", action="store_true")
    sp.add_argument("--out-dir", required=True)
    sp.add_argument("--overwrite", action="store_true")

    sp = sub.add_parser(
        "batch-modify-edge",
        help="Modify many relationship evidence scores from one CSV/TSV and save once",
    )
    add_paths(sp)
    sp.add_argument(
        "--input",
        required=True,
        help="CSV/TSV with gene,disease,evidence_score or source,target,evidence_score",
    )
    sp.add_argument(
        "--mode",
        choices=["auto", "gene-disease", "source-target"],
        default="auto",
        help="Interpretation of batch endpoint columns",
    )
    sp.add_argument("--delimiter", default="auto", help="auto, csv, tsv, comma, tab, or semicolon")
    sp.add_argument("--default-label", default="DIS-GEN")
    sp.add_argument("--default-relation", default="ASSOCIATED_WITH")
    sp.set_defaults(include_reverse=True)
    sp.add_argument("--include-reverse", dest="include_reverse", action="store_true")
    sp.add_argument("--no-include-reverse", dest="include_reverse", action="store_false")
    sp.add_argument(
        "--modify-all-matches",
        action="store_true",
        help="Default for rows lacking a modify_all_matches column",
    )
    sp.set_defaults(prefer_primary_names=True)
    sp.add_argument(
        "--prefer-primary-names",
        dest="prefer_primary_names",
        action="store_true",
        help="Prefer exact IDs/names over synonym-only matches (default)",
    )
    sp.add_argument(
        "--allow-synonym-matches",
        dest="prefer_primary_names",
        action="store_false",
        help="Allow synonym-only node matches even when exact primary names exist",
    )
    sp.add_argument("--out-dir", required=True)
    sp.add_argument("--report-file", default=None, help="Default: <out-dir>/Batch_Modify_Report.csv")
    sp.add_argument("--dry-run", action="store_true", help="Validate and report without writing Parquet")
    sp.add_argument("--overwrite", action="store_true")

    return p


def main(argv: Optional[Sequence[str]] = None) -> int:
    print(f"Script version: {SCRIPT_VERSION}", file=sys.stderr)
    parser = _base_parser()
    args = parser.parse_args(argv)
    kg = ParquetKGEditor(args.nodes, args.edges, batch_size=args.batch_size)

    if args.command == "info":
        print(json.dumps(kg.info(), ensure_ascii=False, indent=2))
        return 0

    if args.command == "query-node":
        rows = kg.query_nodes(args.term, args.label, exact=args.exact, limit=args.limit)
        _print_rows(rows, args.format)
        return 0

    if args.command == "query-edge":
        rows = kg.query_edges(
            source=args.source,
            target=args.target,
            source_label=args.source_label,
            target_label=args.target_label,
            label=args.label,
            relation=args.relation,
            min_evidence_score=args.min_evidence_score,
            include_reverse=args.include_reverse,
            limit=args.limit,
        )
        _print_rows(rows, args.format)
        return 0

    if args.command == "add-edge":
        staged = kg.stage_add_edge(
            source=args.source,
            target=args.target,
            relation=args.relation,
            label=args.label,
            undirected=args.undirected,
            evidence_score=args.evidence_score,
            properties=args.properties_json,
        )
        result = kg.save(args.out_dir, overwrite=args.overwrite)
        print(json.dumps({"staged_addition": staged, "save_result": result}, ensure_ascii=False, indent=2, default=str))
        return 0

    if args.command == "modify-edge":
        staged = kg.stage_modify_edges(
            source=args.source,
            target=args.target,
            source_label=args.source_label,
            target_label=args.target_label,
            label=args.label,
            relation=args.relation,
            include_reverse=args.include_reverse,
            new_source=args.new_source,
            new_target=args.new_target,
            new_label=args.new_label,
            new_relation=args.new_relation,
            new_undirected=args.new_undirected,
            set_evidence_score=args.set_evidence_score,
            set_properties=args.set_properties_json,
            replace_properties=args.replace_properties,
            modify_all_matches=args.modify_all_matches,
        )
        result = kg.save(args.out_dir, overwrite=args.overwrite)
        print(json.dumps({"staged_modification": staged, "save_result": result}, ensure_ascii=False, indent=2, default=str))
        return 0

    if args.command == "batch-modify-edge":
        requests = _load_batch_modify_requests(
            path=args.input,
            mode=args.mode,
            delimiter=args.delimiter,
            default_label=args.default_label,
            default_relation=args.default_relation,
            default_include_reverse=args.include_reverse,
            default_modify_all_matches=args.modify_all_matches,
        )
        report = kg.stage_batch_modify_edges(
            requests,
            prefer_primary_names=args.prefer_primary_names,
        )
        if args.report_file:
            report_file = args.report_file
        elif args.dry_run:
            input_path = Path(args.input)
            report_file = str(
                input_path.with_name(input_path.stem + "_Batch_Modify_DryRun_Report.csv")
            )
        else:
            report_file = str(Path(args.out_dir) / "Batch_Modify_Report.csv")
        if args.dry_run:
            _write_batch_report(report_file, report)
            print(json.dumps({
                "dry_run": True,
                "request_rows": len(requests),
                "staged_modifications": len(report),
                "report_file": report_file,
                "report": report,
            }, ensure_ascii=False, indent=2, default=str))
            return 0
        result = kg.save(args.out_dir, overwrite=args.overwrite)
        _write_batch_report(report_file, report)
        print(json.dumps({
            "request_rows": len(requests),
            "batch_report": report_file,
            "staged_modifications": report,
            "save_result": result,
        }, ensure_ascii=False, indent=2, default=str))
        return 0

    parser.error(f"Unknown command: {args.command}")
    return 2


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (FileNotFoundError, FileExistsError, KeyError, ValueError, ImportError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        raise SystemExit(1)
