"""Query native KG connections by disease name, alias, or ID.

Requires pyarrow. Inputs are read-only; scans use bounded batches.
"""
from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path

import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

SYNONYMS = ("exact_synonyms", "related_synonyms", "narrow_synonyms",
            "broad_synonyms", "concept_names", "snomed_full_names", "obsolete_terms")


def text(value):
    return "" if value is None else str(value).strip()


def strings(value):
    if isinstance(value, str):
        yield value
    elif isinstance(value, (list, tuple)):
        for item in value:
            yield from strings(item)


def node_record(row):
    props = row.get("properties") or {}
    if isinstance(props, str):
        props = json.loads(props)
    if not isinstance(props, dict):
        props = {}
    identifier = text(row["id"])
    name = text(props.get("name")) or text(props.get("symbol")) or identifier
    aliases = [identifier, name, text(props.get("code")), text(props.get("umls_cui"))]
    for key in SYNONYMS:
        aliases.extend(strings(props.get(key)))
    return {"id": identifier, "name": name, "type": text(row["label"])}, aliases


def node_batches(path, batch_size):
    with pq.ParquetFile(path) as source:
        yield from source.iter_batches(batch_size=batch_size, columns=["id", "label", "properties"])


def query_connections(edges_path, disease, nodes_path=None, batch_size=8192):
    edges_path = Path(edges_path)
    nodes_path = Path(nodes_path) if nodes_path else edges_path.with_name("nodes.parquet")
    if batch_size < 1:
        raise ValueError("Batch size must be positive.")
    if not nodes_path.is_file():
        raise ValueError(f"Node file not found: {nodes_path}. Supply --nodes to resolve disease names.")
    query = text(disease).casefold()
    if not query:
        raise ValueError("Disease name or ID must not be empty.")
    matches = {}
    exact_ids = {}
    for batch in node_batches(nodes_path, batch_size):
        for row in batch.to_pylist():
            if text(row["label"]).casefold() not in {"dis", "disease"}:
                continue
            record, aliases = node_record(row)
            if query == record["id"].casefold():
                exact_ids[record["id"]] = record
            if query in {text(alias).casefold() for alias in aliases}:
                matches[record["id"]] = record
    matches = exact_ids or matches
    if not matches:
        raise ValueError(f"No disease matches {disease!r}. Use an exact name, alias, or ID.")
    if len(matches) != 1:
        options = "; ".join(f"{r['id']} ({r['name']})" for r in matches.values())
        raise ValueError(f"Ambiguous disease name. Retry with one ID: {options}")
    selected = next(iter(matches.values()))
    identifier = selected["id"]
    peers = {}
    relation_counts = Counter()
    total = self_loops = 0
    with pq.ParquetFile(edges_path) as source:
        available = set(source.schema_arrow.names)
        if not {"from", "to"} <= available:
            raise ValueError("Edges must contain 'from' and 'to' columns.")
        columns = [c for c in ["from", "to", "label", "relation", "undirected"] if c in available]
        for batch in source.iter_batches(batch_size=batch_size, columns=columns):
            origin = pc.utf8_trim_whitespace(batch.column("from"))
            target = pc.utf8_trim_whitespace(batch.column("to"))
            mask = pc.fill_null(pc.or_(pc.equal(origin, identifier), pc.equal(target, identifier)), False)
            for row in batch.filter(mask).to_pylist():
                a, b = text(row["from"]), text(row["to"])
                total += 1
                relation = (text(row.get("label")), text(row.get("relation")))
                relation_counts[relation] += 1
                if a == b == identifier:
                    self_loops += 1
                    continue
                peer = b if a == identifier else a
                entry = peers.setdefault(peer, {"edge_count": 0, "incoming": 0, "outgoing": 0,
                                               "undirected": 0, "relations": Counter()})
                entry["edge_count"] += 1
                direction = "undirected" if row.get("undirected") is True else ("outgoing" if a == identifier else "incoming")
                entry[direction] += 1
                entry["relations"][relation] += 1
    metadata = {}
    if peers:
        wanted = pa.array(list(peers), type=pa.large_string())
        for batch in node_batches(nodes_path, batch_size):
            mask = pc.is_in(pc.utf8_trim_whitespace(batch.column("id")), value_set=wanted)
            for row in batch.filter(mask).to_pylist():
                record, _ = node_record(row)
                metadata[record["id"]] = record
    def counts(counter):
        return [{"label": key[0], "relation": key[1], "count": count}
                for key, count in sorted(counter.items())]
    neighbors = []
    for identifier, entry in sorted(peers.items()):
        neighbors.append({**metadata.get(identifier, {"id": identifier, "name": None, "type": None}),
                          **entry, "relations": counts(entry["relations"])})
    return {"disease": selected, "edges_file": str(edges_path.resolve()),
            "nodes_file": str(nodes_path.resolve()), "total_edge_rows": total,
            "unique_neighbor_count": len(peers), "self_loop_rows": self_loops,
            "relation_counts": counts(relation_counts), "neighbors": neighbors}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("edges", type=Path, help="Path to edges.parquet")
    parser.add_argument("disease", help="Exact disease name, alias, or ID (quote names containing spaces)")
    parser.add_argument("--nodes", type=Path, help="Default: nodes.parquet beside the edge file")
    parser.add_argument("--output", type=Path, help="Optional new JSON report; existing files are never overwritten")
    parser.add_argument("--batch-size", type=int, default=8192)
    args = parser.parse_args()
    try:
        report = query_connections(args.edges, args.disease, args.nodes, args.batch_size)
        body = json.dumps(report, ensure_ascii=False, indent=2)
        if args.output:
            with args.output.open("x", encoding="utf-8") as stream:
                stream.write(body + "\n")
        print(body)
    except (ValueError, OSError, KeyError, pa.ArrowException) as exc:
        parser.exit(1, f"Error: {exc}\n")


if __name__ == "__main__":
    main()
