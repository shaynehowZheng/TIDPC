"""Extract the disease/gene subgraph without expanding all JSON properties in memory.

Run python scripts/extract_analysis_kg.py from the repository root.
Requires pyarrow. Original Parquet files remain read-only.
"""
from __future__ import annotations
import argparse
from collections import Counter
import hashlib
import json
import os
from pathlib import Path
import uuid
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def count_pairs(batch):
    return Counter(zip(batch.column("label").to_pylist(),
                       batch.column("relation").to_pylist()))


def edge_mask(batch, genes, diseases):
    fg = pc.is_in(batch.column("from"), value_set=genes)
    tg = pc.is_in(batch.column("to"), value_set=genes)
    fd = pc.is_in(batch.column("from"), value_set=diseases)
    td = pc.is_in(batch.column("to"), value_set=diseases)
    return pc.fill_null(pc.or_(pc.and_(fg, tg),
                              pc.or_(pc.and_(fd, tg), pc.and_(fg, td))), False)


def extract(nodes_input, edges_input, output_dir, batch_size=32768):
    nodes_input, edges_input = Path(nodes_input).resolve(), Path(edges_input).resolve()
    output_dir = Path(output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    outputs = [output_dir / "nodes.parquet", output_dir / "edges.parquet"]
    report_path = output_dir / "analysis_kg_extraction.json"
    if batch_size < 1:
        raise ValueError("batch_size must be positive")
    for path in [*outputs, report_path]:
        if path.exists():
            raise FileExistsError(f"Refusing to overwrite {path}")
    if nodes_input in outputs or edges_input in outputs:
        raise ValueError("Outputs must differ from inputs")
    nodes = pq.ParquetFile(nodes_input)
    edges = pq.ParquetFile(edges_input)
    if not {"id", "label", "properties"} <= set(nodes.schema_arrow.names):
        raise ValueError("Unexpected node schema")
    if not {"from", "to", "label", "relation", "properties"} <= set(edges.schema_arrow.names):
        raise ValueError("Unexpected edge schema")
    token = uuid.uuid4().hex
    temporary = [p.with_name(p.name + "." + token + ".partial") for p in outputs]
    node_counts, edge_counts = Counter(), Counter()
    ids = {"DIS": set(), "GEN": set()}
    published = []
    try:
        with pq.ParquetWriter(temporary[0], nodes.schema_arrow, compression="zstd") as writer:
            for batch in nodes.iter_batches(batch_size=batch_size):
                mask = pc.is_in(batch.column("label"), value_set=pa.array(["DIS", "GEN"], type=batch.column("label").type))
                selected = batch.filter(mask)
                if not selected.num_rows:
                    continue
                for key, label in zip(selected.column("id").to_pylist(), selected.column("label").to_pylist()):
                    if key is None or not key or key in ids["DIS"] or key in ids["GEN"]:
                        raise ValueError(f"Empty or duplicate retained node ID: {key!r}")
                    ids[label].add(key)
                    node_counts[label] += 1
                writer.write_batch(selected)
        print(f"Retained nodes: {dict(node_counts)}", flush=True)
        genes = pa.array(sorted(ids["GEN"]), type=nodes.schema_arrow.field("id").type)
        diseases = pa.array(sorted(ids["DIS"]), type=nodes.schema_arrow.field("id").type)
        scanned = 0
        with pq.ParquetWriter(temporary[1], edges.schema_arrow, compression="zstd") as writer:
            for batch in edges.iter_batches(batch_size=batch_size):
                mask = edge_mask(batch, genes, diseases)
                requested_label = pc.is_in(batch.column("label"), value_set=pa.array(
                    ["DIS-GEN", "GEN-DIS", "GEN-GEN"], type=batch.column("label").type))
                if pc.any(pc.and_(requested_label, pc.invert(mask))).as_py():
                    raise ValueError("A requested relation has missing or inconsistent node endpoints")
                selected = batch.filter(mask)
                if selected.num_rows:
                    writer.write_batch(selected)
                    edge_counts.update(count_pairs(selected))
                previous = scanned // 2_000_000
                scanned += batch.num_rows
                if scanned // 2_000_000 != previous:
                    print(f"Scanned {scanned:,}/{edges.metadata.num_rows:,} edges", flush=True)
        # Reopen outputs to verify schema, row counts and referential integrity.
        written_nodes, written_edges = (pq.ParquetFile(p) for p in temporary)
        assert written_nodes.schema_arrow.equals(nodes.schema_arrow, check_metadata=True)
        assert written_edges.schema_arrow.equals(edges.schema_arrow, check_metadata=True)
        assert written_nodes.metadata.num_rows == sum(node_counts.values())
        assert written_edges.metadata.num_rows == sum(edge_counts.values())
        validated_counts = Counter()
        for batch in written_edges.iter_batches(batch_size=batch_size, columns=["from", "to", "label", "relation"]):
            if not pc.all(edge_mask(batch, genes, diseases)).as_py():
                raise ValueError("Invalid endpoint in extracted graph")
            validated_counts.update(count_pairs(batch))
        assert validated_counts == edge_counts
        report = {
            "status": "validated",
            "selection": "DIS and GEN nodes; DIS-GEN in either direction and GEN-GEN edges by endpoint type",
            "properties": "All columns, property strings, scores, IDs, directions and row order retained without transformation or deduplication",
            "inputs": {
                "nodes": {"path": str(nodes_input), "rows": nodes.metadata.num_rows,
                          "bytes": nodes_input.stat().st_size, "sha256": digest(nodes_input)},
                "edges": {"path": str(edges_input), "rows": edges.metadata.num_rows,
                          "bytes": edges_input.stat().st_size, "sha256": digest(edges_input)},
            },
            "node_counts": dict(node_counts),
            "edge_counts": [{"label": k[0], "relation": k[1], "rows": v} for k, v in sorted(edge_counts.items())],
            "outputs": {
                name: {"path": str(target), "rows": file.metadata.num_rows,
                       "bytes": temp.stat().st_size, "sha256": digest(temp)}
                for name, target, temp, file in zip(["nodes", "edges"], outputs, temporary, [written_nodes, written_edges])
            },
        }
        # Publish via hard links on the same filesystem, failing if the destination already exists.
        nodes.close()
        edges.close()
        written_nodes.close()
        written_edges.close()
        for temp, target in zip(temporary, outputs):
            os.link(temp, target)
            published.append(target)
        with report_path.open("x", encoding="utf-8") as stream:
            json.dump(report, stream, ensure_ascii=False, indent=2)
            stream.write("\n")
        print(json.dumps({"nodes": sum(node_counts.values()), "edges": sum(edge_counts.values()),
                          "report": str(report_path)}), flush=True)
        return report
    except Exception:
        for path in published:
            path.unlink(missing_ok=True)
        raise
    finally:
        nodes.close()
        edges.close()
        for path in temporary:
            path.unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--nodes-input", default="datasets/nodes_origin.parquet")
    parser.add_argument("--edges-input", default="datasets/edges_origin.parquet")
    parser.add_argument("--output-dir", default="datasets")
    parser.add_argument("--batch-size", type=int, default=32768)
    args = parser.parse_args()
    extract(args.nodes_input, args.edges_input, args.output_dir, args.batch_size)


if __name__ == "__main__":
    main()
