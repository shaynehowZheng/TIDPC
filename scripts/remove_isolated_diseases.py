"""Remove disease nodes without direct Gene edges; preserve backups and an audit report."""
from __future__ import annotations
import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import shutil
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq


def digest(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def inspect(nodes, edges):
    genes, diseases = set(), set()
    with pq.ParquetFile(nodes) as source:
        for batch in source.iter_batches(batch_size=8192, columns=["id", "label"]):
            for row in batch.to_pylist():
                identifier = str(row["id"]).strip()
                if row["label"] == "GEN":
                    genes.add(identifier)
                elif row["label"] == "DIS":
                    diseases.add(identifier)
    gene_ids = pa.array(sorted(genes), type=pa.large_string())
    disease_ids = pa.array(sorted(diseases), type=pa.large_string())
    connected = set()
    with pq.ParquetFile(edges) as source:
        for batch in source.iter_batches(batch_size=65536, columns=["from", "to"]):
            a, b = (pc.utf8_trim_whitespace(batch.column(c)) for c in ["from", "to"])
            forward = pc.fill_null(pc.and_(pc.is_in(a, value_set=disease_ids), pc.is_in(b, value_set=gene_ids)), False)
            reverse = pc.fill_null(pc.and_(pc.is_in(b, value_set=disease_ids), pc.is_in(a, value_set=gene_ids)), False)
            connected.update(a.filter(forward).to_pylist())
            connected.update(b.filter(reverse).to_pylist())
    return diseases, diseases - connected


def filtered_copy(source_path, destination, removed, is_nodes):
    removed_ids = pa.array(sorted(removed), type=pa.large_string())
    dropped = 0
    with pq.ParquetFile(source_path) as source:
        with pq.ParquetWriter(destination, source.schema_arrow, compression="snappy") as writer:
            for batch in source.iter_batches(batch_size=8192):
                if is_nodes:
                    mask = pc.is_in(pc.utf8_trim_whitespace(batch.column("id")), value_set=removed_ids)
                else:
                    mask = pc.or_(*[pc.is_in(pc.utf8_trim_whitespace(batch.column(c)), value_set=removed_ids)
                                    for c in ["from", "to"]])
                mask = pc.fill_null(mask, False)
                dropped += pc.sum(pc.cast(mask, pa.int64())).as_py() or 0
                writer.write_batch(batch.filter(pc.invert(mask)))
    return dropped


def clean(nodes, edges, apply=False):
    nodes, edges = Path(nodes).resolve(), Path(edges).resolve()
    diseases, removed = inspect(nodes, edges)
    report = {"disease_nodes_before": len(diseases), "removed_disease_count": len(removed),
              "disease_nodes_after": len(diseases - removed), "removed_ids": sorted(removed),
              "criterion": "No direct edge to any GEN node, in either direction; independent of edge weight."}
    if not apply or not removed:
        return report
    backup = nodes.parent / ("isolated_disease_backup_" + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ"))
    backup.mkdir()
    originals = {"nodes": nodes, "edges": edges}
    report["backup_directory"] = str(backup)
    report["before_sha256"] = {}
    for key, path in originals.items():
        copy = backup / (key + ".parquet")
        shutil.copy2(path, copy)
        report["before_sha256"][key] = digest(path)
        if digest(copy) != report["before_sha256"][key]:
            raise RuntimeError("Backup integrity check failed.")
    node_temp, edge_temp = backup / "nodes.cleaned.parquet", backup / "edges.cleaned.parquet"
    report["removed_node_rows"] = filtered_copy(nodes, node_temp, removed, True)
    report["removed_edge_rows"] = filtered_copy(edges, edge_temp, removed, False)
    remaining, isolated = inspect(node_temp, edge_temp)
    if isolated or remaining != diseases - removed:
        raise RuntimeError("Cleaned graph validation failed; originals were not replaced.")
    os.replace(node_temp, nodes)
    # Preserve the original edge bytes when no relationship rows were removed.
    if report["removed_edge_rows"]:
        os.replace(edge_temp, edges)
    else:
        edge_temp.unlink()
    report["after_sha256"] = {key: digest(path) for key, path in originals.items()}
    (backup / "report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--nodes", type=Path, default=Path("datasets/nodes.parquet"))
    parser.add_argument("--edges", type=Path, default=Path("datasets/edges.parquet"))
    parser.add_argument("--apply", action="store_true", help="Back up and replace the input graph; otherwise inspect only")
    args = parser.parse_args()
    report = clean(args.nodes, args.edges, args.apply)
    print(json.dumps({k: v for k, v in report.items() if k != "removed_ids"}, indent=2))


if __name__ == "__main__":
    main()
