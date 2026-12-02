"""Explicit KG contexts; no per-request mutable global scientific state."""
from dataclasses import dataclass
from collections.abc import Mapping
from pathlib import Path
import hashlib
import json
from .graph import build_compact_kg


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


@dataclass
class Resources:
    graph: object
    node_index: dict
    priors: Mapping
    diseases: list
    version: dict

    @classmethod
    def from_graph(cls, graph, priors, diseases=None):
        compact = build_compact_kg(graph)
        return cls(compact, compact.ensure_index(), priors, sorted(diseases or priors), {'fixture': True})


def load_resources(nodes, edges, ppi_default_weight=0.01, *, disease=None):
    from .streaming_resources import stream_graph
    version = {'nodes_sha256': sha256(nodes), 'edges_sha256': sha256(edges),
               'ppi_default_weight': ppi_default_weight}
    compact, priors, diseases = stream_graph(nodes, edges, ppi_default_weight, disease=disease)
    return Resources(compact, compact.ensure_index(), priors, diseases, version)


def write_disease_catalog(nodes, output):
    """Catalog uses native node IDs; aliases never silently select another ID."""
    from .kg import _node_record
    import pyarrow.parquet as pq
    rows = []
    with pq.ParquetFile(nodes) as source:
        for batch in source.iter_batches(batch_size=2048,columns=['id','label','properties']):
            for raw in batch.to_pylist():
                record = _node_record(raw)
                if record['type'] == 'disease':
                    rows.append({'id': str(raw['id']), 'name': record['display'], 'aliases': list(record['aliases'])})
    Path(output).parent.mkdir(parents=True, exist_ok=True)
    Path(output).write_text(json.dumps({'nodes_sha256': sha256(nodes), 'diseases': rows}, ensure_ascii=False), encoding='utf-8')
    return len(rows)

