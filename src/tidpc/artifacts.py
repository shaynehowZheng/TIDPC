from dataclasses import asdict
from pathlib import Path
import importlib.metadata
import json
import csv
import io
import platform
import pandas as pd
from .resources import sha256


def write_json(path, payload):
    Path(path).write_text(json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False, default=str) + '\n', encoding='utf-8')


def export_result(result, output):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    result.candidates.to_csv(output / 'candidates.csv', index=False)
    edges = pd.DataFrame(result.graph.edge_records)
    if not edges.empty:
        edges = edges.loc[edges['source'].astype(str) != edges['target'].astype(str)]
    edges.to_csv(output / 'edges.csv', index=False)
    pd.DataFrame({'node': result.graph.node_names, 'role': result.graph.node_roles}).to_csv(output / 'nodes.csv', index=False)
    write_json(output / 'diagnostics.json', result.diagnostics)
    write_json(output / 'config.json', result.config)
    files = {p.name: {'sha256': sha256(p), 'bytes': p.stat().st_size} for p in output.iterdir() if p.is_file()}
    write_json(output / 'manifest.json', {'schema': 1, 'core': '0.1.0', 'python': platform.python_version(),
               'versions': {p: importlib.metadata.version(p) for p in ['numpy', 'pandas', 'scipy', 'networkx', 'pyarrow']},
               'files': files, 'resources': result.diagnostics['resource_version']})
    return output

def public_edge_csv(path):
    """Remove self connections from legacy exports, preserving other cell values."""
    original = Path(path).read_bytes()
    rows = list(csv.reader(io.StringIO(original.decode('utf-8-sig'))))
    if not rows or 'source' not in rows[0] or 'target' not in rows[0]:
        return original
    source, target = rows[0].index('source'), rows[0].index('target')
    kept = [row for row in rows[1:] if not row or row[source] != row[target]]
    if len(kept) == len(rows) - 1:
        return original
    stream = io.StringIO(newline='')
    writer = csv.writer(stream, lineterminator='\n')
    writer.writerow(rows[0])
    writer.writerows(kept)
    return stream.getvalue().encode('utf-8')
