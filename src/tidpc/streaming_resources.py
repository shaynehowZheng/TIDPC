"""Bounded Parquet loading; disease aliases share canonical score dictionaries."""
from collections.abc import Mapping
from functools import lru_cache
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
import networkx as nx
from .kg import (_node_record, _as_dict, _ppi_score_from_properties,
                 _positive_float, normalize_gene_key, normalize_disease_key)
from .graph import build_compact_kg
from .resources_legacy import prepare_weighted_kg_edges


class DiseasePriors(Mapping):
    """Merge alias collisions by maximum, exactly as the publication loader does."""
    def __init__(self, canonical, aliases):
        self.canonical = canonical
        self.aliases = aliases
        self._lookup = lru_cache(maxsize=8)(self._merge)

    def _merge(self, key):
        ids = self.aliases[key]
        if len(ids) == 1:
            return self.canonical[ids[0]]
        merged = {}
        for node_id in ids:
            for gene, score in self.canonical[node_id].items():
                merged[gene] = max(score, merged.get(gene, 0.0))
        return merged

    def __getitem__(self, key):
        return self._lookup(key)

    def __contains__(self, key):
        return key in self.aliases

    def __iter__(self):
        return iter(self.aliases)

    def __len__(self):
        return len(self.aliases)


def stream_graph(nodes_path, edges_path, ppi_default_weight, disease=None, batch_size=8192):
    requested = None if disease is None else {
        normalize_disease_key(d) for d in ([disease] if isinstance(disease, str) else disease)}
    genes, disease_nodes = {}, {}
    with pq.ParquetFile(nodes_path) as source:
        for batch in source.iter_batches(batch_size=min(batch_size,2048), columns=['id','label','properties']):
            for row in batch.to_pylist():
                node = _node_record(row)
                if not node['id']:
                    continue
                if node['type'] == 'protein':
                    genes[node['id']] = (node['display'], normalize_gene_key(node['display']))
                elif node['type'] == 'disease':
                    keys = {normalize_disease_key(a) for a in node['aliases']}
                    keys.add(normalize_disease_key(node['display']))
                    keys.discard('')
                    if requested is None or keys & requested:
                        disease_nodes[node['id']] = (node['display'], keys)
    gene_ids = pa.array(list(genes), type=pa.large_string())
    disease_ids = pa.array(list(disease_nodes), type=pa.large_string())
    ppi_rows, canonical = [], {}
    with pq.ParquetFile(edges_path) as source:
        for batch in source.iter_batches(batch_size=batch_size, columns=['from','to','properties']):
            # Filter Arrow arrays before creating Python objects or parsing property JSON.
            origin = pc.utf8_trim_whitespace(batch.column('from'))
            target = pc.utf8_trim_whitespace(batch.column('to'))
            fg, tg = pc.is_in(origin,value_set=gene_ids), pc.is_in(target,value_set=gene_ids)
            fd, td = pc.is_in(origin,value_set=disease_ids), pc.is_in(target,value_set=disease_ids)
            mask = pc.fill_null(pc.or_(pc.and_(fg,tg),pc.or_(pc.and_(fd,tg),pc.and_(fg,td))),False)
            for row in batch.filter(mask).to_pylist():
                a,b = row['from'].strip(),row['to'].strip()
                if a in genes and b in genes:
                    x,y = sorted((genes[a][0],genes[b][0]))
                    score = _ppi_score_from_properties(_as_dict(row['properties']))
                    ppi_rows.append((x,y,'protein_protein',np.nan if score is None else score))
                else:
                    d,g = (a,b) if a in disease_nodes else (b,a)
                    gene = genes[g][1]
                    score = _positive_float(_as_dict(row['properties']).get('evidence_score'))
                    if score is None or not gene or not disease_nodes[d][0]:
                        continue
                    scores = canonical.setdefault(d,{})
                    scores[gene] = max(score,scores.get(gene,0.0))
    # Keep original PPI sorting, deduplication and weighting, only for approximately 328k PPI rows.
    frame = pd.DataFrame(ppi_rows,columns=['x_name','y_name','relation','score'])
    del ppi_rows
    frame['_score_sort'] = pd.to_numeric(frame['score'],errors='coerce').fillna(-np.inf)
    frame = frame.sort_values('_score_sort',ascending=False).drop_duplicates(
        subset=['x_name','y_name','relation'],keep='first').drop(columns=['_score_sort'])
    weighted = prepare_weighted_kg_edges(frame,ppi_default_weight,min_edge_weight=.01)
    graph = nx.from_pandas_edgelist(weighted,'x_name','y_name',edge_attr=['relation','score','distance'])
    graph.add_nodes_from(sorted({value[0] for value in genes.values() if value[0]}))
    compact = build_compact_kg(graph)
    aliases = {}
    for node_id in canonical:
        for key in disease_nodes[node_id][1]:
            aliases.setdefault(key,[]).append(node_id)
    priors = DiseasePriors(canonical,aliases)
    names = sorted({disease_nodes[node_id][0] for node_id in canonical})
    print(f'[Info] Streamed KG: protein nodes={len(compact.node_names):,}, '
          f'loaded disease nodes={len(canonical):,}, '
          f'canonical disease-gene scores={sum(map(len,canonical.values())):,}.',flush=True)
    return compact, priors, names
