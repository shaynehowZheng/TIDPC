import numpy as np
import pandas as pd
import networkx as nx
from .kg import normalize_gene_key, normalize_disease_key

class SimpleGraphData:
    """Pickle-friendly graph container for multiprocessing results.

    Returning torch / PyG Data objects from ProcessPool workers can exhaust
    file descriptors or shared-memory handles on Linux, leading to errors such
    as `received 0 items of ancdata`.  This lightweight container keeps arrays
    as NumPy objects so normal pickle serialization is used."""
    def __init__(self, x, edge_index, edge_attr, y, drug_name, disease_name,
                 node_names, node_roles, feature_names, global_feat, node_type,
                 edge_records, disease_association_scores=None,
                 disease_pagerank_status=''):
        self.x = x
        self.edge_index = edge_index
        self.edge_attr = edge_attr
        self.y = y
        self.drug_name = drug_name
        self.disease_name = disease_name
        self.node_names = node_names
        self.node_roles = node_roles
        self.feature_names = feature_names
        self.global_feat = global_feat
        self.node_type = node_type
        self.edge_records = edge_records
        # Store disease priors as graph metadata, preserving publication feature indices.
        self.disease_association_scores = disease_association_scores or {}
        self.disease_pagerank_status = str(disease_pagerank_status or '')

FEATURE_NAMES = [
    "FC_Positive",
    "FC_NegativeAbs",
    "Thermal_Statistical_Evidence",
    "Is_Candidate",
    "Is_Disease",
    "_Reserved",
    "DiseaseWeighted_PageRank",
    "Degree_Normalized",
    "HitPPI_PageRank",
]

def _scaled_pagerank_score(x):
    """Log-scale tiny PageRank probabilities for stable ranking/export."""
    try:
        x = float(x)
    except Exception:
        x = 0.0
    if not np.isfinite(x) or x < 0:
        x = 0.0
    return float(np.log1p(x * 1000.0))

class CompactKG:
    """Pickle-friendly CSR view of the read-only knowledge graph.

    Under Windows spawn there is no copy-on-write, so anything handed to
    ``ProcessPoolExecutor(initargs=...)`` is pickled once per worker.  A
    NetworkX graph pickles as one dict per node plus one dict per edge, which
    costs seconds and hundreds of megabytes for each of the workers; the same
    topology stored as a handful of contiguous NumPy buffers pickles one to two
    orders of magnitude faster and smaller.

    Layout is standard CSR over ``node_names``:
      ``indptr[i]:indptr[i + 1]`` slices ``indices`` into the neighbours of
      node ``i``.  ``edge_is_ppi`` / ``edge_score`` / ``edge_distance`` are
      parallel to ``indices`` and hold the per-half-edge attributes, so scipy's
      single-``data``-array csr_matrix is not a good fit here.  Every
      undirected edge is stored in both directions; ``degrees`` is copied
      straight from NetworkX so self-loops keep counting twice.

    The name lookup dict is rebuilt in each worker rather than pickled: it is
    the single largest part of the payload and costs only milliseconds to
    reconstruct."""

    __slots__ = ('node_names', 'indptr', 'indices', 'edge_is_ppi',
                 'edge_score', 'edge_distance', 'degrees', '_name_to_idx')

    def __init__(self, node_names, indptr, indices, edge_is_ppi, edge_score,
                 edge_distance, degrees):
        self.node_names = node_names
        self.indptr = indptr
        self.indices = indices
        self.edge_is_ppi = edge_is_ppi
        self.edge_score = edge_score
        self.edge_distance = edge_distance
        self.degrees = degrees
        self._name_to_idx = None

    # Drop the derived index during serialization; rebuild it in the worker.
    def __getstate__(self):
        return {slot: (None if slot == '_name_to_idx' else getattr(self, slot))
                for slot in self.__slots__}

    def __setstate__(self, state):
        for slot, value in state.items():
            setattr(self, slot, value)

    def ensure_index(self):
        if self._name_to_idx is None:
            self._name_to_idx = {name: i for i, name in enumerate(self.node_names)}
        return self._name_to_idx

    @property
    def number_of_nodes(self):
        return len(self.node_names)

    def __contains__(self, name):
        return name in self.ensure_index()

    def neighbors(self, name):
        """Yield neighbour names, mirroring ``nx.Graph.neighbors``."""
        idx = self.ensure_index().get(name)
        if idx is None:
            return
        names = self.node_names
        for j in self.indices[self.indptr[idx]:self.indptr[idx + 1]].tolist():
            yield names[j]

    def degree(self, name):
        """Degree of one node, mirroring ``nx.Graph.degree(name)``."""
        idx = self.ensure_index().get(name)
        if idx is None:
            return 0
        return int(self.degrees[idx])

    def iter_ppi_edges_within(self, node_names):
        """Yield ``(u, v, raw_score, raw_distance)`` for protein_protein edges
        whose endpoints both lie in ``node_names``.

        Equivalent to iterating ``G.subgraph(node_names).edges(data=True)`` and
        filtering on ``relation == 'protein_protein'``: every undirected edge
        (including a self-loop) is emitted exactly once.  Raw attribute values
        are passed through untouched so the caller keeps applying its own
        normalization."""
        index = self.ensure_index()
        member = np.full(len(self.node_names), False)
        subset_idx = []
        for name in node_names:
            idx = index.get(name)
            if idx is not None and not member[idx]:
                member[idx] = True
                subset_idx.append(idx)

        names = self.node_names
        indptr, indices = self.indptr, self.indices
        is_ppi, score, distance = self.edge_is_ppi, self.edge_score, self.edge_distance
        for u_idx in subset_idx:
            start, end = int(indptr[u_idx]), int(indptr[u_idx + 1])
            if start == end:
                continue
            nbr = indices[start:end]
            # nbr >= u_idx emits each undirected edge once, including self-loops; member[nbr] restricts endpoints to the induced subgraph.
            keep = member[nbr] & (nbr >= u_idx) & is_ppi[start:end]
            if not keep.any():
                continue
            u_name = names[u_idx]
            for offset in np.flatnonzero(keep).tolist():
                pos = start + offset
                yield (u_name, names[int(indices[pos])],
                       float(score[pos]), float(distance[pos]))

def build_compact_kg(G_kg):
    """Convert a NetworkX graph into :class:`CompactKG` in the parent process.

    Call this once before creating a ProcessPool so the workers receive NumPy
    buffers instead of a NetworkX object.  Passing an already-compact graph
    through is a no-op."""
    if isinstance(G_kg, CompactKG):
        return G_kg
    if G_kg is None:
        return None

    nodes = list(G_kg.nodes())
    name_to_idx = {name: i for i, name in enumerate(nodes)}
    adjacency = G_kg.adj

    indptr = np.zeros(len(nodes) + 1, dtype=np.int64)
    for i, name in enumerate(nodes):
        indptr[i + 1] = indptr[i] + len(adjacency[name])
    nnz = int(indptr[-1])

    indices = np.zeros(nnz, dtype=np.int32)
    edge_is_ppi = np.zeros(nnz, dtype=bool)
    edge_score = np.full(nnz, np.nan, dtype=np.float64)
    edge_distance = np.full(nnz, np.nan, dtype=np.float64)

    pos = 0
    for name in nodes:
        for neighbor, edge_data in adjacency[name].items():
            indices[pos] = name_to_idx[neighbor]
            edge_is_ppi[pos] = str(edge_data.get('relation', '')).strip().lower() == 'protein_protein'
            edge_score[pos] = _to_float_or_nan(edge_data.get('score'))
            edge_distance[pos] = _to_float_or_nan(edge_data.get('distance'))
            pos += 1

    degrees = np.fromiter((G_kg.degree(name) for name in nodes),
                          dtype=np.int64, count=len(nodes))
    compact = CompactKG(nodes, indptr, indices, edge_is_ppi, edge_score,
                        edge_distance, degrees)
    compact.ensure_index()
    return compact

def build_graph(task_data, context):
    """Build one compound-specific subnetwork and compute publication-facing metrics.

    Feature layout:
      0  FC_Positive
      1  FC_NegativeAbs
      2  Thermal_Statistical_Evidence (-log10 p or upstream statistical evidence)
      3  Is_Candidate: engaged thermal hit / known target retained for benchmark
      4  Is_Disease
      5  (reserved, formerly Is_Bridge; always 0)
      6  DiseaseWeighted_PageRank: weighted PageRank on a disease-containing graph built from PPI edges plus direct disease-protein evidence_score edges
      7  Degree_Normalized: degree in the same disease-containing DWPR graph
      8  HitPPI_PageRank: ordinary PageRank on the protein-only PPI network"""
    drug_name, true_targets, disease_name, incubation_status, df_cetsa_dict = task_data

    G_kg = context['G_kg']
    node_to_idx = context['node_to_idx']

    MAX_DIFF_NODES = context.get('max_diff_nodes', 500)

    # A. Compound-engaged proteins and benchmark known targets.
    diff_genes_info = {}
    for gene, row in df_cetsa_dict.items():
        is_engaged = row.get('engaged', row.get('significant', False))
        is_engaged = str(is_engaged).lower() == 'true' or is_engaged is True
        is_true_target = gene in true_targets

        if (is_engaged or is_true_target) and gene in node_to_idx:
            fc = pd.to_numeric(row.get('log2_FC', 0.0), errors='coerce')
            p_val = pd.to_numeric(row.get('log10_p', 0.0), errors='coerce')
            if np.isnan(fc) or np.isinf(fc):
                fc = 0.0
            if np.isnan(p_val) or np.isinf(p_val):
                p_val = 0.0
            diff_genes_info[gene] = {'fc': float(fc), 'p': float(p_val), 'is_target': is_true_target}

    # Limit candidate count while retaining engaged known targets.
    if MAX_DIFF_NODES > 0 and len(diff_genes_info) > MAX_DIFF_NODES:
        target_genes = {g: info for g, info in diff_genes_info.items() if info['is_target']}
        other_genes = {g: info for g, info in diff_genes_info.items() if not info['is_target']}
        sorted_others = sorted(other_genes.items(), key=lambda item: abs(item[1]['fc']), reverse=True)
        num_to_keep = max(0, MAX_DIFF_NODES - len(target_genes))
        diff_genes_info = {**target_genes, **dict(sorted_others[:num_to_keep])}

    diff_gene_names = set(diff_genes_info.keys())
    if not diff_gene_names:
        return None
    # B. Protein interaction network and the disease node for DWPR.
    # Hit-PPI uses the protein-only graph. DWPR adds a disease node linked by direct evidence_score weights. PageRank uses uniform teleportation, not a disease-personalized vector.
    protein_nodes = sorted(diff_gene_names)
    if not protein_nodes:
        return None

    protein_ppi_graph = nx.Graph()
    protein_ppi_graph.add_nodes_from(protein_nodes)
    protein_node_set = set(protein_nodes)

    # The CSR scan restricts endpoints and PPI relations. Raw attributes remain unchanged; missing values are NaN. Missing, invalid or non-finite scores retain the original fallback.
    for u, v, raw_score, raw_distance in G_kg.iter_ppi_edges_within(protein_nodes):
        ppi_score = raw_score
        if not np.isfinite(ppi_score) or ppi_score <= 0:
            ppi_score = 1.0
        ppi_distance = raw_distance
        if not np.isfinite(ppi_distance) or ppi_distance <= 0:
            ppi_distance = 1.0 / ppi_score
        protein_ppi_graph.add_edge(
            u, v, relation='protein_protein', score=ppi_score, distance=ppi_distance
        )

    # Disease weights come strictly from native evidence_score. Missing or nonpositive associations remain zero without artificial disease edges.
    disease_association_scores = {n: 0.0 for n in protein_nodes}
    disease_prior_lookup = context.get('disease_prior_lookup', {})
    disease_key = normalize_disease_key(disease_name)
    lookup_for_disease = disease_prior_lookup.get(disease_key, {}) if disease_prior_lookup else {}
    for protein in protein_nodes:
        try:
            lookup_score = float(lookup_for_disease.get(normalize_gene_key(protein), 0.0))
        except Exception:
            lookup_score = 0.0
        if np.isfinite(lookup_score) and lookup_score > 0:
            disease_association_scores[protein] = lookup_score

    disease_node = str(disease_name).strip()
    if not disease_node:
        return None

    dwpr_graph = protein_ppi_graph.copy()
    dwpr_graph.add_node(disease_node)
    for protein, association_score in disease_association_scores.items():
        if association_score <= 0:
            continue
        dwpr_graph.add_edge(
            disease_node,
            protein,
            relation='disease_protein',
            score=float(association_score),
            distance=float(1.0 / association_score),
        )

    final_nodes = list(protein_nodes)
    if disease_node not in protein_node_set:
        final_nodes.append(disease_node)

    try:
        disease_weighted_pr_scores = nx.pagerank(
            dwpr_graph,
            weight='score',
            alpha=0.85,
            max_iter=1000,
            tol=1.0e-12,
        )
        if any(disease_association_scores.values()):
            disease_pagerank_status = 'weighted_pagerank_with_disease_node'
        else:
            disease_pagerank_status = 'weighted_pagerank_with_isolated_disease_node'
    except Exception:
        disease_weighted_pr_scores = {n: 0.0 for n in final_nodes}
        disease_pagerank_status = 'pagerank_failed'

    disease_association_scores[disease_node] = 0.0

    # Topology-only baselines use the protein interaction graph.
    if protein_ppi_graph.number_of_edges() > 0:
        try:
            hit_ppi_pr_scores = nx.pagerank(
                protein_ppi_graph, weight='score', alpha=0.85, max_iter=1000, tol=1.0e-12
            )
        except Exception:
            hit_ppi_pr_scores = {n: 0.0 for n in protein_nodes}
    else:
        hit_ppi_pr_scores = {n: 0.0 for n in protein_nodes}

    # Preserve the degree definition from the disease-containing DWPR graph; Hit-PPI remains protein-only.
    degree_scores = dict(dwpr_graph.degree())
    max_degree = max(degree_scores.values()) if degree_scores else 0
    max_degree = max(1, int(max_degree))

    sub_node_to_idx = {name: i for i, name in enumerate(final_nodes)}
    x_features, labels, node_types, node_roles = [], [], [], []

    for name in final_nodes:
        is_target = 1.0 if name in true_targets else 0.0
        labels.append(is_target)

        feat = [0.0] * len(FEATURE_NAMES)
        node_type = 2
        node_role = 'other'

        if name == disease_node:
            feat[4] = 1.0
            node_type = 3
            node_role = 'disease'
        elif name in diff_gene_names:
            info = diff_genes_info[name]
            fc = float(info['fc'])
            feat[0] = max(0.0, fc)
            feat[1] = abs(min(0.0, fc))
            feat[2] = float(info['p'])
            feat[3] = 1.0
            node_type = 0 if fc >= 0 else 1
            node_role = 'candidate_protein_stabilized' if fc >= 0 else 'candidate_protein_destabilized'

        feat[6] = _scaled_pagerank_score(disease_weighted_pr_scores.get(name, 0.0))
        feat[7] = float(degree_scores.get(name, 0) / max_degree)
        feat[8] = _scaled_pagerank_score(hit_ppi_pr_scores.get(name, 0.0))

        x_features.append(feat)
        node_types.append(node_type)
        node_roles.append(node_role)

    # Return NumPy-only worker outputs to avoid torch/PyG file-descriptor sharing failures.
    x = np.asarray(x_features, dtype=np.float32)
    y = np.asarray(labels, dtype=np.float32)
    node_type_tensor = np.asarray(node_types, dtype=np.int64)

    edge_indices, edge_scores, edge_records = [], [], []
    for u, v, data in dwpr_graph.edges(data=True):
        u_idx, v_idx = sub_node_to_idx[u], sub_node_to_idx[v]
        edge_indices.extend([[u_idx, v_idx], [v_idx, u_idx]])
        s = data.get('score', 0.0)
        try:
            s = float(s)
        except Exception:
            s = 0.0
        edge_scores.extend([s, s])
        relation = data.get('relation', '')
        distance = data.get('distance', np.nan)
        edge_records.append({
            'source': u,
            'target': v,
            'source_index': int(u_idx),
            'target_index': int(v_idx),
            'relation': relation,
            'score': s,
            'distance': distance,
        })

    if edge_indices:
        edge_index = np.asarray(edge_indices, dtype=np.int64).T
        edge_attr = np.asarray(edge_scores, dtype=np.float32).reshape(-1, 1)
    else:
        edge_index = np.zeros((2, 0), dtype=np.int64)
        edge_attr = np.zeros((0, 1), dtype=np.float32)

    status_map = {'intact cells': [1, 0], 'lysate': [0, 1]}
    status_vec = status_map.get(incubation_status, [0, 0])
    global_feat = np.asarray(status_vec, dtype=np.float32).reshape(1, -1)

    return SimpleGraphData(
        x=x,
        edge_index=edge_index,
        edge_attr=edge_attr,
        y=y,
        drug_name=drug_name,
        disease_name=disease_name,
        node_names=final_nodes,
        node_roles=node_roles,
        feature_names=FEATURE_NAMES,
        global_feat=global_feat,
        node_type=node_type_tensor,
        edge_records=edge_records,
        disease_association_scores=disease_association_scores,
        disease_pagerank_status=disease_pagerank_status,
    )


def _to_float_or_nan(value):
    """Best-effort float conversion; missing/unconvertible values become NaN.

    NaN is a safe sentinel here because every consumer of the edge weights
    already rejects non-finite values and falls back to the same default it
    would have used for an absent attribute key."""
    if value is None:
        return float('nan')
    try:
        out = float(value)
    except Exception:
        return float('nan')
    return out
