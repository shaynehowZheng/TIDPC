import os
import time
import pandas as pd
try:
    import torch
except Exception:  # pragma: no cover - torch is optional for the NumPy-only pipeline
    torch = None
import networkx as nx
try:
    from torch_geometric.data import Data
except Exception:  # pragma: no cover - PyG is optional for the NumPy-only pipeline
    Data = None
from tqdm import tqdm
import numpy as np
import concurrent.futures
import multiprocessing
from sklearn.cross_decomposition import PLSRegression
from .kg_parquet import (
    load_kg_from_parquet,
    build_disease_protein_score_lookup,
    normalize_disease_key,
    normalize_gene_key,
)

# --- 全局变量：用于在多进程 Worker 之间共享只读数据 ---
_SHARED_CONTEXT = {}


class SimpleGraphData:
    """Pickle-friendly graph container for multiprocessing results.

    Returning torch / PyG Data objects from ProcessPool workers can exhaust
    file descriptors or shared-memory handles on Linux, leading to errors such
    as `received 0 items of ancdata`.  This lightweight container keeps arrays
    as NumPy objects so normal pickle serialization is used.
    """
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
        # Direct disease-protein priors are kept as graph metadata rather than
        # feature columns so the publication-facing feature indices remain
        # backward compatible.
        self.disease_association_scores = disease_association_scores or {}
        self.disease_pagerank_status = str(disease_pagerank_status or '')


def as_numpy_array(x):
    """Convert torch tensors, NumPy arrays, or array-like objects to ndarray."""
    if x is None:
        return None
    if hasattr(x, 'detach'):
        try:
            return x.detach().cpu().numpy()
        except Exception:
            pass
    if hasattr(x, 'numpy'):
        try:
            return x.numpy()
        except Exception:
            pass
    return np.asarray(x)

# Publication-facing feature layout used by run_unsupervised_discovery.py.
# 0/1/2/4/6 are retained for backward-compatible graph filtering.
# Slot 5 previously held Is_Bridge.  Bridge/intermediary nodes were removed, but
# the column is kept as a zero-filled placeholder so that indices 6/7/8 keep
# their meaning for every hardcoded subscript downstream.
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


def _slug_source(source):
    import re
    src = str(source).strip() if source is not None else ""
    if not src or src.lower() in {"nan", "none", "null", "unknown"}:
        return ""
    if src.lower().startswith("in-house") or src.lower().startswith("inhouse"):
        return ""
    low = src.lower()
    if low.startswith("public") and "cell" in low:
        return "Public_PISA_cell"
    if low.startswith("public") and "lysate" in low:
        return "Public_PISA_lysate"
    if low.startswith("public"):
        return "Public_PISA"
    slug = re.sub(r"[^A-Za-z0-9_.-]+", "_", src)
    return re.sub(r"_+", "_", slug).strip("_")


def _make_drug_id(drug_name, source):
    """Drug_ID 规则：In-house 保留化合物原名；Public 按矩阵类型追加后缀。"""
    d = str(drug_name).strip()
    slug = _slug_source(source)
    return d if not slug else f"{d}_{slug}"

def _to_float_or_nan(value):
    """Best-effort float conversion; missing/unconvertible values become NaN.

    NaN is a safe sentinel here because every consumer of the edge weights
    already rejects non-finite values and falls back to the same default it
    would have used for an absent attribute key.
    """
    if value is None:
        return float('nan')
    try:
        out = float(value)
    except Exception:
        return float('nan')
    return out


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
    reconstruct.
    """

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

    # --- pickling: drop the derived index, rebuild it in the worker ---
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
        normalization.
        """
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
            # ``nbr >= u_idx`` keeps each undirected edge once and retains
            # self-loops; ``member[nbr]`` restricts to the induced subgraph.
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
    through is a no-op.
    """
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


def _limit_worker_threads():
    """Pin every numeric backend to a single thread inside a worker.

    Each worker already saturates one core, so letting OpenMP/MKL spin up their
    own pools multiplies threads by the number of workers and turns startup
    into thrashing.  The parent sets these before spawning too, because under
    spawn the environment is inherited and the BLAS libraries read it when the
    child imports NumPy -- setting it here only helps backends that have not
    initialized yet.
    """
    for var in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS',
                'NUMEXPR_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS'):
        os.environ[var] = '1'


def prune_disease_prior_lookup(disease_prior_lookup, tasks):
    """Restrict the disease-prior lookup to the diseases ``tasks`` reference.

    The full lookup spans every disease in the KG (~10^5 diseases / ~10^7
    protein pairs, close to a gigabyte once pickled), but each task reads
    exactly one entry: ``lookup.get(normalize_disease_key(disease_name), {})``.
    Under spawn the whole dict would otherwise be copied into every worker,
    which dominates pool startup by an order of magnitude over the KG itself.

    Dropping unreferenced diseases is semantically transparent: a key absent
    from the pruned dict yields the same ``{}`` the worker would have gotten
    from a full dict that lacked it.  Callers must prune per task list -- a
    lookup pruned for one pool is not valid for a pool over different diseases.
    """
    if not disease_prior_lookup:
        return {}
    needed = {normalize_disease_key(task[2]) for task in tasks}
    return {key: value for key, value in disease_prior_lookup.items() if key in needed}


def resolve_max_workers():
    """Default worker count: leave two cores for the OS, and cap at 12.

    Beyond roughly a dozen processes the per-worker spawn cost (a fresh
    interpreter plus the pickled KG) dominates any gain from more parallelism,
    and on Windows there is no fork/copy-on-write to amortize it.
    """
    cpu_count = os.cpu_count() or 1
    return max(1, min(cpu_count - 2, 12))


def _init_worker(G_kg_ref, node_to_idx_ref, vip_dict_ref=None,
                 protein_degree_dict_ref=None, max_diff_nodes_ref=500,
                 disease_prior_lookup_ref=None):
    """初始化多进程共享上下文。

    G_kg_ref 接受 CompactKG（推荐，pickle 体积/耗时低一到两个数量级）或
    NetworkX 图（旧调用方；此时在 worker 内就地转换，语义完全一致）。
    """
    _limit_worker_threads()
    started_at = time.perf_counter()

    global _SHARED_CONTEXT
    _SHARED_CONTEXT['G_kg'] = build_compact_kg(G_kg_ref)
    _SHARED_CONTEXT['node_to_idx'] = node_to_idx_ref
    _SHARED_CONTEXT['global_vip_dict'] = vip_dict_ref or {}
    _SHARED_CONTEXT['protein_degree_dict'] = protein_degree_dict_ref or {}
    _SHARED_CONTEXT['max_diff_nodes'] = int(max_diff_nodes_ref) if max_diff_nodes_ref is not None else 500
    _SHARED_CONTEXT['disease_prior_lookup'] = disease_prior_lookup_ref or {}

    compact = _SHARED_CONTEXT['G_kg']
    node_count = compact.number_of_nodes if compact is not None else 0
    print(
        f"[Worker] pid={os.getpid()} KG ready: {node_count} nodes, "
        f"init {time.perf_counter() - started_at:.2f}s",
        flush=True,
    )

def _calculate_vip(model, X):
    """计算 PLS 模型的 VIP (Variable Importance in Projection)"""
    t = model.x_scores_
    w = model.x_weights_
    q = model.y_loadings_
    p, h = w.shape
    
    vips = np.zeros((p,))
    s = np.diag(t.T @ t @ q.T @ q).reshape(h)
    total_s = np.sum(s)
    
    if total_s == 0:
        return vips 

    w_norms = np.linalg.norm(w, axis=0)
    for i in range(p):
        weight = []
        for j in range(h):
            norm_w = w_norms[j]
            val = 0 if norm_w == 0 else (w[i, j] / norm_w)**2
            weight.append(val)
        weight = np.array(weight)
        vips[i] = np.sqrt(p * (s.T @ weight) / total_s)
        
    return vips

def _process_single_drug_task(task_data):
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
      8  HitPPI_PageRank: ordinary PageRank on the protein-only PPI network
    """
    drug_name, true_targets, disease_name, incubation_status, df_cetsa_dict = task_data

    G_kg = _SHARED_CONTEXT['G_kg']
    node_to_idx = _SHARED_CONTEXT['node_to_idx']

    MAX_DIFF_NODES = _SHARED_CONTEXT.get('max_diff_nodes', 500)

    # --- A. Compound-engaged proteins / benchmark known targets ---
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

    # Control candidate explosion while always keeping engaged known targets.
    if MAX_DIFF_NODES > 0 and len(diff_genes_info) > MAX_DIFF_NODES:
        target_genes = {g: info for g, info in diff_genes_info.items() if info['is_target']}
        other_genes = {g: info for g, info in diff_genes_info.items() if not info['is_target']}
        sorted_others = sorted(other_genes.items(), key=lambda item: abs(item[1]['fc']), reverse=True)
        num_to_keep = max(0, MAX_DIFF_NODES - len(target_genes))
        diff_genes_info = {**target_genes, **dict(sorted_others[:num_to_keep])}

    diff_gene_names = set(diff_genes_info.keys())
    if not diff_gene_names:
        return None
    # --- B. Protein PPI network plus a retained disease node for DWPR ---
    # Hit-PPI PageRank is calculated on the protein-only PPI graph.  DWPR is
    # calculated separately on a disease-containing graph: the same protein
    # PPI graph plus one current-indication node connected to proteins by the
    # direct Parquet DIS-GEN evidence_score.  PageRank uses ordinary uniform
    # teleportation; disease evidence enters through weighted graph edges, not
    # through a personalization vector.
    protein_nodes = sorted(diff_gene_names)
    if not protein_nodes:
        return None

    protein_ppi_graph = nx.Graph()
    protein_ppi_graph.add_nodes_from(protein_nodes)
    protein_node_set = set(protein_nodes)

    # iter_ppi_edges_within already restricts both endpoints to protein_nodes
    # and filters on relation == 'protein_protein', so the induced-subgraph and
    # relation guards that used to sit here are folded into the CSR scan.  Raw
    # attribute values arrive unmodified (NaN when the attribute was absent),
    # and the normalization below is unchanged: an absent, unparsable or
    # non-finite score still collapses to the same default as before.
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

    # Resolve direct disease-protein association weights strictly from the
    # native Parquet evidence_score lookup.  Missing/non-positive associations
    # remain zero and do not create an artificial disease edge.
    disease_association_scores = {n: 0.0 for n in protein_nodes}
    disease_prior_lookup = _SHARED_CONTEXT.get('disease_prior_lookup', {})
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

    # Topology-only baseline remains restricted to the protein PPI graph.
    if protein_ppi_graph.number_of_edges() > 0:
        try:
            hit_ppi_pr_scores = nx.pagerank(
                protein_ppi_graph, weight='score', alpha=0.85, max_iter=1000, tol=1.0e-12
            )
        except Exception:
            hit_ppi_pr_scores = {n: 0.0 for n in protein_nodes}
    else:
        hit_ppi_pr_scores = {n: 0.0 for n in protein_nodes}

    # Restore the previous degree definition: degree in the disease-containing
    # graph used for DWPR.  Hit-PPI PageRank itself is still protein-only.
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

    # Keep worker outputs NumPy-only.  This avoids torch/PyG multiprocessing
    # file-descriptor sharing failures when many graphs are returned.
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

class DrugGraphBuilder:
    # --- 初始化新增参数控制 ---
    def __init__(self, base_output_dir, kg_edges_path, kg_nodes_path, summary_path,
                 background_matrix_path=None,
                 normalize_fc=True, max_diff_nodes=500,
                 ppi_default_weight=0.1):
        self.base_output_dir = base_output_dir
        self.kg_edges_path = kg_edges_path
        self.kg_nodes_path = kg_nodes_path
        self.summary_path = summary_path
        self.background_matrix_path = background_matrix_path

        # 接收控制参数
        self.normalize_fc = normalize_fc
        self.max_diff_nodes = max_diff_nodes
        self.ppi_default_weight = float(ppi_default_weight)
        if not np.isfinite(self.ppi_default_weight) or self.ppi_default_weight <= 0:
            raise ValueError("ppi_default_weight must be a finite positive number")
        
        self.diff_protein_counts = {}
        self.kg_df = load_kg_from_parquet(
            nodes_path=kg_nodes_path,
            edges_path=kg_edges_path,
        )
        self.disease_prior_lookup = build_disease_protein_score_lookup(self.kg_df)
        self.summary_df = pd.read_csv(summary_path)
        
        self._preprocess_kg()
        
        # 仅当开启归一化时才计算尺度因子，否则置空
        if self.normalize_fc:
            self.source_scale_factors = self._compute_source_scale_factors()
        else:
            self.source_scale_factors = {}
            print("\n[Pre-process] FC Normalization by Source is DISABLED.")

    def _compute_source_scale_factors(self):
        print("\n[Pre-process] Computing global zero-centered scale factors per Source...")
        source_fcs = {}
        for _, row in self.summary_df.iterrows():
            drug_name = row['Compound Name']
            source = row.get('Source', '')
            fpath = self._get_drug_file_path(drug_name, source)
            
            if fpath and os.path.exists(fpath):
                try:
                    df = pd.read_csv(fpath)
                    if 'log2_FC' in df.columns:
                        vals = df['log2_FC'].fillna(0).values
                        valid_vals = vals[vals != 0]
                        if source not in source_fcs:
                            source_fcs[source] = []
                        source_fcs[source].extend(valid_vals)
                except Exception:
                    pass
        
        scale_factors = {}
        for source, vals in source_fcs.items():
            if len(vals) > 2:
                scale = np.std(vals, ddof=1)
                scale_factors[source] = scale if scale > 1e-6 else 1.0
            else:
                scale_factors[source] = 1.0
                
        for k, v in scale_factors.items():
            source_name = k if k else "Unknown"
            print(f"  -> Source [{source_name}] Scale Factor (Global Std): {v:.4f}")
            
        return scale_factors

    def _preprocess_kg(self):
        print("正在构建 Parquet 蛋白PPI图与节点映射...")
        df_prot = self.kg_df[self.kg_df['relation'].eq('protein_protein')].copy()
        raw = pd.to_numeric(df_prot.get('score'), errors='coerce')
        valid = raw.notna() & np.isfinite(raw) & (raw > 0)
        df_prot['score'] = raw.where(valid, self.ppi_default_weight).astype(float)
        df_prot['distance'] = 1.0 / df_prot['score']

        self.G_kg = nx.from_pandas_edgelist(
            df_prot, source='x_name', target='y_name',
            edge_attr=['relation', 'score', 'distance']
        )
        # Preserve genes without a PPI edge so they can still be candidates and
        # receive a direct disease prior.
        self.G_kg.add_nodes_from(self.kg_df.attrs.get('protein_nodes', ()))
        nodes = list(self.G_kg.nodes())
        self.node_to_idx = {node: i for i, node in enumerate(nodes)}
        self.protein_degree_dict = dict(self.G_kg.degree())
        print(f"Parquet PPI图构建完成: {self.G_kg.number_of_nodes()} 蛋白节点")

    def _get_drug_file_path(self, drug_name, source):
        if pd.notna(source) and str(source).strip():
            fname = f"{drug_name}_{source}.csv"
            nested_path = os.path.join(self.base_output_dir, drug_name, fname)
            if os.path.exists(nested_path): return nested_path
            flat_path = os.path.join(self.base_output_dir, fname)
            if os.path.exists(flat_path): return flat_path
            
        fname_simple = f"{drug_name}.csv"
        nested_path_simple = os.path.join(self.base_output_dir, drug_name, fname_simple)
        if os.path.exists(nested_path_simple): return nested_path_simple
        flat_path_simple = os.path.join(self.base_output_dir, fname_simple)
        if os.path.exists(flat_path_simple): return flat_path_simple
        return None

    def _load_global_expression_matrix(self):
        print("\n[Step 1] Loading global expression matrix for Specificity/VIP calculation...")
        all_dfs = []
        found_drugs = []
        
        for _, row in tqdm(self.summary_df.iterrows(), total=len(self.summary_df), desc="Scanning CSVs"):
            drug_name = row['Compound Name']
            source = row.get('Source', '')
            unique_id = _make_drug_id(drug_name, source)
            
            fpath = self._get_drug_file_path(drug_name, source)
            if fpath:
                try:
                    tmp = pd.read_csv(fpath)
                    if 'log2_FC' in tmp.columns:
                        tmp = tmp[['Gene Symbol', 'log2_FC']].copy()
                        tmp['log2_FC'] = tmp['log2_FC'].fillna(0)
                        
                        # --- 可选的归一化处理 ---
                        if self.normalize_fc:
                            scale = self.source_scale_factors.get(source, 1.0)
                            tmp['log2_FC'] = tmp['log2_FC'] / scale
                        
                        tmp['Drug'] = unique_id 
                        all_dfs.append(tmp)
                        found_drugs.append(unique_id)
                except Exception as e:
                    print(f"Error reading {fpath}: {e}")

        if not all_dfs:
            return None, []
        else:
            print(f"Found {len(found_drugs)} valid drug files (before pivot).")
            big_df = pd.concat(all_dfs)
            current_matrix = big_df.pivot_table(index='Drug', columns='Gene Symbol', values='log2_FC', fill_value=0)
            
        if self.background_matrix_path and os.path.exists(self.background_matrix_path):
            bg_matrix = pd.read_csv(self.background_matrix_path, index_col='Drug')
            combined_matrix = pd.concat([bg_matrix, current_matrix], axis=0).fillna(0)
            return combined_matrix, combined_matrix.index.tolist()
        else:
            current_matrix.fillna(0, inplace=True)
            return current_matrix, current_matrix.index.tolist()

    def _calculate_all_vips(self):
        print("\n=== 开始计算全局特异性 (Specificity/VIP) ===")
        expression_matrix, all_drug_names = self._load_global_expression_matrix()
        if expression_matrix is None:
            return {}
            
        X = expression_matrix.values
        if np.isnan(X).any() or np.isinf(X).any():
            X = np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)

        genes = expression_matrix.columns.tolist()
        global_vip_dict = {} 
        
        target_drugs_in_summary = set()
        for _, row in self.summary_df.iterrows():
            d_name = row['Compound Name']
            s_name = row.get('Source', '')
            uid = _make_drug_id(d_name, s_name)
            target_drugs_in_summary.add(uid)
            
        drugs_to_process = [d for d in target_drugs_in_summary if d in all_drug_names]
        
        print(f"Calculating VIPs for {len(drugs_to_process)} target drugs...")
        for target_drug in tqdm(drugs_to_process, desc="Calculating VIPs"):
            try:
                drug_idx = all_drug_names.index(target_drug)
                y = np.zeros(len(all_drug_names))
                y[drug_idx] = 1
                pls = PLSRegression(n_components=2, scale=False)
                pls.fit(X, y)
                vips = _calculate_vip(pls, X)
                vips = np.nan_to_num(vips, nan=0.0, posinf=0.0, neginf=0.0)
                global_vip_dict[target_drug] = {genes[k]: float(vips[k]) for k in range(len(genes))}
            except Exception:
                global_vip_dict[target_drug] = {}
            
        return global_vip_dict

    def build_dataset(self):
        vip_dict = {}  # VIP removed from publication-facing metric set
        
        tasks = []
        print("\nPreparing graph tasks...")
        for _, row in self.summary_df.iterrows():
            drug_name = row['Compound Name']
            true_targets_str = row.get('Targets', '')
            disease_name = row.get('Indications', 'Unknown')
            incubation_status = row.get('Incubation status', 'intact cells')
            source = row.get('Source', '')
            
            unique_id = _make_drug_id(drug_name, source)
            
            if pd.isna(true_targets_str) or str(true_targets_str).strip() == '': 
                true_targets = []
            else:
                true_targets = [t.strip() for t in str(true_targets_str).split(';')]
            
            cetsa_path = self._get_drug_file_path(drug_name, source)
            if not cetsa_path: continue
            
            df_cetsa = pd.read_csv(cetsa_path)
            df_cetsa['Gene Symbol'] = df_cetsa['Gene Symbol'].astype(str).str.strip()
            df_cetsa = df_cetsa[df_cetsa['Gene Symbol'] != '']

            # 兼容旧版命名：z_score/abs_z_score -> nSD/abs_nSD
            if 'nSD' not in df_cetsa.columns and 'z_score' in df_cetsa.columns:
                df_cetsa['nSD'] = df_cetsa['z_score']
            if 'abs_nSD' not in df_cetsa.columns and 'abs_z_score' in df_cetsa.columns:
                df_cetsa['abs_nSD'] = df_cetsa['abs_z_score']

            if 'log2_FC' in df_cetsa.columns:
                df_cetsa['log2_FC'] = pd.to_numeric(df_cetsa['log2_FC'], errors='coerce').fillna(0.0)
                # 同一化合物内部重复 Gene Symbol：log2_FC 取平均。
                agg_cols = {'log2_FC': 'mean'}
                if 'log10_p' in df_cetsa.columns:
                    df_cetsa['log10_p'] = pd.to_numeric(df_cetsa['log10_p'], errors='coerce')
                    agg_cols['log10_p'] = 'mean'
                if 'log10_adjp' in df_cetsa.columns:
                    df_cetsa['log10_adjp'] = pd.to_numeric(df_cetsa['log10_adjp'], errors='coerce')
                    agg_cols['log10_adjp'] = 'mean'
                if 'engaged' in df_cetsa.columns:
                    agg_cols['engaged'] = 'max'
                if 'significant' in df_cetsa.columns:
                    agg_cols['significant'] = 'max'
                for extra_num_col in ['nSD', 'abs_nSD', 'stat_weight']:
                    if extra_num_col in df_cetsa.columns:
                        df_cetsa[extra_num_col] = pd.to_numeric(df_cetsa[extra_num_col], errors='coerce')
                        agg_cols[extra_num_col] = 'mean'
                if 'has_original_log10_p' in df_cetsa.columns:
                    agg_cols['has_original_log10_p'] = 'max'
                if 'has_original_log10_adjp' in df_cetsa.columns:
                    agg_cols['has_original_log10_adjp'] = 'max'
                df_cetsa = df_cetsa.groupby('Gene Symbol', as_index=False).agg(agg_cols)

                # --- 可选的归一化处理 ---
                if self.normalize_fc:
                    scale = self.source_scale_factors.get(source, 1.0)
                    df_cetsa['log2_FC'] = df_cetsa['log2_FC'] / scale

            if 'log10_p' not in df_cetsa.columns:
                df_cetsa['log10_p'] = 0.0
            else:
                df_cetsa['log10_p'] = df_cetsa['log10_p'].fillna(0.0)
            if 'log10_adjp' not in df_cetsa.columns:
                df_cetsa['log10_adjp'] = 0.0
            else:
                df_cetsa['log10_adjp'] = df_cetsa['log10_adjp'].fillna(0.0)
            if 'has_original_log10_p' not in df_cetsa.columns:
                df_cetsa['has_original_log10_p'] = df_cetsa['log10_p'] > 0
            if 'has_original_log10_adjp' not in df_cetsa.columns:
                df_cetsa['has_original_log10_adjp'] = df_cetsa['log10_adjp'] > 0

            # 兼容新版 engagement；若没有 engagement/significant，则默认全作为候选。
            if 'engaged' not in df_cetsa.columns and 'significant' in df_cetsa.columns:
                df_cetsa['engaged'] = df_cetsa['significant'].astype(str).str.upper() == 'TRUE'
            if 'engaged' not in df_cetsa.columns:
                df_cetsa['engaged'] = True
            df_cetsa['significant'] = df_cetsa['engaged']

            sig_mask = df_cetsa['engaged'].astype(str).str.upper() == 'TRUE'
            self.diff_protein_counts[unique_id] = sig_mask.sum()

            cols_to_keep = [c for c in [
                'log2_FC', 'log10_p', 'log10_adjp', 'nSD', 'abs_nSD', 'stat_weight',
                'has_original_log10_p', 'has_original_log10_adjp', 'engaged', 'significant'
            ] if c in df_cetsa.columns]
            df_cetsa_dict = df_cetsa.set_index('Gene Symbol')[cols_to_keep].to_dict('index')
            
            tasks.append((unique_id, true_targets, disease_name, incubation_status, df_cetsa_dict))
            
        print(f"Processing {len(tasks)} graphs...")
        
        dataset = []
        max_workers = resolve_max_workers()
        # Convert once here rather than once per worker: under spawn the graph
        # is pickled max_workers times, and CompactKG is what makes that cheap.
        compact_kg = build_compact_kg(self.G_kg)
        task_disease_prior = prune_disease_prior_lookup(self.disease_prior_lookup, tasks)
        _limit_worker_threads()
        print(f"Using {max_workers} worker processes (os.cpu_count()={os.cpu_count()}); "
              f"disease priors {len(self.disease_prior_lookup or {})} -> {len(task_disease_prior)} diseases.")

        with concurrent.futures.ProcessPoolExecutor(
            max_workers=max_workers,
            initializer=_init_worker,
            # 将新增的参数传递给所有的多进程 Workers
            initargs=(compact_kg, self.node_to_idx,
                      vip_dict, self.protein_degree_dict, self.max_diff_nodes,
                      task_disease_prior)
        ) as executor:
            results = list(tqdm(
                executor.map(_process_single_drug_task, tasks), 
                total=len(tasks), 
                desc="Building Graphs"
            ))
            
        for res in results:
            if res is not None:
                dataset.append(res)
                
        return dataset