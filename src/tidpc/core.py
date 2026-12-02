"""One compound, one disease, one deterministic numerical execution path."""
from dataclasses import asdict, dataclass
from typing import Callable
import numpy as np
import pandas as pd
from .graph import build_graph
from .kg import normalize_disease_key
from .ranking import add_tidpc_consensus_rank_for_drug


class AnalysisError(ValueError):
    def __init__(self, code, message):
        super().__init__(message)
        self.code = code


@dataclass(frozen=True)
class AnalysisConfig:
    abs_log2fc_cutoff: float = 0.0
    fdr_cutoff: float = 0.05
    max_candidates: int = 500
    consensus: str = 'normalized_mean'
    retain_known_targets: bool = False
    thermal_basis: str = 'raw'

    def __post_init__(self):
        if not np.isfinite(self.abs_log2fc_cutoff) or self.abs_log2fc_cutoff < 0:
            raise ValueError('Absolute log2FC cutoff must be finite and nonnegative.')
        if not np.isfinite(self.fdr_cutoff) or not 0 < self.fdr_cutoff <= 1:
            raise ValueError('FDR cutoff must be in (0, 1].')
        if not isinstance(self.max_candidates, int) or self.max_candidates < 1:
            raise ValueError('Candidate budget must be a positive integer.')
        if self.consensus not in {'normalized_mean', 'borda_rank'}:
            raise ValueError('Unknown consensus method.')
        if self.thermal_basis not in {'raw', 'adjusted'}:
            raise ValueError('Unknown thermal evidence basis.')


@dataclass
class AnalysisResult:
    candidates: pd.DataFrame
    graph: object
    diagnostics: dict
    config: dict


def validate_measurements(frame):
    required = ['Gene Symbol', 'log2_FC', 'log10_p', 'log10_adjp']
    if not set(required) <= set(frame.columns):
        raise AnalysisError('missing_columns', 'Gene Symbol, log2FC, P value and FDR are required.')
    df = frame.copy()
    if df.empty:
        raise AnalysisError('empty_input', 'No protein measurements were supplied.')
    if df['Gene Symbol'].isna().any():
        raise AnalysisError('missing_gene', 'Every measurement needs a gene symbol.')
    df['Gene Symbol'] = df['Gene Symbol'].astype(str).str.strip()
    if df['Gene Symbol'].eq('').any() or df['Gene Symbol'].duplicated().any():
        raise AnalysisError('duplicate_gene', 'Gene symbols must be nonempty and unique.')
    values = df[required[1:]].apply(pd.to_numeric, errors='coerce')
    if not np.isfinite(values.to_numpy()).all():
        raise AnalysisError('invalid_number', 'Measurements must contain finite numeric values.')
    if (values[['log10_p', 'log10_adjp']] < 0).any().any():
        raise AnalysisError('invalid_probability', 'Negative-log probabilities must be nonnegative.')
    df[required[1:]] = values
    return df


def rank_graph(graph, measurements, compound, source, known_targets):
    lookup = measurements.set_index('Gene Symbol').to_dict('index')
    features = graph.x
    indices = np.flatnonzero((features[:, 3] == 1) & (features[:, 4] != 1))
    rows = []
    for index in indices:
        gene = graph.node_names[index]
        info, x = lookup[gene], features[index]
        rows.append({
            'Drug_ID': graph.drug_name, 'Compound': compound, 'Source': source,
            'Gene': gene, 'Abs_FC': float(x[0] + x[1]),
            'Signed_log2FC': float(info['log2_FC']), 'P_Val': float(x[2]),
            'Has_PValue': bool(info.get('has_original_log10_p', True)),
            'log10_adjp': float(info['log10_adjp']),
            'Has_Adjusted_PValue': bool(info.get('has_original_log10_adjp', True)),
            'DiseaseWeighted_PageRank': float(x[6]), 'Degree_Normalized': float(x[7]),
            'HitPPI_PageRank': float(x[8]), 'Is_True_Target': int(gene in known_targets),
            'Total_Candidates': len(indices),
        })
    result = pd.DataFrame(rows)
    for name, column in [('FC', 'Abs_FC'), ('P', 'P_Val'), ('HitPPI', 'HitPPI_PageRank'),
                         ('Degree', 'Degree_Normalized'), ('DWPR', 'DiseaseWeighted_PageRank')]:
        result[name + '_Rank'] = result[column].rank(ascending=False, method='min')
    return result


def analyze_compound(measurements, disease, resources, config=None, *, drug_id='uploaded',
                     compound=None, source='Uploaded', known_targets=(), progress: Callable | None = None):
    config = config or AnalysisConfig()
    report = progress or (lambda stage: None)
    report('Validating measurements')
    df = validate_measurements(measurements)
    disease_key = normalize_disease_key(disease)
    if disease_key not in resources.priors:
        raise AnalysisError('unknown_disease', 'The selected disease is absent from this KG snapshot.')
    # Strict > and < boundaries preserve the publication runner.
    df['engaged'] = (df['log2_FC'].abs() > config.abs_log2fc_cutoff) & (df['log10_adjp'] > -np.log10(config.fdr_cutoff))
    hits = set(df.loc[df.engaged, 'Gene Symbol'])
    valid_targets = set(known_targets) & hits
    retained = valid_targets if config.retain_known_targets else set()
    lookup = df.set_index('Gene Symbol').to_dict('index')
    context = {'G_kg': resources.graph, 'node_to_idx': resources.node_index,
               'max_diff_nodes': config.max_candidates, 'disease_prior_lookup': resources.priors}
    report('Building the disease-weighted protein network')
    graph = build_graph((drug_id, retained, disease, 'lysate', lookup), context)
    if graph is None:
        raise AnalysisError('no_candidates', 'No proteins pass both the thermal thresholds and KG coverage. Review thresholds and gene symbols.')
    if graph.disease_pagerank_status == 'pagerank_failed':
        raise AnalysisError('pagerank_failed', 'PageRank did not converge; no ranking was published.')
    report('Ranking candidate proteins')
    ranked = rank_graph(graph, df, compound or drug_id, source, valid_targets)
    ranked = add_tidpc_consensus_rank_for_drug(ranked, mode=config.consensus, thermal_basis=config.thermal_basis)
    ranked = ranked.sort_values(['TIDPC_Rank', 'Gene'], kind='stable').reset_index(drop=True)
    count = int(len(ranked))
    diagnostics = {'measured': len(df), 'engaged': len(hits),
                   'engaged_in_kg': sum(g in resources.node_index for g in hits),
                   'candidates': count, 'candidate_budget': config.max_candidates,
                   'known_targets_retained': len(retained & set(ranked.Gene)),
                   'disease_status': graph.disease_pagerank_status,
                   'disease_edges': sum(v > 0 for v in graph.disease_association_scores.values()),
                   'resource_version': resources.version}
    return AnalysisResult(ranked, graph, diagnostics, asdict(config))

