"""Read a completed job's exported network without loading the knowledge graph."""
import math
import pandas as pd


def network_payload(directory, disease):
    nodes = pd.read_csv(directory / 'nodes.csv', keep_default_na=False)
    candidates = pd.read_csv(directory / 'candidates.csv', keep_default_na=False)
    try:
        edges = pd.read_csv(directory / 'edges.csv', keep_default_na=False)
    except pd.errors.EmptyDataError:
        edges = pd.DataFrame()
    scores = {str(row['Gene']): row for row in candidates.to_dict('records')}

    def number(value):
        try:
            value = float(value)
            return value if math.isfinite(value) else None
        except (ValueError, TypeError):
            return None

    result = []
    for row in nodes.to_dict('records'):
        name = str(row['node'])
        score = scores.get(name, {})
        role = str(row['role'])
        result.append({'id': name, 'label': disease if role == 'disease' else name,
                       'role': role, 'rank': number(score.get('TIDPC_Rank')),
                       'score': number(score.get('TIDPC_Score')),
                       'log2fc': number(score.get('Signed_log2FC')),
                       'p': number(score.get('P_Val')),
                       'fdr': number(score.get('log10_adjp')),
                       'dwpr': number(score.get('DiseaseWeighted_PageRank'))})
    ids = {node['id'] for node in result}
    links = []
    for row in edges.to_dict('records'):
        source, target = str(row['source']), str(row['target'])
        if source != target and source in ids and target in ids:
            links.append({'source': source, 'target': target, 'relation': str(row['relation']),
                          'weight': number(row.get('score'))})
    return {'nodes': result, 'edges': links, 'disease': disease}
