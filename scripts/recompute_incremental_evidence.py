"""Recompute four evidence configurations on frozen publication candidates.

Writes machine-readable Parquet source data and JSON summaries, not figures or
publication workbooks. Thermal+PPI reuses the already transformed PPI component;
Thermal+Disease uses direct native KG evidence without network propagation.
"""
import argparse
import hashlib
import json
import sys
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import rankdata

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.kg_parquet import normalize_disease_key, normalize_gene_key
from src.tidpc.streaming_resources import stream_graph
from src.tidpc.ranking import incremental_evidence_scores

METHODS = {'Thermal': 'Thermal_Only_Score', 'Thermal + PPI': 'Thermal_PPI_Score',
           'Thermal + Disease': 'Thermal_Disease_Score', 'TIDPC': 'TIDPC_Recomputed_Score'}

def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(1024*1024), b''):
            h.update(block)
    return h.hexdigest()

def auc(labels, scores):
    n = int(labels.sum())
    return float((rankdata(scores)[labels].sum()-n*(n+1)/2)/(n*(len(labels)-n)))

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, default=ROOT/'results/tidpc_public_20260909')
    parser.add_argument('--output', type=Path, default=ROOT/'results/incremental_evidence_20260914')
    args = parser.parse_args()
    nodes, edges = ROOT/'datasets/nodes.parquet', ROOT/'datasets/edges.parquet'
    inputs = [nodes, edges, args.source/'metadata.csv']
    original = json.loads((args.source/'manifest.json').read_text(encoding='utf-8'))
    for path, key in ((nodes,'nodes_sha256'),(edges,'edges_sha256')):
        if digest(path) != original['resources'][key]:
            archived = ROOT/'archive'/f'{path.stem}_edited.parquet'
            if not archived.exists() or digest(archived) != original['resources'][key]:
                raise ValueError(f'KG version differs from the frozen benchmark: {path}')
            if key == 'nodes_sha256':
                nodes = archived
            else:
                edges = archived
    inputs = [nodes, edges, args.source/'metadata.csv']
    metadata = pd.read_csv(args.source/'metadata.csv').set_index('Drug_ID')
    assert metadata.index.is_unique
    print('Streaming KG evidence for the assigned disease contexts...', flush=True)
    graph, priors, _ = stream_graph(str(nodes), str(edges), .01,
                                   disease=metadata.Indications.dropna().unique().tolist())
    del graph
    all_scores, metrics, audit, excluded = [], [], [], []
    for dataset in ('Lysate', 'Cell'):
        path = args.source/f'Benchmark_Public_PISA_{dataset.lower()}'/'Benchmark_Candidates_With_Consensus_Metrics.csv'
        inputs.append(path)
        frame = pd.read_csv(path)
        assert not frame.duplicated(['Drug_ID','Gene']).any()
        for drug, group in frame.groupby('Drug_ID', sort=True):
            group = group.copy()
            labels = group.Is_True_Target.to_numpy()
            assert np.isin(labels, [0,1]).all()
            labels = labels.astype(bool)
            if not labels.any() or labels.all():
                excluded.append(dict(Dataset=dataset,Drug_ID=drug,
                    reason='No positive candidate' if not labels.any() else 'No background candidate'))
                continue
            disease = metadata.loc[drug, 'Indications']
            key = normalize_disease_key(disease)
            if key not in priors:
                raise ValueError(f'Unmatched disease context: {drug}: {disease}')
            direct = priors[key]
            group['Dataset'] = dataset
            group['Assigned_Disease_Context'] = disease
            group['Disease_Association_Score'] = [direct.get(normalize_gene_key(g),0.0) for g in group.Gene]
            out = incremental_evidence_scores(group)
            error = float(np.max(np.abs(out.TIDPC_Recomputed_Score-out.TIDPC_Score)))
            if error > 1e-12:
                raise ValueError(f'TIDPC regression: {drug}: {error}')
            old_auc = auc(labels, group.TIDPC_Score.to_numpy())
            audit.append(dict(Dataset=dataset,Drug_ID=drug,N_Candidates=len(out),
                N_Targets=int(labels.sum()),N_Direct_Disease_Edges=int((out.Disease_Association_Score>0).sum()),
                Max_TIDPC_Score_Error=error))
            for method, column in METHODS.items():
                scores = out[column].to_numpy()
                ranks = rankdata(-scores, method='average')
                out[column.replace('_Score','_Rank')] = ranks
                value = auc(labels,scores)
                if method == 'TIDPC':
                    assert abs(value-old_auc) < 1e-12
                record = dict(Dataset=dataset,Drug_ID=drug,Compound=group.Compound.iloc[0],
                    Method=method,N_Candidates=len(out),N_Targets=int(labels.sum()),AUC=value)
                for k in (1,2,3,5,10,15,20,30,40,50):
                    hits = int((ranks[labels] <= k).sum())
                    record[f'Hit@{k}'] = int(hits>0)
                    record[f'Recall@{k}'] = hits/int(labels.sum())
                metrics.append(record)
            all_scores.append(out)
        print(f'{dataset}: {sum(r["Dataset"]==dataset for r in audit)} evaluable compounds recomputed',flush=True)
    scores = pd.concat(all_scores,ignore_index=True)
    values = pd.DataFrame(metrics)
    counts = values.groupby('Dataset').Drug_ID.nunique().to_dict()
    assert counts == {'Cell':66,'Lysate':50}, counts
    args.output.mkdir(parents=True,exist_ok=True)
    scores.to_parquet(args.output/'candidate_scores.parquet',index=False)
    values.to_parquet(args.output/'compound_metrics.parquet',index=False)
    pd.DataFrame(audit).to_parquet(args.output/'component_audit.parquet',index=False)
    summary = values.groupby(['Dataset','Method'],sort=False).agg(
        N=('Drug_ID','size'),Median_AUC=('AUC','median'),Hit_at_10=('Hit@10','mean'),Recall_at_10=('Recall@10','mean')).reset_index()
    (args.output/'summary.json').write_text(summary.to_json(orient='records',indent=2),encoding='utf-8')
    manifest = dict(methods=METHODS,compound_counts=counts,candidate_rows=len(scores),
        excluded_non_evaluable_compounds=excluded,
        max_tidpc_score_error=max(r['Max_TIDPC_Score_Error'] for r in audit),
        inputs={str(p.relative_to(ROOT)):digest(p) for p in inputs},
        definitions={'thermal':'minmax(P_Val); P_Val is already -log10(raw P)',
        'ppi':'minmax(HitPPI_PageRank); already ln(1+1000*pi), do not transform again',
        'disease':'minmax(native positive evidence_score); absent edge=0; aliases/duplicates=max',
        'fusion':'Equal mean of thermal and selected network/direct-disease component',
        'constant_component':'0.5 for all candidates; no differential evidence',
        'metrics':'AUC gives half credit to ties; Hit/Recall use average rank <= K; compound-level means',
        'scope':'Frozen candidate pools and labels; no changes to full TIDPC, original data, random controls or figures'})
    (args.output/'verification.json').write_text(json.dumps(manifest,indent=2),encoding='utf-8')
    print(summary.to_string(index=False))
    print(f'Output: {args.output}',flush=True)

if __name__ == '__main__':
    main()
