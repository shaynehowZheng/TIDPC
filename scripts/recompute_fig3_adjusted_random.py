"""Rebuild frozen random contexts; verify old AUROC before adjusted-P fusion."""
import sys,json,hashlib
from pathlib import Path
import numpy as np
import pandas as pd
import networkx as nx
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from src.tidpc.streaming_resources import stream_graph
from src.tidpc.kg import normalize_gene_key,normalize_disease_key
from src.tidpc.ranking import _minmax_normalize_higher_better as norm
from recompute_incremental_evidence import auc
OUT=ROOT/'results/benchmark_adjusted_p_20260920/fig3_random'

def main():
    OUT.mkdir(parents=True,exist_ok=True)
    source=ROOT/'results/tidpc_public_20260909'
    manifest=json.loads((source/'manifest.json').read_text())
    paths=[]
    for name in ['nodes','edges']:
        path=ROOT/f'archive/{name}_edited.parquet'
        assert hashlib.sha256(path.read_bytes()).hexdigest()==manifest['resources'][f'{name}_sha256']
        paths.append(path)
    raw=pd.read_csv(source/'Random_Disease_Control_AUC_ByTask.csv')
    graph,priors,_=stream_graph(str(paths[0]),str(paths[1]),.01,disease=raw.Disease_Context.unique().tolist())
    rows=[];max_error=0
    for dataset in ['Lysate','Cell']:
        candidates=pd.read_csv(source/f'Benchmark_Public_PISA_{dataset.lower()}/Benchmark_Candidates_With_Consensus_Metrics.csv')
        for j,(drug,g) in enumerate(candidates.groupby('Drug_ID')):
            labels=g.Is_True_Target.to_numpy().astype(bool)
            if not labels.any() or labels.all():continue
            g=g.sort_values('Gene');genes=g.Gene.tolist();labels=g.Is_True_Target.to_numpy().astype(bool)
            ppi=nx.Graph();ppi.add_nodes_from(genes)
            for u,v,w,_ in graph.iter_ppi_edges_within(genes):
                ppi.add_edge(u,v,score=w if np.isfinite(w) and w>0 else 1.)
            for r in raw[raw.Drug_ID.eq(drug)].itertuples():
                net=ppi.copy();net.add_node(r.Disease_Context)
                prior=priors[normalize_disease_key(r.Disease_Context)]
                links=0
                for gene in genes:
                    w=prior.get(normalize_gene_key(gene),0)
                    if w>0:net.add_edge(r.Disease_Context,gene,score=w);links+=1
                pr=nx.pagerank(net,weight='score',alpha=.85,max_iter=1000,tol=1e-12)
                network=norm(pd.Series(np.log1p(1000*np.array([pr[x] for x in genes])))).to_numpy()
                old=auc(labels,(norm(g.P_Val).to_numpy()+network)/2)
                err=abs(old-r.TIDPC_ROC_AUC);max_error=max(max_error,err)
                assert err<1e-10,(drug,r.Disease_Context,err)
                value=auc(labels,(norm(g.log10_adjp).to_numpy()+network)/2)
                rows.append(dict(Dataset=dataset,Drug_ID=drug,Condition=r.Condition,Disease_Context=r.Disease_Context,
                    N_Candidates=len(g),N_Positive=int(labels.sum()),N_Disease_Edges=links,
                    Raw_P_AUROC=old,TIDPC_ROC_AUC=value))
            if j%10==0:print(dataset,j,'completed',flush=True)
    pd.DataFrame(rows).to_csv(OUT/'Random_Disease_Control_AUC_ByTask.csv',index=False)
    (OUT/'verification.json').write_text(json.dumps(dict(n_runs=len(rows),max_raw_auc_error=max_error,
        thermal='minmax(log10_adjp)',contexts='Same diseases as frozen control',kg_hashes=manifest['resources']),indent=2))
    print('COMPLETE',len(rows),max_error,flush=True)

if __name__=='__main__':main()
