"""Draw a disease-contextualised core from saved ranks and the scoring KG.
Example: python scripts/plot_disease_core_network.py --compound Abemaciclib
"""
from pathlib import Path
import argparse,json,sys,hashlib,tempfile
import pyarrow as pa
import pyarrow.dataset as ds
import pyarrow.parquet as pq
import numpy as np
import pandas as pd
import networkx as nx
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from src.tidpc.kg import load_kg_from_parquet,build_disease_protein_score_lookup,normalize_disease_key,normalize_gene_key,_node_record
from src.tidpc.resources_legacy import prepare_weighted_kg_edges

def core_nodes(g,top,max_hops,max_connectors):
    """Deterministic greedy connector forest, restricted to measured candidates."""
    paths=[]
    for i,u in enumerate(sorted(top)):
        shortest=nx.single_source_shortest_path(g,u,cutoff=max_hops)
        for v in sorted(top)[i+1:]:
            if v in shortest:paths.append(shortest[v])
    paths.sort(key=lambda p:(len(p),tuple(p)))
    forest=nx.utils.UnionFind(top);chosen=set(top)
    for path in paths:
        if forest[path[0]]==forest[path[-1]]:continue
        extra=set(path)-chosen
        if len((chosen|extra)-set(top))>max_connectors:continue
        chosen.update(extra);forest.union(*[v for v in path if v in top])
    return chosen

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--compound',required=True)
    ap.add_argument('--results-root',type=Path,default=ROOT/'results/unsupervised_analysis')
    ap.add_argument('--disease',help='Override assigned disease (otherwise read Unified_Compound_Metadata.csv)')
    ap.add_argument('--kg-nodes',type=Path,default=ROOT/'datasets/nodes.parquet')
    ap.add_argument('--kg-edges',type=Path,default=ROOT/'datasets/edges.parquet')
    ap.add_argument('--top-k',type=int,default=10)
    ap.add_argument('--max-hops',type=int,default=2)
    ap.add_argument('--max-connectors',type=int,default=6)
    ap.add_argument('--highlight',nargs='*',default=[],help='Candidate off-target symbols, interpreted only as display annotations')
    args=ap.parse_args()
    if Path(args.compound).name!=args.compound or args.compound in {'.','..'}:ap.error('compound must be a directory name')
    if args.top_k<1 or args.max_hops<1 or args.max_connectors<0:ap.error('Invalid core-selection parameters')
    folder=args.results_root/args.compound;rankfile=folder/f'{args.compound}_Candidates_Rank.csv'
    df=pd.read_csv(rankfile);required={'Gene','TIDPC_Rank','Is_True_Target'}
    if not required.issubset(df.columns):raise ValueError(f'Missing columns: {required-set(df.columns)}')
    df['Gene']=df.Gene.map(normalize_gene_key)
    if df.Gene.duplicated().any() or df.Gene.eq('').any():raise ValueError('Candidate symbols must be unique and nonempty')
    df['TIDPC_Rank']=pd.to_numeric(df.TIDPC_Rank,errors='raise')
    if not np.isfinite(df.TIDPC_Rank).all():raise ValueError('Nonfinite ranks')
    disease=args.disease
    if not disease:
        meta=pd.read_csv(args.results_root/'Unified_Compound_Metadata.csv')
        match=meta[meta.Drug_ID.eq(args.compound)]
        if len(match)!=1 or pd.isna(match.iloc[0].Indications):raise ValueError('Cannot resolve assigned disease; supply --disease')
        disease=str(match.iloc[0].Indications)
    print('Reading candidate-scoped knowledge graph...',flush=True)
    key=normalize_disease_key(disease)
    candidate=set(df.Gene)
    node_dataset=ds.dataset(str(args.kg_nodes),format='parquet')
    selected_rows=[]
    for batch in node_dataset.scanner(filter=ds.field('label').isin(['GEN','DIS']),columns=['id','label','properties'],batch_size=8192).to_batches():
        for row in batch.to_pylist():
            n=_node_record(row)
            if (n['type']=='protein' and normalize_gene_key(n['display']) in candidate) or (n['type']=='disease' and any(normalize_disease_key(alias)==key for alias in n['aliases'])):
                selected_rows.append(row)
    ids=[row['id'] for row in selected_rows]
    edge_dataset=ds.dataset(str(args.kg_edges),format='parquet')
    edge_table=edge_dataset.to_table(filter=ds.field('from').isin(ids)&ds.field('to').isin(ids))
    # Reuse the exact scoring loader after endpoint filtering. Preserve all
    # matching disease aliases, including the scoring lookup's max aggregation.
    with tempfile.TemporaryDirectory(prefix='tidpc_core_') as tmp:
        npth=Path(tmp)/'nodes.parquet';epth=Path(tmp)/'edges.parquet'
        pq.write_table(pa.Table.from_pylist(selected_rows,schema=node_dataset.schema),npth)
        pq.write_table(edge_table,epth)
        kg=load_kg_from_parquet(str(npth),str(epth))
    lookup=build_disease_protein_score_lookup(kg)
    if key not in lookup:raise ValueError(f'Disease not resolved in KG: {disease}')
    scores=lookup[key]
    weighted=prepare_weighted_kg_edges(kg)
    candidate=set(df.Gene);g=nx.Graph();g.add_nodes_from(sorted(candidate))
    ppi=weighted[weighted.relation.eq('protein_protein')]
    for row in ppi.itertuples(index=False):
        u,v=normalize_gene_key(row.x_name),normalize_gene_key(row.y_name)
        if u in candidate and v in candidate and u!=v:g.add_edge(u,v,score=float(row.score))
    top=set(df.loc[df.TIDPC_Rank<=args.top_k,'Gene'])
    if not top:raise ValueError('No proteins pass rank cutoff')
    selected=core_nodes(g,top,args.max_hops,args.max_connectors)
    core=g.subgraph(sorted(selected)).copy(); disease_id='__DISEASE__'
    # Disease-centred ring; optimise protein order for short PPI chords.
    order=sorted(selected);count=len(order)
    angles=np.linspace(np.pi/2,np.pi/2+2*np.pi,count,endpoint=False)
    ring=np.column_stack([np.cos(angles),np.sin(angles)])
    def layout_cost(seq):
        coords={node:ring[i] for i,node in enumerate(seq)}
        return sum(np.linalg.norm(coords[u]-coords[v]) for u,v in core.edges())
    rng=np.random.default_rng(42);best=layout_cost(order)
    for _ in range(2500):
        if count<2:break
        i,j=rng.choice(count,2,replace=False);trial=order.copy();trial[i],trial[j]=trial[j],trial[i]
        score=layout_cost(trial)
        if score<best-1e-9:order,best=trial,score
    pos={node:ring[i] for i,node in enumerate(order)}
    pos[disease_id]=np.array([0.,0.])
    edges=[dict(Source=u,Target=v,Relation='PPI',Score=d['score']) for u,v,d in sorted(core.edges(data=True))]
    for n in sorted(selected):
        score=float(scores.get(normalize_gene_key(n),0))
        if np.isfinite(score) and score>0:edges.append(dict(Source=disease_id,Target=n,Relation='disease-protein',Score=score))
    by=df.set_index('Gene');high={normalize_gene_key(x) for x in args.highlight}
    unknown=high-candidate
    if unknown:raise ValueError(f'Highlighted proteins not in candidates: {unknown}')
    plt.rcParams.update({'font.family':'Arial','font.size':8,'svg.fonttype':'none','pdf.fonttype':42})
    fig,ax=plt.subplots(figsize=(7.0,5.0));fig.subplots_adjust(left=.04,right=.96,top=.85,bottom=.16)
    ax.set_xlim(-1.55,1.55);ax.set_ylim(-1.4,1.4);ax.set_aspect('equal');ax.axis('off')
    for e in edges:
        xy=np.array([pos[e['Source']],pos[e['Target']]])
        dis=e['Relation']=='disease-protein'
        ax.plot(xy[:,0],xy[:,1],color='#7398BA' if dis else '#BAC4C9',ls='--' if dis else '-',lw=.85 if dis else 1,alpha=.65 if dis else .8,zorder=1)
    for n in sorted(selected):
        ann=bool(by.loc[n,'Is_True_Target']);color='#BC7068' if ann else '#287F83' if n in high else '#52616B'
        ax.scatter(*pos[n],s=260 if n in top else 175,facecolors='#F2DAD6' if ann else '#D7ECE8' if n in top else '#E4E8EB',edgecolors=color if ann or n in high else '#9EADB4',linewidths=1.2,zorder=3)
    ax.scatter(*pos[disease_id],s=1050,facecolors='#DCE8F2',edgecolors='#7398BA',lw=1.5,zorder=4)
    ax.text(*pos[disease_id],'D',ha='center',va='center',color='#466984',fontweight='bold',fontsize=13,zorder=5)
    ax.text(pos[disease_id][0],pos[disease_id][1]-.23,disease,ha='center',va='top',color='#466984',fontsize=9,zorder=5,wrap=True)
    # Transparent labels: score trial placements against node/label and edge collisions.
    fig.canvas.draw();renderer=fig.canvas.get_renderer();occupied=[]
    for n in sorted(selected,key=lambda n:(float(by.loc[n,'TIDPC_Rank']),n)):
        ann=bool(by.loc[n,'Is_True_Target']);color='#BC7068' if ann else '#287F83' if n in high else '#394953'
        trials=[]
        for dx,dy in [(12,10),(-12,10),(12,-10),(-12,-10),(0,16),(0,-16),(22,0),(-22,0),(22,18),(-22,18)]:
            t=ax.annotate(n,pos[n],xytext=(dx,dy),textcoords='offset points',ha='left' if dx>0 else 'right' if dx<0 else 'center',va='center',fontsize=8,color=color,zorder=6)
            box=t.get_window_extent(renderer).expanded(1.08,1.25)
            cost=sum(box.overlaps(b) for b in occupied)*100
            for m,xy in pos.items():
                pt=ax.transData.transform(xy)
                if box.x0-10<pt[0]<box.x1+10 and box.y0-10<pt[1]<box.y1+10:cost+=50
            for e in edges:
                pts=ax.transData.transform(np.linspace(pos[e['Source']],pos[e['Target']],30))
                cost+=np.sum((pts[:,0]>box.x0)&(pts[:,0]<box.x1)&(pts[:,1]>box.y0)&(pts[:,1]<box.y1))
            trials.append((cost,dx,dy));t.remove()
        _,dx,dy=min(trials,key=lambda q:q[0]);t=ax.annotate(n,pos[n],xytext=(dx,dy),textcoords='offset points',ha='left' if dx>0 else 'right' if dx<0 else 'center',va='center',fontsize=8,color=color,zorder=6)
        occupied.append(t.get_window_extent(renderer).expanded(1.08,1.25))
    fig.suptitle(f'{args.compound}: disease-contextualised core network',fontsize=12,fontweight='bold',y=.95)
    handles=[Line2D([],[],marker='o',ls='',mfc='#D7ECE8',mec='#9EADB4',label=f'Top {args.top_k}'),Line2D([],[],marker='o',ls='',mfc='#E4E8EB',mec='#9EADB4',label='Connector'),Line2D([],[],marker='o',ls='',mfc='#F2DAD6',mec='#BC7068',label='Annotated target'),Line2D([],[],color='#BAC4C9',label='PPI'),Line2D([],[],color='#7398BA',ls='--',label='Disease association')]
    if high:handles.append(Line2D([],[],marker='o',ls='',mfc='#D7ECE8',mec='#287F83',label='Candidate off-target'))
    fig.legend(handles=handles,loc='lower center',ncol=3,frameon=False,fontsize=8,bbox_to_anchor=(.5,.02))
    prefix=folder/f'{args.compound}_Disease_Context_Core_Subnetwork'
    for ext in ['svg','png','tiff']:
        kwargs={'pil_kwargs':{'compression':'tiff_lzw'}} if ext=='tiff' else {}
        fig.savefig(str(prefix)+'.'+ext,dpi=400,**kwargs)
    plt.close(fig)
    records=[dict(Node=n,Label=n,Type='protein',Role='top-ranked' if n in top else 'connector',TIDPC_Rank=float(by.loc[n,'TIDPC_Rank']),Annotated_target=bool(by.loc[n,'Is_True_Target']),Disease_score=float(scores.get(n,0)),X=pos[n][0],Y=pos[n][1]) for n in sorted(selected)]
    records.append(dict(Node=disease_id,Label=disease,Type='disease',Role='context',X=pos[disease_id][0],Y=pos[disease_id][1]))
    pd.DataFrame(records).to_csv(str(prefix)+'_Nodes.csv',index=False)
    pd.DataFrame(edges,columns=['Source','Target','Relation','Score']).to_csv(str(prefix)+'_Edges.csv',index=False)
    pd.DataFrame(records)[['Node','X','Y']].to_csv(str(prefix)+'_Layout_Positions.csv',index=False)
    report=dict(compound=args.compound,disease=disease,candidate_count=len(candidate),top_rank_cutoff=args.top_k,top_count=len(top),connectors=sorted(selected-top),displayed_proteins=len(selected),ppi_edges=core.number_of_edges(),disease_edges=sum(e['Relation']=='disease-protein' for e in edges),max_hops=args.max_hops,max_connectors=args.max_connectors,selection='Top-rank threshold includes ties; deterministic greedy shortest-path forest within candidate proteins; all induced PPI and positive disease associations retained. No self-loops.',interpretation='Local display, not the full scoring network. Scores and ranks are not recomputed. Annotations only affect styling.',candidate_sha256=hashlib.sha256(rankfile.read_bytes()).hexdigest(),kg_paths=[str(args.kg_nodes),str(args.kg_edges)])
    Path(str(prefix)+'_QA.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
    assert selected<=candidate and top<=selected
    print(json.dumps(report,indent=2),flush=True)
if __name__=='__main__':main()
