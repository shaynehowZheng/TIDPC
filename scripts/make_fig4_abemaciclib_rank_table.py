"""Standalone manuscript table; no manuscript edits."""
from pathlib import Path
import sys,json,hashlib
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from src.tidpc.ranking import add_tidpc_consensus_rank_for_drug
OUT=ROOT/'results/figures/fig4'
path=ROOT/'results/unsupervised_analysis/Abemaciclib/Abemaciclib_Candidates_Rank.csv'
raw=pd.read_csv(path,float_precision='round_trip')
f=add_tidpc_consensus_rank_for_drug(raw,mode='normalized_mean',thermal_basis='adjusted')
for score,rank in [('Abs_FC','FC_Rank'),('log10_adjp','P_Rank'),('HitPPI_PageRank','HitPPI_Rank'),('Degree_Normalized','Degree_Rank')]:
    ranks=f[score].rank(ascending=False,method='min')
    assert np.array_equal(ranks,f[rank]),rank
assert np.array_equal(f.TIDPC_Rank,raw.TIDPC_Rank)
t=f[f.Is_True_Target.eq(1)].sort_values(['TIDPC_Rank','Gene'])
assert len(t)==8 and len(f)==150
mapping={'Gene':'Target','FC_Rank':'Thermal effect','P_Rank':'Thermal adjusted P','HitPPI_Rank':'PPI PageRank','Degree_Rank':'Network degree','TIDPC_Rank':'TIDPC'}
table=t[list(mapping)].rename(columns=mapping)
for c in table.columns[1:]:table[c]=table[c].astype(int)
stem=OUT/'Table_Abemaciclib_annotated_target_ranks'
table.to_csv(stem.with_suffix('.csv'),index=False,encoding='utf-8-sig')
note='Ranks are among all 150 candidate proteins, not among the eight targets. Lower ranks are better. Coral-red values mark the best (minimum) rank within each target, including all ties. Ties use competition ranking (minimum occupied rank). Thermal effect ranks absolute log2 fold change; Thermal adjusted P ranks decreasing −log10(adjusted P). TIDPC equally integrates min–max-normalised thermal adjusted-P evidence and disease-weighted PageRank. These eight proteins are the responsive, retained annotated targets; other annotated targets outside the candidate pool are not included. Assigned disease context: breast cancer.'
md='# Ranking of eight annotated Abemaciclib targets across four baselines and TIDPC\n\n'
md+='| '+' | '.join(c.replace('|',r'\|') for c in table.columns)+' |\n|'+ '|'.join(['---']+['---:']*5)+'|\n'
for r in table.itertuples(index=False,name=None):
    best=min(r[1:])
    cells=[r[0]]+[f'<span style="color:#BC7068"><strong>{v}</strong></span>' if v==best else str(v) for v in r[1:]]
    md+='| '+' | '.join(cells)+' |\n'
md+='\n'+note+'\n\nSource: results/unsupervised_analysis/Abemaciclib/Abemaciclib_Candidates_Rank.csv.\n'
stem.with_suffix('.md').write_text(md,encoding='utf-8')
plt.rcParams.update({'font.family':'Arial','svg.fonttype':'none','pdf.fonttype':42})
fig,ax=plt.subplots(figsize=(7.2,2.65));ax.axis('off')
fig.subplots_adjust(left=.025,right=.975,bottom=.08,top=.88)
fig.text(.025,.96,'Annotated Abemaciclib targets: ranking comparison',fontsize=10,fontweight='bold',va='top')
labels=['Target','Thermal effect','Thermal\nadjusted P','PPI PageRank','Network degree','TIDPC']
tb=ax.table(cellText=table.values,colLabels=labels,cellLoc='center',bbox=[0,0,1,1],colWidths=[.15,.16,.18,.18,.18,.15])
tb.auto_set_font_size(False);tb.set_fontsize(8)
for (r,c),cell in tb.get_celld().items():
    cell.set_linewidth(.35);cell.set_edgecolor('#D8DFE3')
    cell.set_facecolor('#F1F4F5' if r==0 else 'white')
    if r==0:cell.set_text_props(weight='bold');cell.set_height(cell.get_height()*1.5)
    if c==5:cell.set_facecolor('#E2EFEB' if r==0 else '#F0F7F5')
    if c==0:cell.set_text_props(ha='left')
    if r>0 and c>0 and table.iloc[r-1,c]==table.iloc[r-1,1:].min():
        cell.set_text_props(color='#BC7068',weight='bold')
for ext in ['svg','pdf','png']:fig.savefig(stem.with_suffix('.'+ext),dpi=400)
plt.close(fig)
stem.with_suffix('.json').write_text(json.dumps({'source':str(path),'sha256':hashlib.sha256(path.read_bytes()).hexdigest(),'candidate_count':len(f),'target_count':len(t),'all_ranks_verified':True,'notes':note},indent=2),encoding='utf-8')
print(table.to_string(index=False))
