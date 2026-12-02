"""Disease-layer ablation and random-context controls on frozen candidate pools."""
import sys,json,hashlib
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from src.tidpc.ranking import _minmax_normalize_higher_better as norm
from recompute_incremental_evidence import auc
from plot_fig3_evidence import compare,bh,network
from plot_fig3_random import box,arrow,schematic
import figure_palette as p
OUT=ROOT/'results/figures/fig3'

def clean_network(ax,cx,cy,disease=True,label='D',disease_color=None):
    from matplotlib.patches import Circle
    xy=np.array([[-.12,.07],[.03,.11],[.13,.01],[-.02,-.09],[-.15,-.06]])*.85+[cx,cy]
    for i,j in [(0,1),(1,2),(2,3),(3,4),(4,0),(0,3)]:
        ax.plot(*xy[[i,j]].T,color='#A4AFB5',lw=.8,zorder=1)
    if disease:
        disease_color=p.TIDPC if disease_color is None else disease_color
        d=np.array([cx+.19,cy+.15-.034])
        for i in np.argsort(np.linalg.norm(xy-d,axis=1))[:2]:
            ax.plot([xy[i,0],d[0]],[xy[i,1],d[1]],color=disease_color,lw=.8,ls='--',zorder=1)
        # Opaque pastel fill masks every underlying edge; keep disease on top.
        fill=.23*np.array(matplotlib.colors.to_rgb(disease_color))+.77
        ax.add_patch(Circle(d,.034,facecolor=fill,edgecolor=disease_color,lw=.8,zorder=10))
        ax.text(*d,label,ha='center',va='center',fontsize=5.4,zorder=11)
    for point in xy:
        ax.add_patch(Circle(point,.022,facecolor=p.THERMAL_LIGHT,edgecolor=p.THERMAL_P,lw=.8,zorder=3))

def random_schematic(ax):
    ax.set(xlim=(0,1),ylim=(0,1));ax.axis('off')
    box(ax,.08,.84,.84,.12,'Same thermal-response candidates',p.THERMAL_P,6.6)
    for cx,assigned in [(.24,True),(.74,False)]:
        arrow(ax,(.5,.83),(cx,.76))
        ax.text(cx,.73,'Assigned disease' if assigned else 'Random diseases',ha='center',fontsize=6.4,color=p.INK)
        clean_network(ax,cx-.025,.54,True,'D' if assigned else 'Dᵣ',p.TIDPC if assigned else p.DEGREE)
        arrow(ax,(cx,.42),(cx,.31))
        ax.text(cx+.035,.365,'TIDPC' if assigned else 'TIDPC × 50',ha='left',va='center',fontsize=6,
                color=p.TIDPC if assigned else p.DEGREE,zorder=12)
        box(ax,cx-.21,.14,.42,.16,'AUROC' if assigned else 'Mean random AUROC',p.TIDPC if assigned else p.DEGREE,5.9)
    ax.text(.5,.055,'Compare paired compound-level AUROCs',ha='center',fontsize=6.5,color=p.INK)

def compute():
    raw=pd.read_csv(ROOT/'results/benchmark_adjusted_p_20260920/fig3_random/Random_Disease_Control_AUC_ByTask.csv')
    raw.to_parquet(OUT/"Fig3_random_all_runs.parquet",index=False)
    records=[];scores=[];checks=[]
    for dataset,n in [('Lysate',50),('Cell',66)]:
        path=ROOT/f'results/benchmark_adjusted_p_20260920/Benchmark_Public_PISA_{dataset.lower()}/Benchmark_Candidates_With_Consensus_Metrics.csv'
        frame=pd.read_csv(path)
        count=0
        for drug,g in frame.groupby('Drug_ID',sort=True):
            y=g.Is_True_Target.to_numpy().astype(bool)
            if not y.any() or y.all():continue
            count+=1
            thermal=norm(g.log10_adjp);ppi=norm(g.HitPPI_PageRank);dwpr=norm(g.DiseaseWeighted_PageRank)
            baseline=(thermal+ppi)/2;tidpc=(thermal+dwpr)/2
            assert np.isfinite(baseline).all() and np.isfinite(tidpc).all()
            error=float(np.max(np.abs(tidpc-g.TIDPC_Score)))
            assert error<1e-12
            controls=raw[raw.Drug_ID.eq(drug)]
            random=controls[controls.Condition.eq('Random Disease')]
            assigned=controls[controls.Condition.eq('True Disease')]
            assert len(random)==50 and len(assigned)==1 and random.Disease_Context.nunique()==50
            assert controls.N_Candidates.eq(len(g)).all() and controls.N_Positive.eq(y.sum()).all()
            actual=auc(y,tidpc.to_numpy())
            assert abs(actual-assigned.TIDPC_ROC_AUC.iloc[0])<1e-12
            records.append(dict(Dataset=dataset,Drug_ID=drug,Compound=g.Compound.iloc[0],
                N_Candidates=len(g),N_Targets=int(y.sum()),Thermal_PPI_AUROC=auc(y,baseline.to_numpy()),
                TIDPC_AUROC=actual,Random_mean_AUROC=float(random.TIDPC_ROC_AUC.mean())))
            scores.append(g[['Drug_ID','Gene','Is_True_Target','P_Val','log10_adjp','HitPPI_PageRank','DiseaseWeighted_PageRank']].assign(
                Dataset=dataset,Thermal_normalized=thermal,PPI_normalized=ppi,DWPR_normalized=dwpr,
                Thermal_PPI_score=baseline,TIDPC_score=tidpc))
            checks.append(error)
        assert count==n
    data=pd.DataFrame(records);tests=[]
    for evaluation,left in [('Disease-layer ablation','Thermal_PPI_AUROC'),('Random-disease controls','Random_mean_AUROC')]:
        rows=[]
        for dataset in ['Lysate','Cell']:
            g=data[data.Dataset.eq(dataset)]
            rows.append(dict(Evaluation=evaluation,Dataset=dataset,**compare(g[left],g.TIDPC_AUROC,'greater')))
        for row,q in zip(rows,bh([r['P'] for r in rows])):row['Q']=float(q)
        tests.extend(rows)
    data.to_csv(OUT/'Fig3_compound_source.csv',index=False)
    pd.concat(scores).to_parquet(OUT/'Fig3_disease_ablation_candidate_scores.parquet',index=False)
    (OUT/'Fig3_disease_ablation_statistics.json').write_text(json.dumps(tests,indent=2))
    (OUT/'Fig3_disease_ablation_verification.json').write_text(json.dumps(dict(
        max_tidpc_score_error=max(checks),counts=data.groupby('Dataset').size().to_dict(),
        thermal='minmax(-log10(adjusted P)); matches adjusted-P benchmark',
        network='minmax(exported ln(1+1000*PageRank)); no second log transform',
        fusion='0.5 thermal + 0.5 network; constant components=0.5',
        scope='Recompute fusion from frozen PageRank components; no graph or label changes',
        random_control='Same 50 disease contexts, recomputed adjusted-P fusion; mean for inference'),indent=2))
    return data,tests

def ablation_schematic(ax):
    ax.set(xlim=(0,1),ylim=(0,1));ax.axis('off')
    box(ax,.08,.84,.84,.12,'Same thermal-response candidates',p.THERMAL_P,6.6)
    for cx,disease in [(.24,False),(.74,True)]:
        arrow(ax,(.5,.83),(cx,.75))
        ax.text(cx,.72,'With disease' if disease else 'Without disease',ha='center',fontsize=6.4,color=p.INK)
        clean_network(ax,cx-.025,.58,disease)
        ax.text(cx,.43,'DWPR' if disease else 'PPI PageRank',ha='center',fontsize=6.5,color=p.INK)
        arrow(ax,(cx,.415),(cx,.34))
        box(ax,cx-.21,.20,.42,.14,'½ thermal adj.p\n+ ½ DWPR' if disease else '½ thermal adj.p\n+ ½ PPI PageRank',p.TIDPC if disease else p.DEGREE,6.5)
        arrow(ax,(cx,.19),(cx,.115))
        ax.text(cx,.08,'TIDPC' if disease else 'Thermal + PPI',ha='center',va='center',fontsize=6.8,
                fontweight='bold',color=p.TIDPC if disease else p.INK)

def paired_panel(ax,g,left,labels,test):
    arrays=[g[left].to_numpy(),g.TIDPC_AUROC.to_numpy()]
    rng=np.random.default_rng(42)
    jitter=rng.uniform(-.16,.16,len(g))
    for offset,a,b in zip(jitter,*arrays):
        ax.plot([offset,1+offset],[a,b],color='#AAB4BA',alpha=.24,lw=.45,zorder=1)
    for x,v,c in zip([0,1],arrays,[p.DEGREE,p.TIDPC]):
        ax.boxplot(v,positions=[x],widths=.5,patch_artist=True,showfliers=False,
            boxprops=dict(facecolor=matplotlib.colors.to_rgba(c,.23),edgecolor=c,lw=1),
            medianprops=dict(color=p.INK,lw=1.25),whiskerprops=dict(color=c,lw=.8),capprops=dict(color=c,lw=.8))
        ax.scatter(x+jitter,v,s=8,color=c,alpha=.55,edgecolors='white',linewidths=.2,zorder=3)
    # Cohort-specific continuous scale; lower range occupies 10% of height.
    split=.8 if g.Dataset.iloc[0]=='Lysate' else .5
    upper=1.02
    def forward(v):
        v=np.asarray(v);return np.where(v<=split,v*.1/split,.1+(v-split)*.9/(upper-split))
    def inverse(v):
        v=np.asarray(v);return np.where(v<=.1,v*split/.1,split+(v-.1)*(upper-split)/.9)
    ax.set_yscale('function',functions=(forward,inverse))
    ticks=[0,.8,.85,.9,.95,1] if split==.8 else [0,.5,.6,.7,.8,.9,1]
    ax.set(xlim=(-.5,1.5),ylim=(0,upper),yticks=ticks,ylabel='AUROC')
    ax.set_yticklabels([f'{v:g}' if v!=1 else '1.0' for v in ticks])
    ax.set_xticks([0,1],labels)
    ax.set_title(f'{g.Dataset.iloc[0]} | {len(g)} compounds',fontsize=8,fontweight='bold',pad=18)
    ax.spines[['right','top']].set_visible(False);ax.spines['left'].set_bounds(0,upper)
    # Double slash identifies the scale transition, not an omitted data range.
    ax.plot([-.018,.018],[.085,.105],transform=ax.transAxes,color=p.INK,lw=.8,clip_on=False,zorder=8)
    ax.plot([-.018,.018],[.10,.12],transform=ax.transAxes,color=p.INK,lw=.8,clip_on=False,zorder=8)
    ax.tick_params(length=2,labelsize=6.5)
    ax.axhline(.5,color='#BEC6CD',ls='--',lw=.55,zorder=0)
    ax.grid(axis='y',color='#E3E7EA',lw=.45);ax.set_axisbelow(True)
    ax.plot([0,0,1,1],[1.025,1.045,1.045,1.025],color='#6B7880',lw=.7,transform=ax.get_xaxis_transform(),clip_on=False)
    ax.text(.5,1.075,f"Paired q = {test['Q']:.2g}",ha='center',fontsize=6.4,transform=ax.get_xaxis_transform(),clip_on=False)

def main():
    OUT.mkdir(parents=True,exist_ok=True)
    data,tests=compute()
    plt.rcParams.update({'font.family':'Arial','font.size':7,'svg.fonttype':'none','pdf.fonttype':42})
    fig=plt.figure(figsize=(183/25.4,153/25.4))
    for r,(title,left,labels) in enumerate([
        ('Disease-layer ablation','Thermal_PPI_AUROC',['Thermal + PPI','TIDPC']),
        ('Random-disease controls','Random_mean_AUROC',['Random','Assigned'])]):
        bottom=.56 if r==0 else .085
        fig.text(.5,.965 if r==0 else .485,title,ha='center',fontsize=9,fontweight='bold',color=p.INK)
        a=fig.add_axes([.025,bottom-.025,.365,.37])
        if r==0:ablation_schematic(a)
        else:random_schematic(a)
        a.text(0,1.01,'a' if r==0 else 'd',fontsize=10,fontweight='bold',transform=a.transAxes)
        for j,dataset in enumerate(['Lysate','Cell']):
            ax=fig.add_axes([.475+.275*j,bottom,.225,.33])
            g=data[data.Dataset.eq(dataset)]
            paired_panel(ax,g,left,labels,tests[r*2+j])
            ax.text(-.2,1.065,'bcef'[r*2+j],transform=ax.transAxes,fontsize=10,fontweight='bold')
    fig.add_artist(Line2D([.025,.98],[.515,.515],transform=fig.transFigure,color='#D9E0E4',lw=.7))
    for ext in ['svg','pdf','png']:fig.savefig(OUT/f'Fig3_ablation_random_disease.{ext}',dpi=450)
    plt.close(fig)
    f=plt.figure(figsize=(67/25.4,57/25.4));ablation_schematic(f.add_axes([0,0,1,1]))
    f.savefig(OUT/'Fig3_disease_ablation_schematic.svg');plt.close(f)
    f=plt.figure(figsize=(67/25.4,57/25.4));random_schematic(f.add_axes([0,0,1,1]))
    f.savefig(OUT/'Fig3_random_disease_schematic.svg')
    f.savefig(OUT/'Fig3_random_disease_schematic.png',dpi=300);plt.close(f)
    (OUT/'Fig3_random_statistics.json').write_text(json.dumps([t for t in tests if t['Evaluation']=='Random-disease controls'],indent=2))
    (OUT/'Fig3_legend.md').write_text('''**Fig. 3 | Contribution of disease context to TIDPC prioritisation.**

**a,** Disease-layer ablation. A disease-agnostic variant equally integrates thermal adjusted-P evidence and PPI-only PageRank (Thermal + PPI PageRank). TIDPC equally integrates the same thermal evidence and disease-weighted PageRank (DWPR). Candidate proteins, annotations and underlying PPI evidence are held fixed; disease information modifies the network component rather than adding a third fusion term. The networks shown are schematic. **b,c,** Paired compound-level AUROC for the disease-agnostic variant and TIDPC in lysates (n = 50) and cells (n = 66).

**d,** Random-disease control design. Each compound is analysed with its assigned disease and 50 random diseases while retaining candidate proteins, thermal evidence and PPI evidence. **e,f,** Paired TIDPC AUROC for the mean of 50 random contexts and the assigned context in lysates and cells, respectively.

Points represent compounds; grey lines join paired observations. Boxes show interquartile ranges and medians, with whiskers extending to observations within 1.5 times the interquartile range. All four quantitative panels use a continuous piecewise-linear y-axis from 0 to 1.02. In lysate panels b,e, 0–0.8 occupies 10% of the height and 0.8–1.02 occupies 90%; in cell panels c,f, 0–0.5 occupies 10% and 0.5–1.02 occupies 90%. Double slashes mark the corresponding scale transitions; no data range is omitted. The 1.02 endpoint is unlabelled. Values above 1 are display headroom only. No duplicate outlier markers are drawn. Dashed lines mark AUROC = 0.5. One-sided paired Wilcoxon tests favour TIDPC in b,c and the assigned context in e,f. Differences are rounded to 12 decimals before testing. Benjamini–Hochberg correction covers the two datasets separately within each evaluation; q values are displayed. Random contexts are not independent biological replicates.

The thermal component is min–max-normalised −log10(adjusted P), matching the adjusted-P benchmark. Both network components use min–max-normalised ln(1 + 1000 × PageRank); exported log-transformed values are not transformed a second time. Components are fused with fixed 0.5/0.5 weights; constant components receive 0.5. Full TIDPC scores reproduce the adjusted-P benchmark within 10⁻¹². Random contexts use the original disease assignments and KG snapshot, with recomputed adjusted-P fusion. Before replacement of the thermal component, each rebuilt random-context AUROC is checked against the original raw-P result.

Sources: Fig3_compound_source.csv; Fig3_disease_ablation_candidate_scores.parquet; Fig3_disease_ablation_statistics.json; Fig3_disease_ablation_verification.json. Random runs are retained in Fig3_random_all_runs.parquet.

''',encoding='utf-8')
    print(json.dumps(tests,indent=2))

if __name__=='__main__':main()
