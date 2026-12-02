"""Figure 3: evidence configurations and assigned/random disease contexts."""
import sys
import json
import shutil
from pathlib import Path
from itertools import combinations
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Circle, FancyArrowPatch
from matplotlib.lines import Line2D
from scipy.stats import wilcoxon

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'scripts'))
import figure_palette as palette

METHODS=['Thermal','Thermal + PPI','Thermal + Disease','TIDPC']
COLORS=[palette.THERMAL_P,palette.HIT_PPI,palette.DEGREE,palette.TIDPC]
OUT=ROOT/'results/figures/fig3'
DATA=ROOT/'results/incremental_evidence_20260914'

def bh(values):
    p=np.array(values); order=np.argsort(p)
    q=np.minimum.accumulate((p[order]*len(p)/np.arange(1,len(p)+1))[::-1])[::-1]
    out=np.empty_like(q);out[order]=np.minimum(q,1);return out

def compare(a,b,alternative):
    delta=np.round(np.asarray(b)-np.asarray(a),12)
    p=1. if not np.any(delta) else float(wilcoxon(delta,zero_method='wilcox',alternative=alternative,method='auto').pvalue)
    return dict(N=len(delta),P=p,Median_delta=float(np.median(np.asarray(b)-np.asarray(a))),
                N_right_higher=int((delta>0).sum()),N_ties=int((delta==0).sum()),Alternative=alternative)

def sources():
    metrics=pd.read_parquet(DATA/'compound_metrics.parquet')
    raw=pd.read_csv(ROOT/'results/tidpc_public_20260909/Random_Disease_Control_AUC_ByTask.csv')
    results={}; tests=[]; pairs=[]
    for dataset,n in [('Lysate',50),('Cell',66)]:
        table=metrics[metrics.Dataset.eq(dataset)].pivot(index='Drug_ID',columns='Method',values='AUC')[METHODS]
        assert table.shape==(n,4) and np.isfinite(table).all().all()
        start=len(tests)
        for left,right in combinations(METHODS,2):
            tests.append(dict(Evaluation='Evidence integration',Dataset=dataset,Left=left,Right=right,
                              **compare(table[left],table[right],'two-sided')))
        for row,q in zip(tests[start:],bh([r['P'] for r in tests[start:]])): row['Q']=float(q)
        matched=[]
        for drug in table.index:
            group=raw[raw.Drug_ID.eq(drug)]
            assigned=group[group.Condition.eq('True Disease')]
            random=group[group.Condition.eq('Random Disease')]
            assert len(assigned)==1 and len(random)==50
            assert group.N_Candidates.nunique()==1 and group.N_Positive.nunique()==1
            assert random.Disease_Context.nunique()==50
            a=float(assigned.TIDPC_ROC_AUC.iloc[0]);r=float(random.TIDPC_ROC_AUC.median())
            assert np.isfinite(random.TIDPC_ROC_AUC).all() and abs(a-table.loc[drug,'TIDPC'])<1e-12
            matched.append([r,a]);pairs.append(dict(Dataset=dataset,Drug_ID=drug,Random_median=r,Assigned=a))
        paired=np.array(matched)
        results[dataset]=(table,paired)
        tests.append(dict(Evaluation='Disease context',Dataset=dataset,Left='Random',Right='Assigned',
                          **compare(paired[:,0],paired[:,1],'greater')))
    random_tests=[r for r in tests if r['Evaluation']=='Disease context']
    for row,q in zip(random_tests,bh([r['P'] for r in random_tests])):row['Q']=float(q)
    return results,tests,pairs

def text(ax,x,y,label,size=7,**kw):
    ax.text(x,y,label,fontsize=size,color=palette.INK,va='center',**kw)

def arrow(ax,a,b,color='#8B989F'):
    ax.add_patch(FancyArrowPatch(a,b,arrowstyle='-|>',mutation_scale=8,lw=.8,color=color))

def card(ax,x,y,w,h,color):
    ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle='round,pad=0.01,rounding_size=0.025',
                              facecolor=matplotlib.colors.to_rgba(color,.10),edgecolor=matplotlib.colors.to_rgba(color,.7),lw=.8))

def network(ax,cx,cy,scale=1,ppi=True,disease=True):
    points=np.array([[-.12,.07],[.03,.11],[.13,.01],[-.02,-.09],[-.15,-.06]])*scale+[cx,cy]
    if ppi:
        for i,j in [(0,1),(1,2),(2,3),(3,4),(4,0),(0,3)]:
            ax.plot(*points[[i,j]].T,color='#A4AFB5',lw=.8,zorder=1)
    if disease:
        d=np.array([cx+.23*scale,cy+.10*scale])
        for i in [1,2,3]:ax.plot([points[i,0],d[0]],[points[i,1],d[1]],color=palette.DISEASE,lw=.8,ls='--')
        ax.add_patch(Circle(d,.037*scale,facecolor=palette.DISEASE_LIGHT,edgecolor=palette.DISEASE,lw=.8))
        text(ax,*d,'D',size=6,ha='center')
    for i,p in enumerate(points):
        ax.add_patch(Circle(p,.025*scale,facecolor=palette.THERMAL_LIGHT,edgecolor=palette.THERMAL_P,lw=.8,zorder=3))
        ax.plot([p[0]+.035*scale,p[0]+(.065+.013*i)*scale],[p[1]-.015*scale]*2,color=palette.THERMAL_P,lw=1.4,zorder=4)

def schematic_one(ax):
    ax.set(xlim=(0,1),ylim=(0,1));ax.axis('off')
    text(ax,0,1,'a',size=11,fontweight='bold')
    text(ax,.075,1,'Evaluation 1',size=9,fontweight='bold')
    text(ax,.075,.94,'Integration of complementary evidence',size=7.2)
    cards=[(.05,.59,.39,.26,0),(.56,.59,.39,.26,1),(.05,.20,.39,.26,2),(.56,.20,.39,.26,3)]
    labels=['Thermal','Thermal + PPI','Thermal + Disease','TIDPC']
    for x,y,w,h,k in cards:
        card(ax,x,y,w,h,COLORS[k]);text(ax,x+w/2,y+h-.045,labels[k],size=7,ha='center',fontweight='bold')
        network(ax,x+w*.43,y+h*.39,.65,k in (1,3),k in (2,3))
    arrow(ax,(.45,.72),(.54,.72));arrow(ax,(.245,.58),(.245,.48))
    arrow(ax,(.755,.58),(.755,.48));arrow(ax,(.45,.33),(.54,.33))
    text(ax,.50,.785,'+ PPI',size=5.8,ha='center')
    text(ax,.12,.525,'+ Disease',size=5.8,ha='center')
    text(ax,.87,.525,'+ Disease',size=5.8,ha='center')
    text(ax,.50,.395,'+ PPI',size=5.8,ha='center')
    text(ax,.5,.10,'Fixed candidates and thermal evidence',size=6.8,ha='center')
    text(ax,.5,.045,'Equal-weight fusion after normalisation',size=6.5,ha='center')

def schematic_two(ax):
    ax.set(xlim=(0,1),ylim=(0,1));ax.axis('off')
    text(ax,0,1,'d',size=11,fontweight='bold');text(ax,.075,1,'Evaluation 2',size=9,fontweight='bold')
    text(ax,.075,.94,'Assigned vs. random disease contexts',size=7.2)
    card(ax,.05,.56,.9,.27,palette.TIDPC)
    text(ax,.09,.775,'Assigned context',size=7.5,fontweight='bold')
    network(ax,.26,.66,.66,True,True)
    arrow(ax,(.49,.66),(.61,.66));text(ax,.77,.66,'One assigned\nTIDPC AUC',size=7,ha='center')
    card(ax,.05,.18,.9,.29,palette.DEGREE)
    text(ax,.09,.415,'Random contexts',size=7.5,fontweight='bold')
    network(ax,.26,.295,.66,True,True)
    text(ax,.30,.205,'D1 ... D50, separately',size=6.3,ha='center')
    arrow(ax,(.49,.295),(.61,.295));text(ax,.77,.295,'Median of 50\nrandom TIDPC AUCs',size=6.8,ha='center')
    text(ax,.5,.10,'Fixed candidates, thermal evidence and PPI',size=6.6,ha='center')
    text(ax,.5,.045,'Paired comparison within each compound',size=6.5,ha='center')

def boxes(ax,values,colors,labels,paired=False):
    rng=np.random.default_rng(42)
    if paired:
        for row in values: ax.plot([0,1],row,color='#AAB4BA',alpha=.24,lw=.45,zorder=1)
    for i,color in enumerate(colors):
        ax.boxplot(values[:,i],positions=[i],widths=.50,patch_artist=True,showfliers=False,
            boxprops=dict(facecolor=matplotlib.colors.to_rgba(color,.23),edgecolor=color,linewidth=1),
            medianprops=dict(color=palette.INK,linewidth=1.25),
            whiskerprops=dict(color=color,linewidth=.8),capprops=dict(color=color,linewidth=.8))
        ax.scatter(i+rng.uniform(-.16,.16,len(values)),values[:,i],s=8,color=color,alpha=.55,edgecolors='white',linewidths=.2,zorder=3)
    ax.set_xticks(range(len(labels)),labels,fontsize=6.5)
    ax.set_ylim(-.025,1.245);ax.set_xlim(-.55,len(labels)-.45)
    ax.set_yticks([0,.25,.5,.75,1]);ax.tick_params(axis='both',labelsize=6.5,length=2)
    ax.set_ylabel('Per-compound ROC AUC',fontsize=7)
    ax.spines[['top','right']].set_visible(False)
    ax.spines['left'].set_bounds(0,1);ax.spines['bottom'].set_position(('data',-.025))
    ax.axhline(.5,color='#BEC6CD',ls='--',lw=.65,zorder=0)
    ax.set_axisbelow(True);ax.grid(axis='y',color='#E4E8EB',lw=.4)

def bracket(ax,i,j,y,q):
    ax.plot([i,i,j,j],[y-.012,y,y,y-.012],color='#66727A',lw=.65,clip_on=False)
    label='ns' if q>=.05 else ('****' if q<.0001 else '***' if q<.001 else '**' if q<.01 else '*')
    ax.text((i+j)/2,y+.008,label,ha='center',va='bottom',fontsize=6.5,color=palette.INK)

def main():
    results,tests,pairs=sources()
    OUT.mkdir(parents=True,exist_ok=True)
    plt.rcParams.update({'font.family':'Arial','font.size':7,'svg.fonttype':'none','pdf.fonttype':42})
    fig=plt.figure(figsize=(183/25.4,163/25.4),facecolor='white')
    schematic_one(fig.add_axes([.035,.555,.36,.40]))
    schematic_two(fig.add_axes([.035,.055,.36,.40]))
    fig.add_artist(Line2D([.035,.98],[.51,.51],transform=fig.transFigure,color='#CBD2D7',lw=.75))
    for col,dataset in enumerate(['Lysate','Cell']):
        x=.475+col*.275;table,paired=results[dataset]
        ax=fig.add_axes([x,.595,.225,.315]);boxes(ax,table.to_numpy(),COLORS,['Thermal','Thermal\n+ PPI','Thermal\n+ Disease','TIDPC'])
        ax.set_title(f'{dataset}  |  n = {len(table)}',fontsize=8.3,fontweight='bold',pad=15)
        ax.text(-.20,1.095,chr(ord('b')+col),transform=ax.transAxes,fontsize=11,fontweight='bold')
        for k,left in enumerate(METHODS[:3][::-1]):
            row=next(r for r in tests if r['Dataset']==dataset and r['Left']==left and r['Right']=='TIDPC')
            bracket(ax,METHODS.index(left),3,1.045+k*.078,row['Q'])
        ax=fig.add_axes([x,.105,.225,.315]);boxes(ax,paired,[palette.DEGREE,palette.TIDPC],['Random','Assigned'],True)
        ax.set_title(f'{dataset}  |  n = {len(table)}',fontsize=8.3,fontweight='bold',pad=15)
        ax.text(-.20,1.095,chr(ord('e')+col),transform=ax.transAxes,fontsize=11,fontweight='bold')
        row=next(r for r in tests if r['Dataset']==dataset and r['Evaluation']=='Disease context')
        bracket(ax,0,1,1.065,row['Q'])
        ax.text(.5,.965,f'Median paired ΔAUC = {row["Median_delta"]:+.4f}',transform=ax.transAxes,ha='center',fontsize=6.3)
    previous=ROOT/'artifacts/fig3_evidence_redesign/previous';previous.mkdir(parents=True,exist_ok=True)
    for suffix in ['svg','pdf','png']:
        path=OUT/f'Fig3_ablation_random_disease.{suffix}'
        if path.exists() and not (previous/path.name).exists():shutil.copy2(path,previous/path.name)
        fig.savefig(path,dpi=300)
    plt.close(fig)
    (OUT/'Fig3_evidence_statistics.json').write_text(json.dumps(tests,indent=2),encoding='utf-8')
    pd.DataFrame(pairs).to_parquet(OUT/'Fig3_random_paired_source.parquet',index=False)
    legend='''**Fig. 3 | Evidence integration and disease-context controls for thermal candidate prioritisation.**

**a,** Four evidence configurations evaluated within fixed candidate pools. Thermal uses normalised −log10(raw P). Thermal + PPI combines thermal evidence with normalised, log-transformed pure-PPI PageRank. Thermal + Disease combines thermal evidence with normalised direct disease–protein evidence scores, without network propagation. TIDPC combines thermal evidence with normalised, log-transformed PageRank on the disease-containing network. Each fusion uses equal weights. **b,c,** Per-compound ROC AUC for lysates (n = 50) and cells (n = 66). **d,** Disease-context control: each assigned disease is compared with 50 random alternatives while retaining the candidate pool, thermal evidence and PPI network. **e,f,** Assigned-context TIDPC AUC versus the median of 50 random-context AUCs for each compound. Grey lines connect paired compounds; ΔAUC is assigned minus random median. In all boxplots, the centre line is the median, the box spans the interquartile range and whiskers extend to observations within 1.5 times that range. Points represent compounds. Dashed lines mark AUC = 0.5. Evidence-configuration comparisons use two-sided paired Wilcoxon signed-rank tests with BH correction across all six contrasts within each dataset; only the three contrasts against TIDPC are displayed. Random-context comparisons use one-sided paired Wilcoxon tests favouring the assigned context, with BH correction across the two datasets. Differences are rounded to 12 decimal places before testing to remove numerical near-ties. ns, q ≥ 0.05; * q < 0.05; ** q < 0.01; *** q < 0.001; **** q < 0.0001. Schematic layouts do not encode observed score magnitudes.
'''
    (OUT/'Fig3_legend.md').write_text(legend,encoding='utf-8')
    print(json.dumps(tests,indent=2))

if __name__=='__main__':main()
