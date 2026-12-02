"""Random-context-only Figure 3: paired boxplots and an editable schematic."""
import sys,json,shutil
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'scripts'))
import figure_palette as p
from plot_fig3_evidence import compare,bh
OUT=ROOT/'results/figures/fig3'

def arrow(ax,a,b,color='#8D9BA3'):
    ax.add_patch(FancyArrowPatch(a,b,arrowstyle='-|>',mutation_scale=7,lw=.8,color=color))

def box(ax,x,y,w,h,label,color,size=7):
    ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle='round,pad=0.008,rounding_size=.018',
        facecolor=matplotlib.colors.to_rgba(color,.10),edgecolor=color,lw=.75))
    ax.text(x+w/2,y+h/2,label,ha='center',va='center',fontsize=size,color=p.INK,linespacing=1.35)

def schematic(ax):
    ax.set(xlim=(0,1),ylim=(0,1));ax.axis('off')
    ax.text(.02,.985,'a',fontsize=10,fontweight='bold',va='top')
    ax.text(.11,.985,'Disease-context control',fontsize=8.2,fontweight='bold',va='top',color=p.INK)
    box(ax,.08,.73,.84,.15,'One compound\nFixed thermal evidence + candidate PPI network',p.HIT_PPI,6.8)
    ax.plot([.5,.5],[.72,.665],color='#8D9BA3',lw=.8)
    ax.plot([.255,.755],[.665,.665],color='#8D9BA3',lw=.8)
    arrow(ax,(.255,.665),(.255,.61));arrow(ax,(.755,.665),(.755,.61))
    box(ax,.04,.43,.43,.17,'Assigned disease\nD assigned',p.TIDPC,7)
    box(ax,.55,.43,.43,.17,'50 random diseases\nD1, D2, ... , D50',p.DEGREE,7)
    arrow(ax,(.255,.42),(.255,.35),p.TIDPC);arrow(ax,(.755,.42),(.755,.35),p.DEGREE)
    ax.text(.255,.382,'Run TIDPC once',fontsize=6,ha='center',color=p.TIDPC,
            bbox=dict(facecolor='white',edgecolor='none',pad=.5))
    ax.text(.755,.382,'Run TIDPC separately',fontsize=6,ha='center',color='#786B89',
            bbox=dict(facecolor='white',edgecolor='none',pad=.5))
    box(ax,.04,.205,.43,.135,'1 assigned AUC\nper compound',p.TIDPC,7)
    box(ax,.55,.205,.43,.135,'Median of 50 random AUCs\nper compound',p.DEGREE,6.6)
    ax.text(.5,.115,'Repeat for every compound in each dataset',ha='center',fontsize=6.6,color=p.INK)
    ax.text(.5,.055,'Compare paired compound-level AUCs',ha='center',fontsize=6.6,color=p.INK)

def main():
    raw=pd.read_csv(ROOT/'results/tidpc_public_20260909/Random_Disease_Control_AUC_ByTask.csv')
    metrics=pd.read_parquet(ROOT/'results/incremental_evidence_20260914/compound_metrics.parquet')
    datasets={};tests=[];sources=[]
    for dataset,n in [('Lysate',50),('Cell',66)]:
        target=metrics[(metrics.Dataset==dataset)&(metrics.Method=='TIDPC')].set_index('Drug_ID').AUC
        frame=raw[raw.Drug_ID.isin(target.index)].copy()
        assert len(target)==n and len(frame)==n*51
        paired=[]
        for drug,g in frame.groupby('Drug_ID'):
            assigned=g[g.Condition=='True Disease']; random=g[g.Condition=='Random Disease']
            assert len(assigned)==1 and len(random)==50 and random.Disease_Context.nunique()==50
            assert g.N_Candidates.nunique()==g.N_Positive.nunique()==1
            a=assigned.TIDPC_ROC_AUC.iloc[0]
            assert abs(a-target[drug])<1e-12
            paired.append([random.TIDPC_ROC_AUC.median(),a])
        paired=np.asarray(paired)
        tests.append(dict(Dataset=dataset,**compare(paired[:,0],paired[:,1],'greater')))
        arrays=[frame.loc[frame.Condition==c,'TIDPC_ROC_AUC'].to_numpy() for c in ['Random Disease','True Disease']]
        assert list(map(len,arrays))==[n*50,n]
        datasets[dataset]=[paired[:,0],paired[:,1]]
        sources.append(frame.assign(Dataset=dataset))
    for row,q in zip(tests,bh([r['P'] for r in tests])):row['Q']=float(q)
    plt.rcParams.update({'font.family':'Arial','font.size':7,'svg.fonttype':'none','pdf.fonttype':42})
    fig=plt.figure(figsize=(183/25.4,85/25.4),facecolor='white')
    for i,(dataset,arrays) in enumerate(datasets.items()):
        ax=fig.add_axes([.475+.275*i,.20,.225,.64])
        rng=np.random.default_rng(42)
        for left,right in zip(*arrays):
            ax.plot([0,1],[left,right],color='#AAB4BA',alpha=.24,lw=.45,zorder=1)
        for x,values,color in zip([0,1],arrays,[p.DEGREE,p.TIDPC]):
            ax.boxplot(values,positions=[x],widths=.50,patch_artist=True,showfliers=False,
                boxprops=dict(facecolor=matplotlib.colors.to_rgba(color,.23),edgecolor=color,linewidth=1),
                medianprops=dict(color=p.INK,linewidth=1.25),
                whiskerprops=dict(color=color,linewidth=.8),capprops=dict(color=color,linewidth=.8))
            ax.scatter(x+rng.uniform(-.16,.16,len(values)),values,s=8,color=color,alpha=.55,
                       edgecolors='white',linewidths=.2,zorder=3)
        ax.set(xlim=(-.5,1.5),ylim=(-.025,1.16),yticks=[0,.25,.5,.75,1])
        ax.set_xticks([0,1],['Random','Assigned'])
        ax.set_ylabel('TIDPC ROC AUC',fontsize=7)
        ax.set_title(f'{dataset} | {len(arrays[1])} compounds',fontsize=8,fontweight='bold',pad=10)
        ax.text(-.20,1.055,chr(ord('b')+i),transform=ax.transAxes,fontsize=10,fontweight='bold')
        ax.spines[['right','top']].set_visible(False);ax.spines['left'].set_bounds(0,1)
        ax.tick_params(length=2,labelsize=6.8)
        ax.axhline(.5,color='#BEC6CD',ls='--',lw=.55,zorder=0)
        ax.set_axisbelow(True);ax.grid(axis='y',color='#E3E7EA',lw=.45)
        ax.plot([0,0,1,1],[1.035,1.055,1.055,1.035],color='#6B7880',lw=.7)
        ax.text(.5,1.07,f"Paired q = {tests[i]['Q']:.2g}",ha='center',fontsize=6.4)
    OUT.mkdir(parents=True,exist_ok=True)
    backup=ROOT/'artifacts/fig3_random_boxplot/previous';backup.mkdir(parents=True,exist_ok=True)
    for suffix in ['svg','pdf','png']:
        old=OUT/f'Fig3_ablation_random_disease.{suffix}'
        if old.exists() and not (backup/old.name).exists():shutil.copy2(old,backup/old.name)
        fig.savefig(OUT/f'Fig3_random_disease_plots_only.{suffix}',dpi=400)
    schematic(fig.add_axes([.025,.11,.365,.80]))
    for suffix in ['svg','pdf','png']:
        fig.savefig(OUT/f'Fig3_ablation_random_disease.{suffix}',dpi=400)
    plt.close(fig)
    separate=plt.figure(figsize=(67/25.4,68/25.4));schematic(separate.add_axes([0,0,1,1]))
    separate.savefig(OUT/'Fig3_random_disease_schematic.svg',transparent=True)
    separate.savefig(OUT/'Fig3_random_disease_schematic.png',dpi=300)
    plt.close(separate)
    pd.concat(sources).to_parquet(OUT/'Fig3_random_all_runs.parquet',index=False)
    (OUT/'Fig3_random_statistics.json').write_text(json.dumps(tests,indent=2),encoding='utf-8')
    legend_path=OUT/'Fig3_legend.md'
    legend_path.write_text('''**Fig. 3 | Assigned and random disease contexts in TIDPC prioritisation.**

**a,** Each compound is analysed with its assigned disease and separately with 50 random diseases, retaining its candidate proteins, thermal evidence and PPI network. **b,c,** Paired compound-level TIDPC ROC AUC in lysates (n = 50 compounds) and cells (n = 66). Random denotes each compound's median AUC over 50 random disease assignments; Assigned denotes its assigned-disease AUC. Points represent compounds and grey lines connect paired observations. Boxes span the interquartile range, centre lines mark medians, and whiskers extend to observations within 1.5 times the interquartile range. All observations are shown as points without duplicate outlier markers. Dashed lines mark AUC = 0.5. One-sided paired Wilcoxon signed-rank tests favour the assigned context; differences are rounded to 12 decimals before testing and BH correction covers the two datasets. Random runs from the same compound are not treated as independent replicates.
''',encoding='utf-8')
    print(json.dumps(tests,indent=2))

if __name__=='__main__':
    from plot_fig3_disease_ablation import main as combined_main
    combined_main()
