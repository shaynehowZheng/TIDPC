"""Schematic-led PISA benchmark; all drawing uses editable matplotlib objects.

Contract: compare global discrimination and shortlist retrieval in identical
candidate pools. Compound is the unit for both means and bootstrap intervals.
The workflow mini-list is explicitly illustrative, not observed source data.
"""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import FancyBboxPatch, Rectangle
from matplotlib.ticker import NullLocator, ScalarFormatter


def recall_at_k(cand, methods, ks, n_boot=2000, seed=42):
    targets = cand.loc[cand.Is_True_Target.eq(1)]
    rows, details = [], []
    rng = np.random.RandomState(seed)
    # Append the new component after established methods for bootstrap RNG stability.
    for rank, method, _ in sorted(methods, key=lambda item: item[1] == 'DWPR'):
        if not np.isfinite(targets[rank + '_avg'].to_numpy(dtype=float)).all():
            raise ValueError('Annotated targets must have finite ranks')
        series = targets.groupby('Drug_ID')[rank + '_avg'].apply(list)
        matrix = np.array([[(np.asarray(r) <= k).mean() for k in ks]
                           for r in series])
        if not np.isfinite(matrix).all() or not len(matrix):
            raise ValueError('Recall requires finite ranks and at least one target')
        indices = rng.randint(0, len(matrix), (n_boot, len(matrix)))
        boots = matrix[indices].mean(axis=1)
        for j, k in enumerate(ks):
            lo, hi = np.percentile(boots[:, j], [2.5, 97.5])
            rows.append(dict(Method=method, K=k, Recall=matrix[:, j].mean(),
                             Recall_Lo=lo, Recall_Hi=hi, N_Compounds=len(matrix)))
            for drug, value in zip(series.index, matrix[:, j]):
                details.append(dict(Drug_ID=drug, Method=method, K=k, Recall=value))
    return pd.DataFrame(rows), pd.DataFrame(details)


def workflow(ax, groups, api):
    ax.set(xlim=(0, 1), ylim=(0, 1)); ax.axis('off')
    ink = '#303C45'
    def text(x, y, s, size=6.1, **kw):
        ax.text(x, y, s, fontsize=size, color=ink, va='center', **kw)
    def box(y, h, fill, number, title):
        ax.add_patch(FancyBboxPatch((.025, y), .95, h,
                     boxstyle='round,pad=0.012,rounding_size=0.018',
                     facecolor=fill, edgecolor='#D0D7DB', linewidth=.6))
        text(.085, y+h-.035, number, 8, fontweight='bold')
        text(.19, y+h-.035, title, 6.9, fontweight='bold')
    box(.77, .205, '#F8EEE4', '1', 'PISA datasets')
    for j, g in enumerate(groups):
        cohort = 'Lysate' if 'lysate' in g['group'].lower() else 'Cell'
        text(.10, .897-j*.055, f"{cohort}  ·  {len(g['auc_df'])} compounds", 6.3)
    text(.10, .798, 'Shared thermal-response\ncandidate pool per compound', 5.9, linespacing=1.45)
    box(.45, .27, '#EEF0F7', '2', 'Compare rankings')
    text(.10,.654,'REFERENCE METHODS',4.8,fontweight='bold')
    text(.10,.552,'COMPONENT ABLATION',4.8,fontweight='bold')
    entries=[('Thermal effect',.628),('Hit-PPI PageRank',.601),('Subnetwork degree',.574),
             ('Thermal p-value',.526),('DWPR',.499),('TIDPC',.472)]
    for method,y in entries:
        ax.plot([.105, .19], [y,y], color=api.PALETTE[method], lw=2.8)
        text(.245,y,api.DISPLAY_LABELS.get(method,method),6.1,
             fontweight='bold' if method=='TIDPC' else 'normal')
    box(.21, .21, '#F0F5F6', '3', 'Score and rank')
    text(.10,.345,'Illustrative ranked list',5.8)
    for j,(label,width) in enumerate([('P1',.42),('P2',.32),('P3',.24)]):
        y=.305-j*.027
        text(.10,y,str(j+1),5.8); text(.23,y,label,5.8)
        ax.add_patch(Rectangle((.40,y-.007),width,.014,
                              facecolor='#82B8B8' if j!=1 else '#C8D3D7',edgecolor='none'))
        if j!=1: ax.plot(.90,y,'D',color='#3B5964',ms=3)
    box(.015, .145, '#E6F2EE', '4', 'Evaluate retrieval')
    text(.10,.088,'AUC  ·  Hit@K  ·  Recall@K',6.1,fontweight='bold')
    ax.plot(.11,.047,'D',color='#3B5964',ms=3)
    text(.18,.047,'Annotated target',5.9)
    for top,bottom in [(.765,.728),(.445,.428),(.20,.168)]:
        ax.annotate('',xy=(.50,bottom),xytext=(.50,top),
                    arrowprops=dict(arrowstyle='-|>',color='#89979F',lw=.8))


def curve(ax, g, metric, api):
    recall = metric == 'Recall@K'
    frame = g['recall'] if recall else g['topk'].merge(g['topk_ci'],on=['Method','K'])
    if (frame.K <= 0).any():
        raise ValueError('Logarithmic K axis requires positive thresholds')
    value,lo,hi = ('Recall','Recall_Lo','Recall_Hi') if recall else ('Recovery','Lo','Hi')
    markers = ['o','s','^','v','P','D']
    for j,(_,method,_) in enumerate(api.METHODS):
        s=frame.loc[frame.Method.eq(method)].sort_values('K')
        x=np.arange(len(s)); y=s[value].to_numpy()*100
        ax.fill_between(x,s[lo].to_numpy()*100,s[hi].to_numpy()*100,
                        color=api.PALETTE[method],alpha=.09,linewidth=0)
        ax.plot(x,y,color=api.PALETTE[method],marker=markers[j],ms=2.3,
                markeredgecolor='white',markeredgewidth=.3,
                lw=1.5 if method=='TIDPC' else .85,zorder=8 if method=='TIDPC' else 4)
    ax.set_xlim(-.1,5.1)
    ax.axvline(3,color='#87949C',ls='--',lw=.8,zorder=2)
    ax.set_xticks(range(6), ['1','2','5','10','20','50'])
    ax.xaxis.set_minor_locator(NullLocator())
    ax.set(ylim=(0,103),yticks=[0,25,50,75,100],xlabel='Top K candidates')
    ax.set_ylabel('Known targets retrieved (%)' if recall else 'Compounds with ≥1 target (%)')
    ax.set_title(metric,fontweight='bold',fontsize=7,pad=6)
    ax.grid(axis='y',color='#DCE2E5',lw=.5,ls=':'); ax.set_axisbelow(True)


def make_figure(groups,head,out_dir,api):
    api.set_theme(compact=True)
    plt.rcParams.update({'font.family':'sans-serif','font.sans-serif':['Arial','DejaVu Sans'],
                         'svg.fonttype':'none','pdf.fonttype':42})
    width_mm, height_mm = 183, 165
    fig=plt.figure(figsize=(width_mm/25.4,height_mm/25.4))
    grids=[fig.add_gridspec(1,3,left=.09,right=.98,bottom=bottom,top=top,
                            wspace=.53) for bottom,top in [(.70,.91),(.39,.60),(.055,.24)]]
    labels = dict(zip((m for _, m, _ in api.METHODS), ["|log₂FC|", r"BH-adj. $P$", "PageRank", "Degree", "TIDPC"]))
    axes=[]
    for i,g in enumerate(groups):
        row=[fig.add_subplot(grids[i][0,j]) for j in range(3)]
        api.panel_auc(row[0],g['auc_df'],g['tests'],'AUROC')
        row[0].set_xticklabels(list(labels.values()),rotation=55,ha='right',fontsize=5.3)
        curve(row[1],g,'Hit@K',api); curve(row[2],g,'Recall@K',api)
        for ax in row: ax.tick_params(labelsize=5.5,pad=1.5,length=2)
        for ax in row:
            ax.spines['right'].set_visible(False);ax.spines['top'].set_visible(False)
        pos=row[0].get_position()
        fig.text(.535,pos.y1+.040,f"{g['group']}  |  {len(g['auc_df'])} compounds · {int(g['cand'].Is_True_Target.sum())} annotated target pairs",
                 fontsize=7,fontweight='bold',ha='center')
        axes.extend(row)
    handles=[Line2D([0],[0],color=api.PALETTE[m],lw=1.4,marker=mark,ms=3,
                    label=labels[m])
             for (_,m,_),mark in zip(api.METHODS,['o','s','^','v','P','D'])]
    fig.legend(handles=handles,loc='upper center',bbox_to_anchor=(.5,.997),
               ncol=5,fontsize=6.1,columnspacing=1.45,handlelength=1.6,frameon=False)
    fig.add_artist(Line2D([.03,.985],[.315,.315],transform=fig.transFigure,color='#B9C2C8',lw=.65))
    fig.text(.535,.280,'Head-to-head with the published Cell Painting + PISA workflow',
             ha='center',fontsize=7.5,fontweight='bold')
    h=[fig.add_subplot(grids[2][0,j]) for j in range(3)]
    api.panel_h2h_coverage(h[0],head);api.panel_h2h_auc_overview(h[1],head);api.panel_h2h_delta(h[2],head)
    for letter,ax in zip('abcdefghi',axes+h):
        ax.text(-.20,1.055,letter,transform=ax.transAxes,fontsize=9,fontweight='bold')
        ax.spines['right'].set_visible(False);ax.spines['top'].set_visible(False)
    fig.savefig(out_dir/'Fig2_benchmark_performance.svg',facecolor='white')
    fig.savefig(out_dir/'Fig2_benchmark_performance.pdf',facecolor='white')
    fig.savefig(out_dir/'Fig2_benchmark_performance.png',dpi=600,facecolor='white')
    plt.close(fig)
