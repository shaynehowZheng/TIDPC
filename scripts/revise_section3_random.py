"""Prepare random-context FigS2 and compact S10-S12 from current Fig3 runs.

Scientific Python: run this script. Bundled Python: call artifact_operation on
artifacts/section3_random_revision/workbook_request.json to export the workbook.
"""
import json
import shutil
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import figure_palette as palette
from plot_fig3_evidence import compare, bh
from supplementary_tables import table_spec
from compact_public_tables import style_public_spec

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'results/figures/fig3'
AUDIT=ROOT/'artifacts/section3_random_revision'

def main():
    AUDIT.mkdir(parents=True,exist_ok=True)
    backup=AUDIT/'previous';backup.mkdir(exist_ok=True)
    for name in ['Supplementary_Tables_S10_S12.xlsx','FigS2_ablation_secondary_metrics.svg','FigS2_ablation_secondary_metrics.png']:
        path=OUT/name
        if path.exists() and not (backup/name).exists():shutil.copy2(path,backup/name)
    raw=pd.read_parquet(OUT/'Fig3_random_all_runs.parquet')
    assert len(raw)==116*51 and not raw.duplicated(['Dataset','Compound','Condition','Disease_Context']).any()
    summary=[]
    for (ds,compound),g in raw.groupby(['Dataset','Compound'],sort=False):
        assigned=g[g.Condition.eq('True Disease')];random=g[g.Condition.eq('Random Disease')]
        assert len(assigned)==1 and len(random)==50 and random.Disease_Context.nunique()==50
        for method in ['TIDPC','DWPR']:
            a=float(assigned[f'{method}_ROC_AUC'].iloc[0]);r=random[f'{method}_ROC_AUC'].to_numpy()
            assert np.isfinite(r).all() and np.isfinite(a)
            percentile=100*float(np.mean(r<=a+1e-12))
            summary.append({'Dataset':ds,'Compound':compound,'Method':method,'Assigned_AUC':a,
                'Random_median_AUC':float(np.median(r)),'AUC_difference':a-float(np.median(r)),
                'Random_percentile':percentile,'Below_50':bool(percentile<50)})
    summary=pd.DataFrame(summary)
    tests=[]
    for method in ['TIDPC','DWPR']:
        rows=[]
        for ds in ['Lysate','Cell']:
            g=summary[summary.Dataset.eq(ds)&summary.Method.eq(method)]
            t=compare(g.Random_median_AUC,g.Assigned_AUC,'greater')
            rows.append({'Dataset':ds,'Method':method,'N_Compounds':t['N'],
                'N_Nonzero_Pairs':t['N']-t['N_ties'],'N_Assigned_Higher':t['N_right_higher'],
                'Median_Paired_Difference':t['Median_delta'],'P_Value':t['P']})
        for row,q in zip(rows,bh([r['P_Value'] for r in rows])):row['Q_Value_BH']=float(q)
        tests.extend(rows)
    tests=pd.DataFrame(tests)
    reference=json.loads((OUT/'Fig3_random_statistics.json').read_text())
    for old in reference:
        new=tests[tests.Dataset.eq(old['Dataset'])&tests.Method.eq('TIDPC')].iloc[0]
        assert np.isclose(new.P_Value,old['P'],rtol=1e-12) and np.isclose(new.Q_Value_BH,old['Q'],rtol=1e-12)
    runs=raw[['Dataset','Compound','Condition','Disease_Context','DWPR_ROC_AUC','TIDPC_ROC_AUC']].copy()
    runs['Condition']=runs.Condition.replace({'True Disease':'Assigned','Random Disease':'Random'})
    summary.to_csv(OUT/'FigS2_random_disease_differences_source.csv',index=False)
    tests.to_json(AUDIT/'statistics.json',orient='records',indent=2,double_precision=15)
    summary.to_json(AUDIT/'summary.json',orient='records',indent=2,double_precision=15)
    plot(summary)
    shared='Public PISA: 50 lysate and 66 cell compounds; 50 distinct random diseases per compound. Dataset and Compound link to Supplementary Table S2 for assigned disease, candidate/target counts and reviewed pharmacological context.'
    specs=[]
    items=[('S10','Compound-level random-disease control summary.',
        'Assigned and median random AUC, paired differences and descriptive percentiles for TIDPC and DWPR. Source data for Fig. 3b,c and Supplementary Fig. S2.',summary,
        [shared,'AUC difference = assigned AUC minus the within-compound median of 50 random AUCs. Random percentile = 100 times the fraction of random AUCs lower than or tied with the assigned AUC (absolute tolerance 1e-12). Ties count in full; all AUCs equal to 1 therefore give percentile 100 and AUC difference 0.',
         'Below 50 is a strict descriptive percentile flag, not a significance test. Statistical comparisons are in S12. Source: Fig3_random_all_runs.parquet, derived from Random_Disease_Control_AUC_ByTask.csv.']),
        ('S11','Assigned and random disease runs.',
         'All 5,916 run-level records: 116 assigned and 5,800 random disease contexts.',runs,
         [shared,'Assigned denotes the researcher-specified context, not an established true indication. Each random disease replaces the disease node and incident edges; thermal measurements, candidates, PPI edges, target annotations and numerical settings remain fixed.',
          'Source: Fig3_random_all_runs.parquet, derived from Random_Disease_Control_AUC_ByTask.csv. No random run is treated as an independent compound replicate. AUC values are unchanged; per-compound summaries are in S10.']),
        ('S12','Paired random-disease statistical comparisons.',
         'Assigned AUC versus the within-compound random median, separately for TIDPC and DWPR.',tests,
         [shared,'One-sided paired Wilcoxon signed-rank tests favour assigned AUC. Differences are rounded to 12 decimals before testing; zero differences are excluded. N Nonzero Pairs is the tested sample size. Median Paired Difference uses unrounded differences.',
          'Q Value BH applies Benjamini-Hochberg correction across the two datasets separately for each method. Source: S10; TIDPC tests agree with Fig3_random_statistics.json.'])]
    for name,title,description,frame,notes in items:
        spec=style_public_spec(table_spec(name,f'Supplementary Table {name}. {title}',description,frame,notes))
        for i,c in enumerate(frame.columns):
            if c=='Random_percentile':spec['formats'][i]='0.0';spec['widths'][i]=18
            if c=='Disease_Context':spec['widths'][i]=55
            if c=='Median_Paired_Difference':spec['formats'][i]='0.0000'
        specs.append(spec)
    payload=dict(action='export',sheets=specs,output=str(OUT/'Supplementary_Tables_S10_S12_revised.xlsx'),preview_dir=str(AUDIT/'after'))
    (AUDIT/'workbook_request.json').write_text(json.dumps(payload,allow_nan=False),encoding='utf-8')
    print(tests.to_string(index=False))
    print(summary.groupby(['Dataset','Method']).agg(assigned=('Assigned_AUC','median'),random=('Random_median_AUC','median'),below=('Below_50','sum')).to_string())

def plot(summary):
    plt.rcParams.update({'font.family':'Arial','font.size':7,'svg.fonttype':'none','pdf.fonttype':42})
    fig,axes=plt.subplots(1,2,figsize=(183/25.4,245/25.4),gridspec_kw={'wspace':.75})
    fig.subplots_adjust(left=.19,right=.98,top=.925,bottom=.08)
    limits=(min(-.04,float(summary.AUC_difference.min())-.025),max(.04,float(summary.AUC_difference.max())+.025))
    for ax,ds,letter in zip(axes,['Lysate','Cell'],['a','b']):
        data=summary[summary.Dataset.eq(ds)].pivot(index='Compound',columns='Method',values='AUC_difference')
        data=data.sort_values(['TIDPC','DWPR'],ascending=False)
        y=np.arange(len(data));vals=data.TIDPC.to_numpy()
        colors=np.where(vals<-1e-12,palette.NOT_BETTER,palette.TIDPC)
        ax.hlines(y,0,vals,colors=colors,lw=.8,alpha=.6,zorder=2)
        ax.scatter(data.DWPR,y,marker='D',s=11,color=palette.DISEASE_BORDER,edgecolors='white',linewidths=.3,zorder=3)
        ax.scatter(vals,y,s=15,c=colors,edgecolors='white',linewidths=.3,zorder=4)
        ax.axvline(0,color='#7D8991',lw=.7,zorder=1)
        ax.set_yticks(y,data.index,fontsize=5.7);ax.tick_params(axis='y',length=0,pad=3)
        ax.set_ylim(65.8,-1.2);ax.set_xlim(*limits)
        ax.set_xlabel('Assigned AUC − median random AUC',fontsize=6.7,labelpad=7)
        ax.set_title(f'{ds} | {len(data)} compounds',fontsize=8,fontweight='bold',pad=14)
        ax.text(-.06,1.027,letter,transform=ax.transAxes,fontsize=11,fontweight='bold')
        ax.spines[['top','right','left']].set_visible(False)
        ax.grid(axis='x',color='#E7EBEE',lw=.5);ax.set_axisbelow(True);ax.tick_params(axis='x',labelsize=6)
    handles=[Line2D([],[],marker='o',color=palette.TIDPC,lw=0,label='TIDPC: non-negative difference',markersize=4),
        Line2D([],[],marker='o',color=palette.NOT_BETTER,lw=0,label='TIDPC: negative difference',markersize=4),
        Line2D([],[],marker='D',color=palette.DISEASE_BORDER,lw=0,label='DWPR',markersize=4)]
    fig.legend(handles=handles,loc='upper center',bbox_to_anchor=(.5,.982),ncol=3,frameon=False,fontsize=6.5,handletextpad=.4,columnspacing=1.5)
    for ext in ['svg','pdf','png']:fig.savefig(OUT/f'FigS2_random_disease_differences.{ext}',dpi=300)
    plt.close(fig)

if __name__=='__main__':main()
