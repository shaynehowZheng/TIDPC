"""Four additional iTSA cases, matching Fig4 without the network column."""
from pathlib import Path
import shutil
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from plot_fig4_cases import ROOT, OUT, TARGET_RED, DISEASE_LIGHT, load, text, box, read_candidates
import figure_palette as p

DRUGS = ['Rapamycin', 'Olaparib', 'Refametinib', 'Sapanisertib']
W, H = 183, 286

def main():
    backup = ROOT/'artifacts/figs3_cases/previous'
    backup.mkdir(parents=True, exist_ok=True)
    for path in OUT.glob('FigS2*'):
        if path.is_file() and not (backup/path.name).exists():
            shutil.copy2(path, backup/path.name)
    plt.rcParams.update({'font.family':'Arial', 'font.size':7,
                         'svg.fonttype':'none', 'pdf.fonttype':42})
    fig = plt.figure(figsize=(W/25.4,H/25.4))
    ax = fig.add_axes([0,0,1,1]); ax.set(xlim=(0,W),ylim=(0,H)); ax.axis('off')
    for x,w,label,color in [(4,77,'Experimental inputs',p.THERMAL_P),(96,83,'TIDPC top-10 candidates',p.TIDPC)]:
        text(ax,x+w/2,281,label,9,weight='bold',ha='center')
        ax.plot([x,x+w],[277,277],color=color,lw=1.4)
    sources=[]
    for i,drug in enumerate(DRUGS):
        y=211-i*67
        base=ROOT/'results/unsupervised_analysis'/drug
        f=read_candidates(drug)
        full=pd.read_csv(base/f'{drug}_Subnetwork_Nodes.csv')
        disease=full.loc[full.Is_Disease.astype(str).str.lower().isin(['true','1','1.0']),'Node_Name'].iloc[0]
        text(ax,4,y+57,chr(97+i),10,weight='bold')
        text(ax,10,y+57,drug,9,weight='bold',color=p.TIDPC)
        s=pd.read_csv(ROOT/f'data/processed/test/{drug}.csv')
        s['Responsive']=(s.log10_adjp>-np.log10(.05)) & s.log2_FC.ne(0)
        s['Annotated_target']=s['Gene Symbol'].isin(f.loc[f.Is_True_Target.eq(1),'Gene'])
        s.assign(Compound=drug).to_csv(OUT/f'FigS2_{drug}_volcano_source.csv',index=False)
        v=fig.add_axes([13/W,(y+15)/H,65/W,33/H])
        for mask,color,size in [(~s.Responsive,'#DDE2E6',3),(s.Responsive&~s.Annotated_target,'#59636E',5),(s.Responsive&s.Annotated_target,TARGET_RED,5)]:
            v.scatter(s.loc[mask,'log2_FC'],s.loc[mask,'log10_adjp'],s=size,c=color,edgecolors='none')
        cut=-np.log10(.05)
        v.axhline(cut,color='#6D7A83',ls='--',lw=.65)
        v.text(.99,cut+.12,'Adjusted P = 0.05',transform=v.get_yaxis_transform(),ha='right',fontsize=5,color='#59636E')
        hit=s[s.Responsive&s.Annotated_target].sort_values('log2_FC')
        for j,(_,r) in enumerate(hit.iterrows()):
            v.annotate(r['Gene Symbol'],(r.log2_FC,r.log10_adjp),
                       xytext=((j+1)/(len(hit)+1),.94 if j%2==0 else .77),textcoords='axes fraction',
                       fontsize=6,color=TARGET_RED,ha='center',
                       arrowprops=dict(arrowstyle='-',lw=.4,color=TARGET_RED),
                       bbox=dict(facecolor='white',edgecolor='none',pad=.2))
        extent=s.log2_FC.abs().max()*1.12
        v.set(xlim=(-extent,extent),ylim=(-.12,s.log10_adjp.max()*1.25))
        v.set_xlabel('log2 fold change',fontsize=6,labelpad=1)
        v.set_ylabel('−log10 adjusted P',fontsize=6,labelpad=2)
        v.spines[['top','right']].set_visible(False);v.tick_params(labelsize=5.5,length=2,pad=1)
        text(ax,46,y+51,f'iTSA · {len(s):,} proteins',6.5,weight='bold',ha='center')
        text(ax,46,y+5,f'{s.Responsive.sum():,} responsive → {len(f)} ranked',6,ha='center')
        box(ax,4,y-5,77,7,DISEASE_LIGHT)
        text(ax,7,y-1.5,'Assigned disease: '+disease.capitalize(),6.5,color='#466B8D')
        left,right=96,179
        box(ax,left,y+43,right-left,9,'#E0EFEB')
        for x,label in [(101,'Rank'),(118,'Symbol'),(142,'Annotated\ntarget'),(166,'Rank change\nfrom adj. P')]:
            text(ax,x,y+47.5,label,6.2,weight='bold',ha='center')
        for j,r in enumerate(f.head(10).itertuples()):
            z=y+40-j*3.9
            if j%2==0:ax.add_patch(Rectangle((left,z-1.9),right-left,3.9,facecolor='#F5F7F8',edgecolor='none'))
            target=r.Is_True_Target==1
            text(ax,101,z,f'{r.TIDPC_Rank:g}',6.5,ha='center')
            text(ax,110,z,r.Gene,6.8,weight='bold',color=TARGET_RED if target else p.INK)
            text(ax,142,z,'Yes' if target else 'No',6.5,ha='center',color=TARGET_RED if target else '#7B858D')
            delta=r.P_Rank-r.TIDPC_Rank
            assert np.isclose(delta,r.TIDPC_Rank_Change_From_P)
            text(ax,166,z,f'{delta:+g}' if delta else '0',6.8,ha='center',color=p.TIDPC if delta>0 else TARGET_RED if delta<0 else '#7B858D')
        text(ax,96,y+0,f'{int(f.head(10).Is_True_Target.sum())}/10 candidates are annotated targets',6.3,weight='bold',color=p.TIDPC)
        other=f[f.Is_True_Target.eq(1)&f.TIDPC_Rank.gt(10)]
        if len(other):text(ax,96,y-4,'Outside top 10: '+'; '.join(f'{r.Gene} #{r.TIDPC_Rank:g}' for r in other.itertuples()),5.8,color='#59636E')
        sources.append(f.head(10).assign(Compound=drug,Assigned_disease=disease))
        if i<3:ax.plot([4,179],[y-8,y-8],color='#D9E0E4',lw=.7)
    text(ax,4,3,'Volcano: pale grey = below threshold; dark grey = responsive; red = responsive annotated target.',5.3)
    text(ax,121,3,'Rank change = adj. P rank − TIDPC rank',5.3)
    for ext in ['svg','pdf','png']:fig.savefig(OUT/f'FigS2_annotated_target_ranks.{ext}',dpi=400)
    plt.close(fig)
    pd.concat(sources).to_csv(OUT/'FigS2_case_shortlists_source.csv',index=False)
    (OUT/'FigS2_legend.md').write_text('''### Supplementary Fig. S2 | Additional in-house iTSA case studies.

**a–d,** Rapamycin, Olaparib, Refametinib and Sapanisertib. Each row shows the input thermal-response volcano plot and assigned disease (left), and the ten highest-ranked TIDPC candidates (right). The dashed line denotes adjusted P = 0.05. Thermally responsive proteins are dark grey; responsive annotated targets are highlighted in macaron red with the same point size. Proteins below the response threshold are pale grey. Only responsive annotated targets are labelled. Candidate tables report adjusted-P TIDPC ranks recomputed with the shared scoring function, gene symbols, annotation status and rank change from thermal adjusted P-value ranking (adjusted-P rank minus TIDPC rank); positive values indicate improved priority. Responsive annotated targets outside the top ten are listed below each table. No core PPI subnetwork is shown. Annotation status does not imply experimental binding validation in this study. Abemaciclib and Bireociclib are presented in Fig. 4. Complete target audits and candidate rankings remain in Supplementary Tables S13 and S14. Source data: FigS2_<Compound>_volcano_source.csv and FigS2_case_shortlists_source.csv. The previous annotation audit is archived under artifacts/fig4_bireociclib_revision/previous. Supplementary Tables S13 and S14 report the synchronized adjusted-P results.
''',encoding='utf-8')

if __name__=='__main__':main()
