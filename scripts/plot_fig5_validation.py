"""Fig5: full response/network/shortlist, supplied docking and CETSA evidence."""
from pathlib import Path
import json,shutil,hashlib,re
import numpy as np
import pandas as pd
import networkx as nx
import openpyxl
from PIL import Image
from scipy.optimize import curve_fit
from matplotlib.patches import ConnectionPatch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
from make_fig36 import prepare_data
import figure_palette as p

ROOT=Path(__file__).resolve().parents[1];OUT=ROOT/'results/figures/fig5';CASE=ROOT/'results/unsupervised_analysis/20uM_C132';AUDIT=ROOT/'artifacts/fig5_revision_20260922'
RED='#BC7068'

def read_ligand_rmsd(path,selection='Ligand_wrt_protein'):
    text=path.read_text(encoding='utf-8')
    blocks=re.findall(r'\{RMSD\s*=\s*\{(.*?)\}\s*\}',text,re.S)
    blocks=[b for b in blocks if re.search(r'SelectionType\s*=\s*'+re.escape(selection)+r'\s*(?:\n|$)',b)]
    assert len(blocks)==1, f'Expected one {selection} RMSD series'
    block=blocks[0]
    assert 'Angstrom' in block
    if selection=='Ligand_wrt_protein':assert re.search(r'FitBy\s*=\s*"\(protein\)"',block)
    values=np.fromstring(re.search(r'Result\s*=\s*\[([^\]]+)\]',block).group(1),sep=' ')
    def number(key):return float(re.search(r'\b'+key+r'\s*=\s*([\d.eE+-]+)',text).group(1))
    assert len(values)==int(number('TrajectoryNumFrames')) and np.isfinite(values).all()
    times=(number('TrajectoryFirstTime')+np.arange(len(values))*number('TrajectoryInterval_ps'))/1000
    return times,values

def heading(fig,x,y,letter,title):
    fig.text(x,y,letter,fontsize=10,fontweight='bold',va='bottom')
    fig.text(x+.025,y,title,fontsize=7.5,fontweight='bold',va='bottom',color=p.INK)

def main():
    AUDIT.mkdir(parents=True,exist_ok=True);backup=AUDIT/'previous';backup.mkdir(exist_ok=True)
    for name in ['Fig5_pristimerin.svg','Fig5_pristimerin.png','Fig5_legend_and_QA.md','Fig5_data_QA.json']:
        if (OUT/name).exists() and not (backup/name).exists():shutil.copy2(OUT/name,backup/name)
    paths={'omics':ROOT/'data/processed/test/20uM_C132.csv','candidates':CASE/'20uM_C132_Candidates_Rank.csv','docking_scores':CASE/'docking_scores.csv',
           'nodes':CASE/'20uM_C132_Subnetwork_Nodes.csv','edges':CASE/'20uM_C132_Subnetwork_Edges.csv',
           'pose':OUT/'docking.png','WB':OUT/'CETSA_261022_261028_combined/CETSA_three_repeats_WB.png','CETSA':OUT/'CETSA_261022_261028_combined/CETSA_mean_SD.csv',
           'CETSA_curves':OUT/'CETSA_261022_261028_combined/CETSA_combined_fitted_curves.csv','CETSA_delta':OUT/'CETSA_261022_261028_combined/CETSA_combined_delta_Tm.csv',
           'MD_Pristimerin':OUT/'8BBS_Pristimerin_desmond_md_job_report/desmond_md_job_8BBS_Pristimerin.eaf',
           'MD_QBO':OUT/'8BBS_QBO_report/8BBS_OBO_desmond_md_job-out_pl_1.eaf'}
    source,candidates,top,qa=prepare_data(*[pd.read_csv(paths[k],float_precision='round_trip') for k in ['omics','candidates','docking_scores']])
    edges=pd.read_csv(paths['edges']);nodes=pd.read_csv(paths['nodes'])
    cetsa=pd.read_csv(paths['CETSA']);curves=pd.read_csv(paths['CETSA_curves']).rename(columns={'Fitted_signal_percent':'Fitted_signal'});shifts=pd.read_csv(paths['CETSA_delta'])
    plt.rcParams.update({'font.family':'Arial','font.size':6.5,'svg.fonttype':'none','pdf.fonttype':42,'axes.spines.top':False,'axes.spines.right':False,'axes.linewidth':.6})
    fig=plt.figure(figsize=(220/25.4,150/25.4),facecolor='white')
    # Top row: three analytical panels.
    heading(fig,.025,.95,'a','Thermal response')
    ax=fig.add_axes([.065,.625,.175,.275]);responsive=source.Responsive_FDR_0_05
    ax.scatter(source.loc[~responsive,'Signed_log2FC'],source.loc[~responsive,'Thermal_minus_log10_adjusted_P'],s=3,c='#DDE2E6',edgecolors='none')
    ax.scatter(source.loc[responsive,'Signed_log2FC'],source.loc[responsive,'Thermal_minus_log10_adjusted_P'],s=5,c='#59636E',edgecolors='none')
    hit=source[source.Selected_for_follow_up].iloc[0]
    ax.scatter([hit.Signed_log2FC],[hit.Thermal_minus_log10_adjusted_P],c=RED,s=16,marker='o',edgecolors='white',linewidths=.4,zorder=5)
    ax.annotate('AKR1C3',(hit.Signed_log2FC,hit.Thermal_minus_log10_adjusted_P),xytext=(5,2),textcoords='offset points',color=RED,fontsize=6,fontweight='bold')
    ax.axhline(-np.log10(.05),ls='--',color='#839099',lw=.6)
    ax.set(xlabel='log2 fold change',ylabel='−log10 adjusted P');ax.tick_params(labelsize=6,length=2)
    heading(fig,.275,.95,'b','Disease-centred network')
    ax=fig.add_axes([.265,.61,.23,.31]);ax.axis('off')
    disease=nodes.loc[nodes.Is_Disease.astype(str).str.lower().eq('true'),'Node_Name'].iloc[0]
    G=nx.Graph();G.add_nodes_from(nodes.Node_Name)
    clean=edges[edges.Source.ne(edges.Target)]
    G.add_edges_from(clean[['Source','Target']].itertuples(index=False,name=None))
    assert len(G)==len(nodes)==99
    init=nx.spring_layout(G,seed=42,weight=None);init[disease]=np.array([0.,0.])
    pos=nx.spring_layout(G,pos=init,fixed=[disease],seed=42,iterations=350,k=.24,weight=None)
    # Isolated proteins otherwise stretch the spring layout and collapse the
    # disease-connected component. Compress radial distances for display only.
    proteins=[n for n in G if n!=disease]
    radii=np.array([np.linalg.norm(pos[n]) for n in proteins])
    order=np.argsort(np.argsort(radii))
    for i,n in enumerate(proteins):
        angle=np.arctan2(pos[n][1],pos[n][0]);radius=.25+.48*np.sqrt(order[i]/max(1,len(proteins)-1))
        pos[n]=radius*np.array([np.cos(angle),np.sin(angle)])
    for _ in range(100):
        for i,n in enumerate(proteins):
            for m in proteins[i+1:]:
                delta=pos[n]-pos[m];distance=np.linalg.norm(delta)
                if 0<distance<.135:
                    step=delta/distance*(.135-distance)*.3;pos[n]+=step;pos[m]-=step
        # Keep the central disease marker clear; distances are display-only.
        for n in proteins:
            radius=np.linalg.norm(pos[n])
            if radius<.25:pos[n]*=.25/max(radius,1e-9)
    pos[disease]=np.array([0.,0.])
    for relation,col,alpha in [('disease_protein','#AFC7DE',.5),('protein_protein','#ADB8C0',.7)]:
        pairs=list(clean.loc[clean.Relation.eq(relation),['Source','Target']].itertuples(index=False,name=None))
        nx.draw_networkx_edges(G,pos,edgelist=pairs,ax=ax,edge_color=col,width=.4,alpha=alpha)
    topgenes=set(top.Gene)
    for group,color,size in [([n for n in G if n not in topgenes and n!=disease],'#D5DEE3',40),([n for n in G if n in topgenes and n!='AKR1C3'],p.TIDPC,52),(['AKR1C3'],RED,64)]:
        nx.draw_networkx_nodes(G,pos,nodelist=group,node_color=color,node_size=size,edgecolors='white',linewidths=.3,ax=ax)
    nx.draw_networkx_nodes(G,pos,nodelist=[disease],node_color=p.DISEASE,node_shape='o',node_size=150,edgecolors='white',linewidths=.7,ax=ax)
    ax.text(0,0,'HCC',color='white',fontsize=4.5,fontweight='bold',ha='center',va='center')
    for side in [-1,1]:
        genes=sorted([g for g in topgenes if (pos[g][0]>=0)==(side==1)],key=lambda g:pos[g][1])
        labelys=np.linspace(-.8,.8,len(genes))
        for gene,ly in zip(genes,labelys):
            ax.annotate(gene,pos[gene],xytext=(side*.86,ly),ha='left' if side==1 else 'right',va='center',fontsize=5.1,color=RED if gene=='AKR1C3' else p.TIDPC,
                        arrowprops=dict(arrowstyle='-',color='#9CAEB6',lw=.35))
    ax.set_xlim(-1.45,1.45);ax.set_ylim(-1.15,1.15);ax.set_aspect('equal')
    pd.DataFrame([{'Node':n,'X':v[0],'Y':v[1]} for n,v in pos.items()]).to_csv(OUT/'Fig5_network_layout.csv',index=False)
    heading(fig,.515,.95,'c','TIDPC top-10 candidates')
    ax=fig.add_axes([.510,.610,.22,.305]);ax.set(xlim=(0,1),ylim=(0,12));ax.axis('off')
    ax.add_patch(Rectangle((0,10.6),1,1.4,facecolor='#E0EFEB',edgecolor='none'))
    for x,label in [(.10,'Rank'),(.43,'Symbol'),(.81,'Rank change\nfrom adj. P')]:ax.text(x,11.3,label,fontsize=5.6,ha='center',va='center',fontweight='bold')
    for i,r in enumerate(top.itertuples()):
        y=10.1-i*.95;selected=r.Gene=='AKR1C3'
        ax.add_patch(Rectangle((0,y-.43),1,.9,facecolor='#F4E4E0' if selected else '#F5F7F8' if i%2==0 else 'white',edgecolor='none'))
        delta=r.P_Rank-r.TIDPC_Rank
        for x,label in [(.10,f'{r.TIDPC_Rank:g}'),(.43,r.Gene),(.81,f'{delta:+g}' if delta else '0')]:
            ax.text(x,y,label,fontsize=5.8,ha='center',va='center',color=RED if selected else p.INK,fontweight='bold' if selected else 'normal')
    hit_rank=top.loc[top.Gene.eq('AKR1C3')].iloc[0]
    heading(fig,.755,.95,'d','Docking and binding pose')
    score_ax=fig.add_axes([.78,.865,.19,.065])
    score_ax.axhline(0,color='#B6C1C8',lw=.6,zorder=0)
    for i,r in enumerate(top.sort_values('Docking_Score').itertuples()):
        selected=r.Gene=='AKR1C3'
        score_ax.scatter(r.Docking_Score,0 if selected else ((i%3)-1)*.08,s=24 if selected else 14,c=RED if selected else p.TIDPC,edgecolors='white',linewidths=.4,zorder=3)
    value=float(hit_rank.Docking_Score)
    score_ax.annotate(f'AKR1C3 ({value:.2f})',(value,0),xytext=(value,.43),ha='center',fontsize=5.6,color=RED,fontweight='bold')
    score_ax.set(xlim=(0,-8),ylim=(-.5,.8),xticks=[0,-2,-4,-6,-8],yticks=[])
    score_ax.spines[['left','right','top']].set_visible(False)
    score_ax.set_xlabel('Glide docking score (kcal/mol)',fontsize=5.7,labelpad=2)
    score_ax.tick_params(labelsize=5.6,length=2,pad=1)
    # Keep the pose bottom above panel a's x-axis title; imshow preserves aspect.
    pose_ax=fig.add_axes([.755,.585,.225,.240]);pose_ax.imshow(Image.open(paths['pose']));pose_ax.axis('off')
    arrow_x=.78+.19*value/-8
    fig.add_artist(ConnectionPatch(xyA=(arrow_x,.875),coordsA=fig.transFigure,xyB=(arrow_x,.835),coordsB=fig.transFigure,arrowstyle='-|>',mutation_scale=9,color=RED,lw=.9))
    heading(fig,.025,.527,'e','MD structural stability')
    trajectories={name:read_ligand_rmsd(paths['MD_'+name]) for name in ['Pristimerin','QBO']}
    protein={name:read_ligand_rmsd(paths['MD_'+name],'C-Alpha') for name in trajectories}
    for name,(times,values) in trajectories.items():
        assert np.array_equal(times,protein[name][0])
        pd.DataFrame({'Time_ns':times,'Ligand_RMSD_A':values,'Protein_CA_RMSD_A':protein[name][1]}).to_csv(OUT/f'Fig5_MD_{name}_raw.csv',index=False)
    reference=trajectories['QBO'][0]
    start=max(t[0] for t,y in trajectories.values());end=min(200.,*(t[-1] for t,y in trajectories.values()))
    common=reference[(reference>=start)&(reference<=end)]
    aligned=pd.DataFrame({'Time_ns':common})
    for series,y,label,suffix in [(trajectories,.317,'Protein-aligned ligand','_RMSD_A'),(protein,.102,'Protein Cα','_Protein_CA_RMSD_A')]:
        ax=fig.add_axes([.065,y,.18,.155])
        for name,color in [('Pristimerin',RED),('QBO','#7398BA')]:
            times,values=series[name]
            aligned[name+suffix]=np.interp(common,times,values)
            ax.plot(common,aligned[name+suffix],color=color,lw=.6,label=name,alpha=.9)
        ymax=np.ceil(max(aligned[n+suffix].max() for n in series)*2)/2
        ax.set(xlim=(0,200),ylim=(0,ymax),xticks=[0,50,100,150,200],ylabel='RMSD (Å)')
        ax.set_title(label,fontsize=6,pad=4)
        ax.tick_params(labelsize=5.5,length=2,pad=1)
        if series is trajectories:
            ax.tick_params(labelbottom=False)
            ax.legend(fontsize=5.2,frameon=False,loc='upper left',ncol=2,bbox_to_anchor=(-.03,1.35),handlelength=1.3,columnspacing=1)
        else:ax.set_xlabel('Time (ns)')
    assert len(common)==1001 and np.all(np.diff(common)>0)
    aligned.to_csv(OUT/'Fig5_MD_aligned.csv',index=False)
    heading(fig,.285,.527,'f','AKR1C3 CETSA validation')
    wb=Image.open(paths['WB']).convert('RGBA')
    # Remove transparent canvas margins only; all visible pixels are retained.
    wb_bbox=wb.getchannel('A').getbbox();wb=wb.crop(wb_bbox)
    ax=fig.add_axes([.275,.177,.455,.285]);ax.imshow(wb);ax.axis('off')
    for dose,y in [(100,.317),(20,.102)]:
        ax=fig.add_axes([.785,y,.195,.155])
        for condition,color in [('Pristimerin','#C77E79'),('DMSO','#7CA5C5')]:
            d=cetsa[(cetsa.Dose_uM==dose)&(cetsa.Condition==condition)].sort_values('Temperature_C')
            c=curves[(curves.Dose_uM==dose)&(curves.Condition==condition)].sort_values('Temperature_C')
            ax.plot(c.Temperature_C,c.Fitted_signal,color=color,lw=.85,label=condition)
            ax.errorbar(d.Temperature_C,d['mean'],yerr=d['std'],fmt='o',ms=2,color=color,capsize=1.5,elinewidth=.6,zorder=3)
        ax.axhline(50,color='#BBC5CE',ls='--',lw=.5)
        ax.set(xlim=(36,56),ylim=(-10,145),xticks=[37,43,49,55],yticks=[0,50,100],ylabel='Relative signal (%)')
        ax.tick_params(labelsize=5,length=2,pad=1)
        delta=shifts.loc[shifts.Dose_uM==dose,'Delta_Tm_C'].iloc[0]
        ax.set_title(f'{dose} μM | ΔTm = {delta:+.2f} °C',fontsize=5.8,pad=5)
        ax.legend(loc='upper right',fontsize=4.3,frameon=False,handlelength=1.1,labelspacing=.1,borderaxespad=.2)
        if dose==20:ax.set_xlabel('Temperature (°C)',fontsize=6)
        else:ax.tick_params(labelbottom=False)
    curves.to_csv(OUT/'Fig5_CETSA_fitted_curves.csv',index=False)
    shifts.to_csv(OUT/'Fig5_CETSA_delta_Tm.csv',index=False)
    (OUT/'Fig5_CETSA_sigmoid_fit.json').write_text(json.dumps({'experiment':'261022 R1 + 261028 R1/R2; mean +/- SD, n=3','normalization':'matched DMSO 37 C; no Vinculin correction','fits':pd.read_csv(OUT/'CETSA_261022_261028_combined/CETSA_combined_sigmoid_parameters.csv').to_dict('records'),'limitations':'8-bit signal clipping and sparse transition sampling; descriptive T50 shifts'},indent=2),encoding='utf-8')
    # Match the inter-row whitespace to the measured title/table gap in c.
    fig.canvas.draw()
    renderer=fig.canvas.get_renderer()
    title_c=next(t for t in fig.texts if t.get_text()=='TIDPC top-10 candidates')
    reference_gap=title_c.get_window_extent(renderer).y0-fig.axes[2].get_window_extent(renderer).y1
    first_bottom=min(fig.axes[0].xaxis.label.get_window_extent(renderer).y0,pose_ax.get_window_extent(renderer).y0)
    second_titles=[t for t in fig.texts if abs(t.get_position()[1]-.527)<1e-6]
    second_top=max(t.get_window_extent(renderer).y1 for t in second_titles)
    shift=(first_bottom-reference_gap-second_top)/fig.bbox.height
    for ax in fig.axes[5:]:
        box=ax.get_position();ax.set_position([box.x0,box.y0+shift,box.width,box.height])
    for t in second_titles:
        x,y=t.get_position();t.set_position((x,y+shift))
    for ext in ['svg','pdf','png','tiff']:
        kwargs={'pil_kwargs':{'compression':'tiff_lzw'}} if ext=='tiff' else {}
        fig.savefig(OUT/f'Fig5_pristimerin.{ext}',dpi=450,**kwargs)
    plt.close(fig)
    top.to_csv(OUT/'Fig5_shortlist_source.csv',index=False);cetsa.to_csv(OUT/'Fig5_CETSA_source.csv',index=False)
    qa.update({'panels':6,'network_nodes':len(G),'displayed_edge_records':len(clean),'omitted_self_loops':len(edges)-len(clean),
               'CETSA_values':len(cetsa),'CETSA_Delta_Tm_C':shifts.to_dict('records'),'WB_transparent_crop_bbox':wb_bbox,'CETSA_error_bars':'SD, n=3','embedded_images':['docking.png','CETSA_261022_261028_combined/CETSA_three_repeats_WB.png'],
               'MD':{'metrics':['Ligand_wrt_protein','C-Alpha'],'reference':'own starting structure','raw_frames':{k:len(v[0]) for k,v in trajectories.items()},'raw_maxima_A':{k:{'ligand':float(v[1].max()),'protein_CA':float(protein[k][1].max())} for k,v in trajectories.items()},'aligned_frames':len(common),'alignment':'Pristimerin linearly interpolated onto QBO times within 0–200 ns; no smoothing','last_aligned_ns':float(common[-1])},
               'input_hashes':{k:hashlib.sha256(v.read_bytes()).hexdigest() for k,v in paths.items()}})
    (OUT/'Fig5_data_QA.json').write_text(json.dumps(qa,indent=2),encoding='utf-8')
    print('Fig5 exported: six panels, 99 network nodes, supplied images and 56 CETSA values.')

if __name__=='__main__':main()
