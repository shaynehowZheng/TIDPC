"""Two in-house case studies: experimental inputs, exported core PPI, shortlist."""
from pathlib import Path
import shutil,json,sys
import xml.etree.ElementTree as ET
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch,Circle,FancyArrowPatch,Rectangle
import figure_palette as p

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'results/figures/fig4'
AUDIT=ROOT/'artifacts/fig4_cases'
W,H=183,155
sys.path.insert(0,str(ROOT))
from src.tidpc.ranking import add_tidpc_consensus_rank_for_drug
from fig4_molecules import molecule
CANDIDATE_TEAL = "#287F80"
OFF_TARGETS = {"GSK3A", "CAMK2D", "CAMK2G"}

def read_candidates(drug):
    frame=pd.read_csv(ROOT/f"results/unsupervised_analysis/{drug}/{drug}_Candidates_Rank.csv",float_precision="round_trip")
    return add_tidpc_consensus_rank_for_drug(frame,mode="normalized_mean",thermal_basis="adjusted").sort_values(["TIDPC_Rank","Gene"])
TARGET_RED = "#BC7068"  # Deeper macaron red for readable Fig4 target labels.
DISEASE_LIGHT = "#E5EFF8"  # Matches Fig1 disease-input background.

def nearby_labels(ax,labels,points,segments=(),bounds=None):
    """Place transparent labels near anchors, penalising nodes/edges and labels."""
    from matplotlib.font_manager import FontProperties
    from matplotlib.transforms import Bbox
    from matplotlib.path import Path as MPath
    fig=ax.figure;fig.canvas.draw();renderer=fig.canvas.get_renderer()
    px=fig.dpi/72;occupied=[]
    pts=ax.transData.transform(np.asarray(points))
    lines=[MPath(ax.transData.transform(np.asarray(s))) for s in segments]
    area=ax.get_window_extent() if bounds is None else Bbox(ax.transData.transform([[bounds[0],bounds[1]],[bounds[2],bounds[3]]]))
    for anchor,label,color,bold in labels:
        prop=FontProperties(family='Arial',size=5.2,weight='bold' if bold else 'normal')
        w,h,desc=renderer.get_text_width_height_descent(label,prop,False);h+=desc+2*px
        origin=ax.transData.transform(anchor);choices=[]
        for radius in [5,7,10,13]:
            for dx,dy in [(1,0),(-1,0),(0,1),(0,-1),(1,1),(-1,1),(1,-1),(-1,-1)]:
                ha='left' if dx>0 else 'right' if dx<0 else 'center'
                center=origin+np.array([dx,dy])*radius*px
                x0=center[0] if dx>0 else center[0]-w if dx<0 else center[0]-w/2
                bb=Bbox.from_bounds(x0-1*px,center[1]-h/2,w+2*px,h)
                overlap=sum(bb.overlaps(b) for b in occupied)
                dots=sum(bb.contains(*pt) for pt in pts)
                edges=sum(line.intersects_bbox(bb,filled=False) for line in lines)
                outside=not(area.contains(bb.x0,bb.y0) and area.contains(bb.x1,bb.y1))
                score=overlap*10000+dots*300+edges*120+outside*20000+radius+abs(dy)*.2
                choices.append((score,dx*radius,dy*radius,ha,bb))
        _,dx,dy,ha,bb=min(choices,key=lambda z:z[0]);occupied.append(bb)
        ax.annotate(label,anchor,xytext=(dx,dy),textcoords='offset points',ha=ha,va='center',fontsize=5.2,color=color,fontweight='bold' if bold else 'normal',zorder=20)

def text(ax,x,y,s,size=7,color=p.INK,weight='normal',ha='left',**kw):
    return ax.text(x,y,s,fontsize=size,color=color,fontweight=weight,ha=ha,va='center',**kw)

def box(ax,x,y,w,h,face,edge='none'):
    ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle='round,pad=0,rounding_size=1.4',facecolor=face,edgecolor=edge,lw=.65))

def arrow(ax,x,y,x2,y2):
    ax.add_patch(FancyArrowPatch((x,y),(x2,y2),arrowstyle='-|>',mutation_scale=9,color='#88989E',lw=.85))

def load(drug):
    base=ROOT/'results/unsupervised_analysis'/drug
    read=lambda suffix:pd.read_csv(base/f'{drug}_{suffix}.csv',float_precision='round_trip')
    f=read_candidates(drug);nodes=read('Core_Subnetwork_Nodes');edges=read('Core_Subnetwork_Edges');pos=read('Core_Subnetwork_Layout_Positions');full=read('Subnetwork_Nodes')
    disease=full.loc[full.Is_Disease.astype(str).str.lower().isin(['true','1','1.0']),'Node_Name'].iloc[0]
    assert len(f.Gene.unique())==len(f) and list(f.head(10).TIDPC_Rank)==list(range(1,11))
    assert set(pos.Node)==set(nodes.Gene) and set(edges.Source)|set(edges.Target)<=set(nodes.Gene)
    return f,nodes,edges,pos,disease

def inputs(fig,ax,drug,f,disease,y):
    source=pd.read_csv(ROOT/f'data/processed/test/{drug}.csv',float_precision='round_trip')
    threshold=-np.log10(.05)
    source['Responsive']=source.log10_adjp>threshold
    targets=set(f.loc[f.Is_True_Target.eq(1),'Gene'])
    source['Annotated_target']=source['Gene Symbol'].isin(targets)
    source['Candidate_off_target']=source['Gene Symbol'].isin(OFF_TARGETS) & (drug=='Bireociclib')
    match=f.merge(source,left_on='Gene',right_on='Gene Symbol',validate='one_to_many')
    match=match[np.isclose(match.Signed_log2FC,match.log2_FC,atol=1e-6)&np.isclose(match.log10_adjp_x,match.log10_adjp_y,atol=1e-6)]
    assert len(match)==len(f) and match.Responsive.all()
    assert np.allclose(match.Signed_log2FC,match.log2_FC,atol=1e-6)
    assert np.allclose(match.log10_adjp_x,match.log10_adjp_y,atol=1e-6)
    source.assign(Compound=drug).to_csv(OUT/f'Fig4_{drug}_volcano_source.csv',index=False)
    v=fig.add_axes([11/W,(y+15)/H,44/W,32/H])
    for mask,col,size,alpha in [(~source.Responsive,'#DDE2E6',3,.65),(source.Responsive&~source.Annotated_target&~source.Candidate_off_target,'#59636E',4,1),(source.Responsive&source.Annotated_target,TARGET_RED,4,1),(source.Responsive&source.Candidate_off_target,CANDIDATE_TEAL,4,1)]:
        v.scatter(source.loc[mask,'log2_FC'],source.loc[mask,'log10_adjp'],s=size,c=col,alpha=alpha,edgecolors='none',rasterized=False)
    v.axhline(threshold,color='#6D7A83',ls='--',lw=.7,zorder=3)
    v.text(.99,threshold+.13,'Adjusted P = 0.05',transform=v.get_yaxis_transform(),ha='right',fontsize=4.9,color='#59636E')
    highlight=source[source.Responsive&(source.Annotated_target|source.Candidate_off_target)]
    extent=max(abs(source.log2_FC.min()),abs(source.log2_FC.max()))*1.12
    v.set(xlim=(-extent,extent),ylim=(-.12,float(source.log10_adjp.max())*1.17))
    v.set_xlabel('log2 fold change',fontsize=6,labelpad=2);v.set_ylabel('−log10 adjusted P',fontsize=6,labelpad=2)
    v.spines[['top','right']].set_visible(False);v.tick_params(labelsize=5.5,length=2,pad=1)
    labels=[((r.log2_FC,r.log10_adjp),r[1],CANDIDATE_TEAL if drug=='Bireociclib' and r[1] in OFF_TARGETS else TARGET_RED,False) for r in highlight.sort_values('log10_adjp',ascending=False).itertuples(index=False)]
    nearby_labels(v,labels,source[['log2_FC','log10_adjp']].to_numpy())
    text(ax,31,y+6,f'{int(source.Responsive.sum()):,} responsive → {len(f)} ranked',6,weight='bold',ha='center')
    box(ax,11,y-7,40,10,DISEASE_LIGHT)
    ax.add_patch(Circle((15,y-2),2,facecolor=p.DISEASE,edgecolor='white',lw=.7))
    text(ax,15,y-2,'D',6,color='white',weight='bold',ha='center')
    text(ax,31,y,'Assigned disease',5.8,color='#466B8D',ha='center')
    text(ax,34,y-4,disease.capitalize(),7,weight='bold',ha='center')
    arrow(ax,57,y+31,63,y+24);arrow(ax,57,y-1,63,y+17)

def network(ax,nodes,edges,pos,y,f,drug):
    # Rescale supplied coordinates to the panel; no edge or node is inferred.
    xy=pos.set_index('Node')[['X','Y']]
    lo=xy.min();span=xy.max()-lo
    coords={gene:(69+(row.X-lo.X)/span.X*40,y+12+(row.Y-lo.Y)/span.Y*26) for gene,row in xy.iterrows()}
    for row in edges.itertuples():
        a,b=coords[row.Source],coords[row.Target]
        ax.plot([a[0],b[0]],[a[1],b[1]],color='#A9B6BF',lw=.8,zorder=2)
    offsets={'CAMK2D':(0,3),'CAMK2G':(0,-3),'GSK3A':(0,3),'CDK4':(-2,3),'CDK2':(1,-3),'AKT1':(-1,3),'HSP90AB1':(3,-3),'MAPK8':(0,3),'CSNK2A2':(0,3),'PIP4K2C':(0,-3),'ZRANB2':(0,-3),
             'TUBA1A':(0,-3),'TUBB4B':(-2,3),'TUBB':(-3,0),'MAP2K2':(0,3),'TUBA1C':(0,3),'TUBB2A':(1,-3),'TUBA4A':(0,3),'ACTB':(0,-3),'MAP2K1':(0,3),'TUBB3':(2,-3)}
    offsets['HSP90AB1']=(5,2)
    offsets['CAMK2D']=(2,-3)
    if 'MTOR' in coords:
        offsets.update({'TUBB':(0,3),'TUBA1A':(1,3),'TUBB4B':(-1,3),'TUBA4A':(-1,-3),'TUBB2A':(0,3),'ACTB':(0,-3),'TUBA1C':(-2,-3),'EEF1A1':(0,-3),'TUBB3':(3,-2),'MTOR':(0,3)})
    if drug=='Bireociclib':offsets.update({'HSP90AB1':(-1,4),'CAMK2G':(1,3),'CAMK2D':(2,-3)})
    labels=[]
    for row in nodes.itertuples():
        x,z=coords[row.Gene];is_top=row.Selection_Type=='TIDPC_TopN';target=row.Is_True_Target==1
        candidate=drug=='Bireociclib' and row.Gene in OFF_TARGETS
        col=CANDIDATE_TEAL if candidate else TARGET_RED if target else p.INK
        is_top=row.Gene in set(f.head(10).Gene)
        ax.add_patch(Circle((x,z),1.35,facecolor='#B9DDDA' if is_top else '#E2E6E9',edgecolor=CANDIDATE_TEAL if candidate else TARGET_RED if target else '#708C95',lw=1.1 if target else .65,zorder=3))
        labels.append(((x,z),row.Gene,col,target or candidate))
    nearby_labels(ax,labels,list(coords.values()),[(coords[r.Source],coords[r.Target]) for r in edges.itertuples()],bounds=(63,y+5,115,y+46))
    arrow(ax,115,y+24,121,y+24)

def shortlist(ax,f,y,drug):
    left,right=124,180
    box(ax,left,y+43,right-left,8,'#E0EFEB')
    for x,label in [(127,'Rank'),(139,'Symbol'),(155,'Annotated\ntarget'),(172,'Rank change\nfrom adj. P')]:text(ax,x,y+47,label,5.8,weight='bold',ha='center',linespacing=1.1)
    for i,row in enumerate(f.head(10).itertuples()):
        z=y+40.8-i*3.85
        candidate=drug=='Bireociclib' and row.Gene in OFF_TARGETS
        if candidate:ax.add_patch(Rectangle((left,z-1.9),right-left,3.85,facecolor='#E1F0ED',edgecolor='none'))
        elif i%2==0:ax.add_patch(Rectangle((left,z-1.9),right-left,3.85,facecolor='#F5F7F8',edgecolor='none'))
        text(ax,127,z,str(int(row.TIDPC_Rank)),6.3,ha='center',color='#59636E')
        text(ax,133,z,row.Gene,6.4,weight='bold',color=CANDIDATE_TEAL if candidate else TARGET_RED if row.Is_True_Target==1 else p.INK)
        text(ax,155,z,'Yes' if row.Is_True_Target==1 else 'No',6.2,color=TARGET_RED if row.Is_True_Target==1 else '#7B858D',ha='center')
        delta=row.P_Rank-row.TIDPC_Rank
        assert np.isclose(delta,row.TIDPC_Rank_Change_From_P)
        text(ax,172,z,f'{delta:+g}' if delta else '0',6.4,color=p.TIDPC if delta>0 else TARGET_RED if delta<0 else '#7B858D',ha='center')

def main():
    OUT.mkdir(parents=True,exist_ok=True);backup=AUDIT/'previous';backup.mkdir(parents=True,exist_ok=True)
    for suffix in ['svg','png','pdf']:
        path=OUT/f'Fig4_inhouse_itsa.{suffix}'
        if path.exists() and not (backup/path.name).exists():shutil.copy2(path,backup/path.name)
    plt.rcParams.update({'font.family':'Arial','font.size':7,'svg.fonttype':'none','pdf.fonttype':42})
    fig=plt.figure(figsize=(W/25.4,H/25.4));ax=fig.add_axes([0,0,1,1]);ax.set(xlim=(0,W),ylim=(0,H));ax.axis('off')
    for x,w,label,col in [(3,52,'Experimental inputs',p.THERMAL_P),(64,50,'Core PPI subnetwork',p.DEGREE),(124,56,'TIDPC top-10 candidates',p.TIDPC)]:
        text(ax,x+w/2,150,label,8,weight='bold',ha='center');ax.plot([x,x+w],[146,146],color=col,lw=1.4)
    sources=[];checks=[];structures=[]
    for drug,y,letter in [('Abemaciclib',83,'a'),('Bireociclib',12,'b')]:
        f,n,e,pos,disease=load(drug)
        text(ax,3,y+57,letter,10,weight='bold');text(ax,9,y+57,drug,9,weight='bold',color=p.TIDPC)
        structures.append(molecule(fig,drug,[38/W,(y+52)/H,26/W,9/H],OUT))
        text(ax,124,y+57,'Reported-target recovery' if drug=='Abemaciclib' else 'Candidate off-target prioritisation',6.5,weight='bold',color=p.TIDPC)
        inputs(fig,ax,drug,f,disease,y);network(ax,n,e,pos,y,f,drug);shortlist(ax,f,y,drug)
        f.to_csv(OUT/f'Fig4_{drug}_adjusted_candidates.csv',index=False)
        sources.append(f.head(10)[['Gene','TIDPC_Rank','P_Rank','TIDPC_Rank_Change_From_P','Is_True_Target','Signed_log2FC']].assign(Compound=drug,Disease=disease))
        checks.append(dict(compound=drug,candidates=len(f),core_nodes=len(n),core_edges=len(e),annotated_in_top10=int(f.head(10).Is_True_Target.sum()),disease=disease))
    ax.plot([3,180],[74.5,74.5],color='#D9E0E4',lw=.7)
    for suffix in ['svg','png','pdf']:fig.savefig(OUT/f'Fig4_inhouse_itsa.{suffix}',dpi=450)
    plt.close(fig)
    pd.concat(sources).to_csv(OUT/'Fig4_case_shortlists_source.csv',index=False)
    root=ET.parse(OUT/'Fig4_inhouse_itsa.svg').getroot();ns={'s':'http://www.w3.org/2000/svg'}
    assert not root.findall('.//s:image',ns)
    (AUDIT/'verification.json').write_text(json.dumps({'cases':checks,'svg_text_objects':len(root.findall('.//s:text',ns)),'embedded_images':0,'structures':structures},indent=2))

if __name__=='__main__':main()
