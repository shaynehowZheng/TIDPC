"""Standalone vector panel a, sized for the reserved Figure 2 column."""
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch,Circle,Ellipse,Rectangle,FancyArrowPatch
import figure_palette as p

def draw(ax):
    ax.set(xlim=(0,1),ylim=(0,1));ax.axis('off')
    def text(x,y,s,size=6.2,**kw):ax.text(x,y,s,fontsize=size,color=p.INK,va='center',**kw)
    def card(y,h,title,number,color):
        ax.add_patch(FancyBboxPatch((.035,y),.93,h,boxstyle='round,pad=.008,rounding_size=.015',facecolor=color,edgecolor='#CBD5DB',lw=.65))
        ax.add_patch(Ellipse((.10,y+h-.029),.060,.0226,facecolor='#FFFFFF',edgecolor='#A7B5BF',lw=.6))
        text(.10,y+h-.029,str(number),6.5,ha='center',fontweight='bold')
        text(.155,y+h-.029,title,6.6,fontweight='bold')
    def arrow(y1,y2):
        ax.add_patch(FancyArrowPatch((.50,y1),(.50,y2),arrowstyle='-|>',mutation_scale=7,lw=.7,color='#8D9DA5'))
    text(.02,.982,'a',9,fontweight='bold');text(.12,.982,'Benchmark & ablation',7.1,fontweight='bold')
    card(.738,.205,'PISA response data',1,'#F8F0E7')
    # Lysate: an open sample vessel with soluble proteins. Cell: intact membrane.
    ax.plot([.12,.12,.28,.28],[.875,.816,.816,.875],color='#819BAD',lw=1)
    ax.add_patch(Rectangle((.122,.817),.156,.024,facecolor='#D9E8EE',edgecolor='none'))
    for x,y in [(.15,.829),(.20,.842),(.245,.827)]:ax.add_patch(Circle((x,y),.008,facecolor=p.THERMAL_P,edgecolor='none'))
    ax.add_patch(Ellipse((.66,.849),.13,.049,facecolor='#E6EEFA',edgecolor=p.HIT_PPI,lw=.8))
    ax.add_patch(Ellipse((.66,.849),.044,.017,facecolor='#A9BDDA',edgecolor='none'))
    text(.20,.793,'Lysate · 50',6,ha='center');text(.68,.793,'Cell · 66',6,ha='center')
    text(.50,.756,'Same responsive candidates per compound',5.3,ha='center')
    arrow(.728,.711)
    card(.401,.300,'Compare evidence',2,'#F0F2F7')
    text(.10,.637,'REFERENCE METHODS',5.0,fontweight='bold')
    entries=[('Thermal effect',p.THERMAL_EFFECT,.608),('PPI PageRank',p.HIT_PPI,.578),('Network degree',p.DEGREE,.548),
             ('Thermal p-value',p.THERMAL_P,.485),('DWPR',p.DISEASE,.455),('TIDPC',p.TIDPC,.425)]
    text(.10,.516,'COMPONENT ABLATION',5.0,fontweight='bold')
    for name,color,y in entries:
        text(.27,y,name,6.0,fontweight='bold' if name=='TIDPC' else 'normal')
        if name.startswith('Thermal'):
            for j,w in enumerate([.085,.055,.07]):ax.plot([.11,.11+w],[y+.008-j*.008]*2,color=color,lw=1.2)
        elif name=='TIDPC':
            ax.plot(.135,y,'s',color=p.THERMAL_P,ms=2.8);ax.plot(.19,y,'o',color=p.DISEASE,ms=2.8)
        else:
            for a,b in [((.115,y-.008),(.17,y+.009)),((.17,y+.009),(.21,y-.009)),((.115,y-.008),(.21,y-.009))]:
                ax.plot([a[0],b[0]],[a[1],b[1]],color=color,lw=.6)
            for x,dy in [(.115,-.008),(.17,.009),(.21,-.009)]:ax.plot(x,y+dy,'o',color=color,ms=2)
    arrow(.391,.371)
    card(.164,.198,'Score and rank',3,'#EFF5F5')
    text(.12,.299,'Rank',5.3);text(.36,.299,'Candidate score',5.3)
    for j,w in enumerate([.40,.31,.21]):
        y=.272-j*.027;text(.145,y,str(j+1),6,ha='center')
        ax.plot([.26,.26+w],[y,y],color='#8DB9BA',lw=3,solid_capstyle='butt')
        if j!=1:ax.plot(.82,y,'D',color=p.TARGET,ms=3)
    ax.plot(.13,.183,'D',color=p.TARGET,ms=2.8);text(.21,.183,'Annotated target · illustrative',5.0)
    arrow(.154,.136)
    card(.015,.113,'Measure target retrieval',4,'#E7F1EE')
    text(.5,.071,'AUC   ·   Hit@K   ·   Recall@K',6.1,ha='center',fontweight='bold')
    text(.5,.029,'Compare methods across compounds',5.4,ha='center')

def export(path):
    fig=plt.figure(figsize=(183*.245/25.4,195*.61/25.4))
    draw(fig.add_axes([0,0,1,1]))
    fig.savefig(path/'Fig2a_workflow.svg',transparent=True)
    fig.savefig(path/'Fig2a_workflow.png',dpi=400,transparent=False)
    plt.close(fig)
