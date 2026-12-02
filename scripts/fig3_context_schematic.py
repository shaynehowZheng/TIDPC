"""Editable visual explanation of the fixed-input disease-context control."""
import numpy as np
from matplotlib.patches import Circle, FancyBboxPatch, FancyArrowPatch
import figure_palette as p

def schematic(ax):
    ax.set(xlim=(0,1),ylim=(0,1));ax.axis('off')
    def label(x,y,s,size=6.5,color=p.INK,**kwargs):
        ax.text(x,y,s,fontsize=size,color=color,ha='center',va='center',**kwargs)
    def arrow(a,b,color='#8C9AA3'):
        ax.add_patch(FancyArrowPatch(a,b,arrowstyle='-|>',mutation_scale=7,lw=.8,color=color))
    def panel(x,y,w,h,color):
        ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle='round,pad=.008,rounding_size=.022',
            facecolor=color,edgecolor='#D0D9DD',lw=.65))
    def capsule(x,y,scale=1):
        w,h=.075*scale,.032*scale
        ax.add_patch(FancyBboxPatch((x-w/2,y-h/2),w,h,boxstyle=f'round,pad=0,rounding_size={h/2}',
            facecolor=p.THERMAL_LIGHT,edgecolor=p.THERMAL_P,lw=.9))
        ax.plot([x,x],[y-h/2,y+h/2],color=p.THERMAL_P,lw=.75)
        ax.plot([x-w*.27,x-w*.08],[y,y],color=p.THERMAL_P,lw=2.5)
    def net(cx,cy,disease=None,links=(),scale=1):
        pts=np.array([[-.105,.03],[-.045,.095],[.06,.075],[.09,-.045],[-.01,-.085],[-.10,-.055]])*scale+[cx,cy]
        for i,j in [(0,1),(1,2),(2,3),(3,4),(4,5),(5,0),(1,4)]:
            ax.plot(*pts[[i,j]].T,color='#A7B5BF',lw=.85,zorder=2)
        for x,y in pts:
            ax.add_patch(Circle((x,y),.016,facecolor=p.THERMAL_LIGHT,edgecolor=p.THERMAL_P,lw=.8,zorder=4))
        if disease:
            d=(cx+.145,cy+.005)
            for i in links:ax.plot([pts[i,0],d[0]],[pts[i,1],d[1]],color=p.DISEASE,ls='--',lw=.85,zorder=2)
            ax.add_patch(Circle(d,.032,facecolor=p.DISEASE_LIGHT,edgecolor=p.DISEASE,lw=1,zorder=5))
            label(*d,disease,5.8,zorder=6)
    label(.025,.985,'a',10,fontweight='bold')
    label(.52,.985,'Disease-context control',8.2,fontweight='bold')
    panel(.045,.72,.91,.20,'#F0F5F7')
    capsule(.145,.825,1.25);label(.15,.756,'Compound',6)
    arrow((.22,.825),(.30,.825))
    for j,w in enumerate([.11,.075,.09,.05]):
        y=.87-j*.027
        ax.add_patch(Circle((.34,y),.008,facecolor=p.THERMAL_P,edgecolor='none'))
        ax.plot([.365,.365+w],[y,y],color=p.THERMAL_P,lw=2.1,solid_capstyle='round')
    label(.405,.756,'Thermal evidence',6)
    arrow((.51,.825),(.595,.825))
    # Input network has no disease node; both downstream runs retain this topology.
    net(.755,.838,scale=.65)
    label(.765,.753,'Candidate PPI network',5.8)
    ax.plot([.50,.50],[.712,.675],color='#8C9AA3',lw=.8)
    ax.plot([.255,.745],[.675,.675],color='#8C9AA3',lw=.8)
    arrow((.255,.675),(.255,.625));arrow((.745,.675),(.745,.625))
    panel(.045,.275,.415,.34,'#EAF4F2');panel(.54,.275,.415,.34,'#F2EFF6')
    label(.252,.582,'Assigned disease',7.2,fontweight='bold',color=p.TIDPC)
    label(.747,.582,'Random diseases',7.2,fontweight='bold',color='#756588')
    net(.225,.445,'D',[1,2,3]);net(.720,.445,'Di',[0,2,4])
    label(.25,.325,'One specified context',6.2)
    label(.745,.325,'D1 ... D50 · separate runs',6.0)
    arrow((.252,.265),(.252,.215),p.TIDPC);arrow((.747,.265),(.747,.215),p.DEGREE)
    panel(.07,.105,.37,.105,'#EAF4F2');panel(.55,.105,.37,.105,'#F2EFF6')
    label(.255,.158,'1 assigned AUC',6.7,color=p.TIDPC,fontweight='bold')
    label(.735,.158,'50 AUCs → median',6.5,color='#756588',fontweight='bold')
    label(.50,.059,'Same compound, thermal evidence and PPI',6.5)
    label(.50,.020,'Only the disease node and its associations change',6.0)
