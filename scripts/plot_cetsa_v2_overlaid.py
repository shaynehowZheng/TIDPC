"""Overlay the two CETSA repeats using the matched DMSO-37 reference data."""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'results/figures/fig5/CETSA_v2_DMSO37_reference'
data=pd.read_csv(OUT/'CETSA_v2_normalized_signals.csv')
curves=pd.read_csv(OUT/'CETSA_v2_fitted_curves.csv')
shifts=pd.read_csv(OUT/'CETSA_v2_delta_Tm.csv')
plt.rcParams.update({'font.family':'Arial','font.size':8,'svg.fonttype':'none','pdf.fonttype':42,'axes.spines.top':False,'axes.spines.right':False})
# Warm coral/apricot for treatment; cool blue/lavender for matched controls.
styles=[('Pristimerin',1,'#C77E79','o'),('Pristimerin',2,'#D6A16D','s'),
        ('DMSO',1,'#7CA5C5','o'),('DMSO',2,'#9B91BE','s')]
fig,axes=plt.subplots(1,2,figsize=(8.2,3.9),sharey=True)
fig.subplots_adjust(left=.09,right=.98,bottom=.22,top=.84,wspace=.17)
for ax,dose in zip(axes,[100,20]):
    for condition,repeat,color,marker in styles:
        select=lambda df:df[(df.Dose_uM==dose)&(df.Repeat==repeat)&(df.Condition==condition)].sort_values('Temperature_C')
        d=select(data);c=select(curves)
        ax.plot(c.Temperature_C,c.Fitted_signal,color=color,lw=1.45,label=f'{condition} · Repeat {repeat}')
        ax.scatter(d.Temperature_C,d.Relative_signal_percent,s=24,color=color,marker=marker,edgecolor='white',linewidth=.45,zorder=3)
    ax.axhline(50,color='#BBC5CE',ls='--',lw=.7,zorder=0)
    ax.set(xlim=(35,69),ylim=(-5,140),xticks=[37,42,47,52,57,62,67],yticks=[0,50,100],xlabel='Temperature (°C)')
    ax.set_title(f'Pristimerin {dose} μM',fontsize=11,fontweight='bold',pad=22)
    s=shifts[shifts.Dose_uM==dose].sort_values('Repeat')
    ax.text(.5,1.025,'ΔTm: '+ '  |  '.join(f"R{int(r.Repeat)} {r.Delta_Tm_C:+.2f} °C" for r in s.itertuples()),transform=ax.transAxes,ha='center',fontsize=8,color='#715D58')
    ax.legend(loc='upper right',frameon=False,fontsize=6.8,handlelength=1.7,labelspacing=.35,borderaxespad=.4)
    ax.tick_params(length=3,labelsize=7)
axes[0].set_ylabel('Relative AKR1C3 signal (%)')
fig.text(.5,.055,'Background-corrected AKR1C3; no Vinculin normalisation\nEach repeat uses its matched 37 °C DMSO = 100%; repeats fitted separately',ha='center',fontsize=7,color='#59636E')
for ext in ['svg','pdf','png']:
    fig.savefig(OUT/f'Pristimerin_CETSA_v2_overlaid.{ext}',dpi=350)
plt.close(fig)
print('Exported overlaid CETSA SVG, PDF and PNG; original fits preserved.')
