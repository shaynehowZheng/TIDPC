"""260924 CETSA: no Vinculin; matched DMSO 37 C normalization."""
from pathlib import Path
import numpy as np
import pandas as pd
from PIL import Image,ImageDraw
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from quantify_cetsa_v2 import fit,sigmoid
ROOT=Path(__file__).resolve().parents[1]
SRC=ROOT/'results/figures/fig5/260924 HepG2+C132温度梯度'
OUT=ROOT/'results/figures/fig5/CETSA_260924_DMSO37_reference'
CONFIG=[(100,1,[535,600,663,721,783,843],789),(100,2,[523,585,647,708,771,835],785),(20,1,[496,560,625,687,749,813],829),(20,2,[522,587,647,710,772,835],773)]
def quantify(scale=1,save=False):
 rows=[]
 for dose,rep,first,y0 in CONFIG:
  p=SRC/f'C132 {dose}uM'/f'260924 {dose}uM AKR1C3 {rep}(Chemiluminescence).tif'
  im=Image.open(p).convert('RGB');a=np.asarray(im.convert('L'),float);dr=ImageDraw.Draw(im)
  spacing=np.median(np.diff(first));xs=first+[round(first[-1]+spacing*k) for k in range(1,9)];ys=[]
  for x in first[:4]:
   yy=np.arange(y0-22,y0+23);pr=a[yy,x-18:x+19].mean(axis=1);w=np.maximum(np.percentile(pr,85)-pr,0);ys.append((yy*w).sum()/w.sum())
  track=np.polyfit(first[:4],ys,1)
  for i,x in enumerate(xs):
   y=round(np.polyval(track,x));hw=round(25*scale);hh=round((12 if (dose,rep)==(20,2) else 20)*scale);x1,x2=x-hw,x+hw;y1,y2=y-hh,y+hh
   gap,strip=(3,4) if (dose,rep)==(20,2) else (5,8)
   offset=gap+strip/2
   upper=np.median(a[y1-gap-strip:y1-gap,x1:x2],axis=0);lower=np.median(a[y2+gap:y2+gap+strip,x1:x2],axis=0)
   w=((np.arange(y1,y2)-(y1-offset))/(y2+offset-(y1-offset)))[:,None];bg=upper[None,:]*(1-w)+lower[None,:]*w;roi=a[y1:y2,x1:x2]
   rows.append(dict(Dose_uM=dose,Repeat=rep,Lane=i+1,Temperature_C=37+5*(i//2),Condition='Pristimerin' if i%2==0 else 'DMSO',X1=x1,X2=x2,Y1=y1,Y2=y2,Integrated_signal=float((bg-roi).sum()),Zero_pixel_fraction=float((roi==0).mean()),Source=p.name))
   dr.rectangle((x1,y1,x2,y2),outline='#C76357',width=2);dr.text((x1,y1-30),str(i+1),fill='red')
   for lo,hi in [(y1-gap-strip,y1-gap),(y2+gap,y2+gap+strip)]:dr.rectangle((x1,lo,x2,hi),outline='#428AB0',width=1)
  if save:im.crop((min(xs)-50,y0-110,max(xs)+50,y0+100)).save(OUT/f'ROI_{dose}uM_repeat{rep}.png')
 df=pd.DataFrame(rows);base=df.loc[df.Condition.eq('DMSO')&df.Temperature_C.eq(37),['Dose_uM','Repeat','Integrated_signal']].rename(columns={'Integrated_signal':'DMSO_37C_baseline'})
 df=df.merge(base,on=['Dose_uM','Repeat'],validate='many_to_one');df['Relative_signal_percent']=100*df.Integrated_signal/df.DMSO_37C_baseline
 return df

def main():
 OUT.mkdir(exist_ok=True);df=quantify(save=True);df.to_csv(OUT/'CETSA_260924_densitometry.csv',index=False)
 plt.rcParams.update({'font.family':'Arial','font.size':9,'svg.fonttype':'none','axes.spines.top':False,'axes.spines.right':False})
 fig,axes=plt.subplots(2,1,figsize=(6.4,7.4),sharex=True);fig.subplots_adjust(left=.15,right=.97,bottom=.09,top=.94,hspace=.32)
 colors={('Pristimerin',1):'#C77E79',('Pristimerin',2):'#D6A16D',('DMSO',1):'#7CA5C5',('DMSO',2):'#9B91BE'}
 fits=[];curves=[];deltas=[];grid=np.linspace(37,67,500)
 for ax,dose in zip(axes,[100,20]):
  by={}
  for cond,rep in colors:
   z=df[(df.Dose_uM==dose)&(df.Repeat==rep)&(df.Condition==cond)].sort_values('Temperature_C');f=fit(z.Temperature_C.to_numpy(),z.Relative_signal_percent.to_numpy());by[(cond,rep)]=f
   fits.append(dict(Dose_uM=dose,Repeat=rep,Condition=cond,**{k:v for k,v in f.items() if k!='parameters'}))
   yy=sigmoid(grid,*f['parameters']);color=colors[(cond,rep)]
   ax.plot(grid,yy,color=color,lw=1.7,label=f'{cond} R{rep}');ax.scatter(z.Temperature_C,z.Relative_signal_percent,color=color,s=27,marker='o' if rep==1 else 's',edgecolors='white',linewidths=.4,zorder=3)
   curves.extend(dict(Dose_uM=dose,Repeat=rep,Condition=cond,Temperature_C=t,Fitted_signal_percent=y) for t,y in zip(grid,yy))
  for rep in [1,2]:deltas.append(dict(Dose_uM=dose,Repeat=rep,DMSO_T50_C=by[('DMSO',rep)]['T50_C'],Pristimerin_T50_C=by[('Pristimerin',rep)]['T50_C'],Delta_Tm_C=by[('Pristimerin',rep)]['T50_C']-by[('DMSO',rep)]['T50_C']))
  ax.set_title(f'Pristimerin {dose} μM',fontweight='bold',loc='left');ax.axhline(50,color='#B5BDC2',lw=.8,ls='--');ax.set_ylim(-8,145);ax.set_xlim(36,68);ax.set_xticks([37,42,47,52,57,62,67]);ax.set_ylabel('Relative AKR1C3 signal (%)');ax.legend(loc='upper right',frameon=False,fontsize=8)
  ax.text(.98,.52,'\n'.join(f"R{x['Repeat']}  ΔTm = {x['Delta_Tm_C']:+.2f} °C" for x in deltas[-2:]),transform=ax.transAxes,ha='right',va='top',fontsize=8.5)
 axes[-1].set_xlabel('Temperature (°C)')
 for ext in ['svg','png','tiff']:
  kwargs={'pil_kwargs':{'compression':'tiff_lzw'}} if ext=='tiff' else {}
  fig.savefig(OUT/f'CETSA_260924_overlaid.{ext}',dpi=300,**kwargs)
 plt.close(fig)
 pd.DataFrame(fits).to_csv(OUT/'CETSA_260924_sigmoid_fits.csv',index=False);pd.DataFrame(curves).to_csv(OUT/'CETSA_260924_fitted_curves.csv',index=False);pd.DataFrame(deltas).to_csv(OUT/'CETSA_260924_delta_Tm.csv',index=False)
 sensitivity=[]
 for scale in [.8,1,1.2]:
  for (dose,rep),g in quantify(scale).groupby(['Dose_uM','Repeat']):
   fs={c:fit(v.Temperature_C.to_numpy(),v.Relative_signal_percent.to_numpy()) for c,v in g.groupby('Condition')}
   sensitivity.append(dict(ROI_scale=scale,Dose_uM=dose,Repeat=rep,Delta_Tm_C=fs['Pristimerin']['T50_C']-fs['DMSO']['T50_C']))
 pd.DataFrame(sensitivity).to_csv(OUT/'ROI_sensitivity.csv',index=False)
 (OUT/'README.md').write_text('Local background subtraction; no Vinculin correction. Both conditions normalized to matched dose/repeat DMSO at 37 C. Four-parameter sigmoid; delta Tm uses 50-percent crossings. Lane order and second major band of 20 uM repeat 2 verified against CETSA整理.png. Red boxes: signal; blue: background. Negative corrected signals retained. TIFFs are 8-bit RGB with black clipping: fitted shifts are descriptive estimates requiring unsaturated raw data for reliable quantitative interpretation. ROI sensitivity exported separately. The multi-band 20 uM repeat 2 uses a 24-pixel-high ROI and nearby 4-pixel background strips with a 3-pixel gap to avoid adjacent bands; other images use 40-pixel-high ROIs and 8-pixel background strips with a 5-pixel gap.',encoding='utf-8')
 print(pd.DataFrame(deltas).to_string(index=False));print('Max zero fraction:',df.Zero_pixel_fraction.max())
if __name__=='__main__':main()
