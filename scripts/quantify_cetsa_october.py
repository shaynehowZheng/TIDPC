from pathlib import Path
import numpy as np,pandas as pd
from PIL import Image,ImageDraw
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from quantify_cetsa_v2 import fit,sigmoid
ROOT=Path(__file__).resolve().parents[1]
configs=[('261022',100,1,455,62,724,744),('261022',20,1,503,62,552,552),('261028',100,1,573,61.5,762,730),('261028',100,2,595,61.5,762,756),('261028',20,1,528,62.5,633,610),('261028',20,2,468,61.5,761,741)]
plt.rcParams.update({'font.family':'Arial','font.size':10,'svg.fonttype':'none','axes.spines.top':False,'axes.spines.right':False})
for date in ['261022','261028']:
 folder=next((ROOT/'results/figures/fig5').glob(date+'*'));rows=[]
 for dt,dose,rep,x0,step,y0,yend in configs:
  if dt!=date:continue
  suffix='' if date=='261022' else '-'+str(rep)
  p=folder/f'{date} AKR1C3 {dose}uM{suffix}(Chemiluminescence).tif';im=Image.open(p).convert('RGB');a=np.asarray(im.convert('L'),float);draw=ImageDraw.Draw(im)
  for lane in range(14):
   x=round(x0+step*lane); yp=y0+(yend-y0)*lane/13
   # Follow local band centre within a narrow corridor; keep constant ROI size.
   ys=np.arange(round(yp)-7,round(yp)+8);prof=a[ys,x-20:x+20].mean(1);weights=np.maximum(np.percentile(prof,90)-prof,0)
   y=round(np.sum(ys*weights)/weights.sum()) if weights.sum()>20 else round(yp)
   hw=25;hh=11 if date=='261028' else 17;x1,x2=x-hw,x+hw;y1,y2=y-hh,y+hh
   up=np.median(a[y1-9:y1-4,x1:x2],axis=0);down=np.median(a[y2+4:y2+9,x1:x2],axis=0);w=np.linspace(0,1,y2-y1)[:,None];bg=up*(1-w)+down*w;roi=a[y1:y2,x1:x2]
   rows.append(dict(Dose_uM=dose,Repeat=rep,Lane=lane+1,Temperature_C=37+3*(lane//2),Condition='Pristimerin' if lane%2==0 else 'DMSO',Integrated_signal=float((bg-roi).sum()),Zero_pixel_fraction=float((roi==0).mean()),X1=x1,X2=x2,Y1=y1,Y2=y2,Source=p.name))
   draw.rectangle((x1,y1,x2,y2),outline='#C76357',width=2);draw.text((x1,y1-18),str(lane+1),fill='red')
  im.crop((x0-40,min(y0,yend)-65,x0+13*step+40,max(y0,yend)+65)).save(folder/f'CETSA_ROI_{dose}uM_R{rep}.png')
 df=pd.DataFrame(rows);df['Relative_signal_percent']=df.groupby(['Dose_uM','Repeat']).Integrated_signal.transform(lambda s:100*s/s.iloc[1]);df.to_csv(folder/'CETSA_densitometry.csv',index=False)
 fig,axes=plt.subplots(2,1,figsize=(6.5,7.5),layout='constrained');fits=[];deltas=[]
 colors={('Pristimerin',1):'#C77E79',('Pristimerin',2):'#D6A16D',('DMSO',1):'#7CA5C5',('DMSO',2):'#9B91BE'}
 for ax,dose in zip(axes,[100,20]):
  annotations=[]
  for rep in sorted(df.Repeat.unique()):
   fs={}
   for cond in ['Pristimerin','DMSO']:
    z=df[(df.Dose_uM==dose)&(df.Repeat==rep)&(df.Condition==cond)];f=fit(z.Temperature_C.to_numpy(),z.Relative_signal_percent.to_numpy());fs[cond]=f;fits.append(dict(Dose_uM=dose,Repeat=rep,Condition=cond,**{k:v for k,v in f.items() if k!='parameters'}));grid=np.linspace(37,55,400);color=colors[cond,rep]
    ax.plot(grid,sigmoid(grid,*f['parameters']),color=color,label=f'{cond} R{rep}',lw=1.8);ax.scatter(z.Temperature_C,z.Relative_signal_percent,color=color,s=28,marker='o' if rep==1 else 's',zorder=3)
   delta=fs['Pristimerin']['T50_C']-fs['DMSO']['T50_C'];deltas.append(dict(Dose_uM=dose,Repeat=rep,DMSO_T50_C=fs['DMSO']['T50_C'],Pristimerin_T50_C=fs['Pristimerin']['T50_C'],Delta_Tm_C=delta));annotations.append(f'R{rep}: ΔTm = {delta:+.2f} °C')
  ax.set(title=f'Pristimerin {dose} μM',xlabel='Temperature (°C)',ylabel='Relative AKR1C3 signal (%)',xticks=np.arange(37,56,3),xlim=(36.5,55.5),ylim=(-8,max(145,df.Relative_signal_percent.max()+12)));ax.axhline(50,ls='--',color='#BBC0C5',lw=.8);ax.legend(loc='upper right',frameon=False,fontsize=8);ax.text(.98,.53,'\n'.join(annotations),ha='right',va='top',transform=ax.transAxes,fontsize=9)
 for ext in ['svg','png','tiff']:fig.savefig(folder/f'CETSA_{date}_overlaid.{ext}',dpi=300,**({'pil_kwargs':{'compression':'tiff_lzw'}} if ext=='tiff' else {}))
 plt.close(fig);pd.DataFrame(fits).to_csv(folder/'CETSA_sigmoid_fits.csv',index=False);pd.DataFrame(deltas).to_csv(folder/'CETSA_delta_Tm.csv',index=False)
 (folder/'CETSA_analysis_notes.txt').write_text('Temperatures 37,40,43,46,49,52,55 C. Alternating drug then DMSO, all 14 lanes retained. Local background subtraction; no Vinculin correction. Each dose/repeat normalized to its DMSO 37 C signal. Four-parameter sigmoid using the prior fitting bounds; delta Tm is the drug minus DMSO 50% crossing. Raw points, including the terminal DMSO rebound, are retained. Narrow ROIs exclude the lower neighbouring band in 261028. Inspect ROI overlays. Black-clipped pixels are reported; these TIFF-derived estimates are descriptive where clipping occurs.',encoding='utf-8')
 print(date,pd.DataFrame(deltas).to_string(index=False));print('maximum black-clipped ROI fraction',df.Zero_pixel_fraction.max())
