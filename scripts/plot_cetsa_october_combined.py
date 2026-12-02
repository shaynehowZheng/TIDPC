from pathlib import Path
import numpy as np,pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from quantify_cetsa_v2 import fit,sigmoid
ROOT=Path(__file__).resolve().parents[1];base=ROOT/'results/figures/fig5';out=base/'CETSA_261022_261028_combined';out.mkdir(exist_ok=True)
frames=[]
for date in ['261022','261028']:
 folder=next(base.glob(date+'*'));d=pd.read_csv(folder/'CETSA_densitometry.csv');d['Experiment']=date;d['Replicate_ID']=date+'_R'+d.Repeat.astype(str);frames.append(d)
df=pd.concat(frames,ignore_index=True);df.to_csv(out/'CETSA_combined_replicate_signals.csv',index=False)
s=df.groupby(['Dose_uM','Condition','Temperature_C']).Relative_signal_percent.agg(['mean','std','count']).reset_index();s.to_csv(out/'CETSA_mean_SD.csv',index=False)
assert (s['count']==3).all()
plt.rcParams.update({'font.family':'Arial','font.size':10,'svg.fonttype':'none','axes.spines.top':False,'axes.spines.right':False})
fig,axes=plt.subplots(1,2,figsize=(9.2,3.9),sharey=True,layout='constrained');fits=[];deltas=[];curves=[]
for ax,dose in zip(axes,[100,20]):
 fs={}
 for cond,color in [('DMSO','#7CA5C5'),('Pristimerin','#C77E79')]:
  z=s[(s.Dose_uM==dose)&(s.Condition==cond)].sort_values('Temperature_C');f=fit(z.Temperature_C.to_numpy(),z['mean'].to_numpy());fs[cond]=f
  fits.append(dict(Dose_uM=dose,Condition=cond,**{k:v for k,v in f.items() if k!='parameters'}))
  grid=np.linspace(37,55,400);yy=sigmoid(grid,*f['parameters'])
  ax.plot(grid,yy,color=color,lw=1.8);ax.errorbar(z.Temperature_C,z['mean'],yerr=z['std'],fmt='o',color=color,ms=5,capsize=3,elinewidth=1.3,label=cond,zorder=3)
  curves.extend(dict(Dose_uM=dose,Condition=cond,Temperature_C=t,Fitted_signal_percent=y) for t,y in zip(grid,yy))
 delta=fs['Pristimerin']['T50_C']-fs['DMSO']['T50_C'];deltas.append(dict(Dose_uM=dose,DMSO_T50_C=fs['DMSO']['T50_C'],Pristimerin_T50_C=fs['Pristimerin']['T50_C'],Delta_Tm_C=delta))
 ax.set(title=f'Pristimerin {dose} μM',xlabel='Temperature (°C)',xticks=np.arange(37,56,3),xlim=(36,56),ylim=(-10,145));ax.axhline(50,color='#BFC5C9',ls='--',lw=.8);ax.legend(loc='upper right',frameon=False,fontsize=9)
 ax.text(.97,.58,f'ΔTm = {delta:+.2f} °C\nMean ± SD; n = 3',transform=ax.transAxes,ha='right',va='top',fontsize=9)
axes[0].set_ylabel('Relative AKR1C3 signal (%)')
for ext in ['svg','png','tiff']:fig.savefig(out/f'CETSA_combined_mean_SD.{ext}',dpi=350,**({'pil_kwargs':{'compression':'tiff_lzw'}} if ext=='tiff' else {}))
plt.close(fig)
pd.DataFrame(fits).to_csv(out/'CETSA_combined_sigmoid_parameters.csv',index=False);pd.DataFrame(deltas).to_csv(out/'CETSA_combined_delta_Tm.csv',index=False);pd.DataFrame(curves).to_csv(out/'CETSA_combined_fitted_curves.csv',index=False)
(out/'README.txt').write_text('Three repeats: 261022 R1 and 261028 R1/R2. Each dose/repeat retains matched 37 C DMSO normalization; no Vinculin correction. Points: arithmetic mean; error bars: sample standard deviation (ddof=1), n=3. Unweighted four-parameter sigmoid fitted to the seven temperature means using the previous fitting bounds. With equal replicate counts this is equivalent to unweighted least squares on all replicate observations. Delta Tm is the difference between fitted 50% crossings, not the mean of replicate shifts. All points retained, including 55 C DMSO rebound. Image clipping and between-batch differences limit quantitative interpretation. SD describes repeat variability, not a confidence interval for the fit or delta Tm.',encoding='utf-8')
print(pd.DataFrame(deltas).to_string(index=False))
