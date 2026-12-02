"""Densitometry of original TIFF exports; four independent CETSA panels."""
from pathlib import Path
import json, hashlib, argparse
import numpy as np
import pandas as pd
from PIL import Image, ImageDraw
from scipy.optimize import least_squares
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'results/figures/fig5/CETSA_v2_quantification'
OUT.mkdir(exist_ok=True)
SOURCE=OUT.parent
USE_VINCULIN=True
SHARED_DMSO_BASELINE=False
# Approximate lane centres in ORIGINAL 1830 x 1464 images, independently
# located for each membrane. Temperature increases left-to-right; + then -.
CONFIG={
 (100,1,'AKR1C3'):([405,470,533,594,660,720,780,840,900,960,1020,1080,1140,1200],780),
 (100,2,'AKR1C3'):([518,585,647,707,772,835,895,957,1018,1078,1139,1201,1262,1323],718),
 (20,1,'AKR1C3'):([486,552,614,671,731,793,855,917,979,1041,1103,1165,1227,1289],719),
 (20,2,'AKR1C3'):([412,477,535,594,655,715,775,835,895,955,1015,1075,1135,1195],727),
 (100,1,'vinculin'):([473,534,597,659,720,782,844,905,966,1028,1090,1152,1214,1275],720),
 (100,2,'vinculin'):([385,449,510,571,632,695,754,815,877,939,1000,1062,1123,1185],694),
 (20,1,'vinculin'):([528,593,655,714,775,835,897,959,1020,1081,1143,1204,1267,1327],704),
 (20,2,'vinculin'):([510,573,635,697,758,819,881,942,1003,1066,1126,1186,1248,1310],616),
}
def quantify(scale=1,save=False):
    records=[]
    for (dose,rep,protein),(xs,y0) in CONFIG.items():
        path=SOURCE/f'260922 {dose}uM {protein} {rep}(Chemiluminescence).tif'
        im=Image.open(path).convert('RGB'); a=np.asarray(im.convert('L'),dtype=float)
        overlay=im.copy(); draw=ImageDraw.Draw(overlay)
        # Fit band track using the first four clear lanes for target, all lanes
        # for loading control. Weak/absent target bands never drive ROI placement.
        n=6 if protein=='AKR1C3' else 14
        ys=[]
        for x in xs[:n]:
            yy=np.arange(y0-25,y0+26)
            prof=a[yy,x-18:x+19].mean(axis=1)
            weights=np.maximum(np.percentile(prof,85)-prof,0)
            ys.append(float(np.sum(yy*weights)/weights.sum()))
        track=np.polyfit(xs[:n],ys,1) if protein=='AKR1C3' else None
        for i,x in enumerate(xs):
            y=int(round(np.polyval(track,x))) if track is not None else int(round(ys[i]))
            hw=int(round(25*scale));hh=int(round((20 if protein=='AKR1C3' else 15)*scale))
            x1,x2=x-hw,x+hw; y1,y2=y-hh,y+hh
            upper=a[y1-13:y1-5,x1:x2];lower=a[y2+5:y2+13,x1:x2]
            # Per-column local background, interpolated along y. Negative
            # corrected pixels are retained; no pixelwise clipping/noise bias.
            bg_top=np.median(upper,axis=0);bg_bottom=np.median(lower,axis=0)
            weight=((np.arange(y1,y2)-(y1-9))/(y2+9-(y1-9)))[:,None]
            bg=bg_top[None,:]*(1-weight)+bg_bottom[None,:]*weight
            roi=a[y1:y2,x1:x2]; signal=float((bg-roi).sum())
            records.append(dict(Dose_uM=dose,Repeat=rep,Protein=protein,Lane=i+1,Temperature_C=37+5*(i//2),Condition='Pristimerin' if i%2==0 else 'DMSO',X1=x1,X2=x2,Y1=y1,Y2=y2,Integrated_signal=signal,Mean_background=float(bg.mean()),Zero_pixel_fraction=float((roi==0).mean()),Low_pixel_fraction=float((roi<=5).mean()),Source=path.name,SHA256=hashlib.sha256(path.read_bytes()).hexdigest()))
            draw.rectangle((x1,y1,x2,y2),outline='#C76357',width=2)
            for yy1,yy2 in [(y1-13,y1-5),(y2+5,y2+13)]:draw.rectangle((x1,yy1,x2,yy2),outline='#428AB0',width=1)
            draw.text((x1,y1-29),str(i+1),fill='red')
        if save:
            overlay.crop((min(xs)-50,y0-100,max(xs)+50,y0+100)).save(OUT/f'ROI_{dose}uM_{protein}_repeat{rep}.png')
    raw=pd.DataFrame(records)
    key=['Dose_uM','Repeat','Lane','Temperature_C','Condition']
    data=raw.pivot(index=key,columns='Protein',values='Integrated_signal').reset_index()
    assert (data.vinculin>0).all()
    data['AKR1C3_over_Vinculin']=data.AKR1C3/data.vinculin
    signal_column='AKR1C3_over_Vinculin' if USE_VINCULIN else 'AKR1C3'
    if SHARED_DMSO_BASELINE:
        baseline=data.loc[data.Condition.eq('DMSO') & data.Temperature_C.eq(37),['Dose_uM','Repeat',signal_column]].rename(columns={signal_column:'DMSO_37C_baseline'})
        data=data.merge(baseline,on=['Dose_uM','Repeat'],validate='many_to_one')
        assert (data.DMSO_37C_baseline>0).all()
        data['Relative_signal_percent']=100*data[signal_column]/data.DMSO_37C_baseline
    else:
        data['Relative_signal_percent']=data.groupby(['Dose_uM','Repeat','Condition'])[signal_column].transform(lambda v:100*v/v.iloc[0])
    return raw,data

def sigmoid(t,bottom,top,mid,slope):return bottom+(top-bottom)/(1+np.exp(np.clip((t-mid)/slope,-700,700)))
def fit(t,y):
    lo=[0,50,37,.15]; hi=[40,160,67,15]
    candidates=[least_squares(lambda p:sigmoid(t,*p)-y,[0,100,m,s],bounds=(lo,hi),max_nfev=5000) for m in [43,47,51] for s in [1,3,6]]
    best=min(candidates,key=lambda b:np.sum(b.fun**2)); b,u,m,s=best.x
    t50=m+s*np.log((u-50)/(50-b))
    return dict(bottom=b,top=u,midpoint=m,slope=s,T50_C=t50,RMSE=float(np.sqrt(np.mean(best.fun**2))),parameters=best.x.tolist())

def main():
    raw,data=quantify(save=True)
    raw.to_csv(OUT/'CETSA_v2_lane_densitometry.csv',index=False)
    data.to_csv(OUT/'CETSA_v2_normalized_signals.csv',index=False)
    plt.rcParams.update({'font.family':'Arial','font.size':8,'svg.fonttype':'none','pdf.fonttype':42,'axes.spines.top':False,'axes.spines.right':False})
    fig,axes=plt.subplots(2,2,figsize=(7.2,6.1),sharex=True,sharey=True)
    fig.subplots_adjust(left=.11,right=.97,bottom=.15,top=.86,wspace=.23,hspace=.38)
    fits=[]; curves=[];grid=np.linspace(37,67,400)
    for row,dose in enumerate([100,20]):
        for col,rep in enumerate([1,2]):
            ax=axes[row,col]; subset=data[(data.Dose_uM==dose)&(data.Repeat==rep)]; by={}
            for cond,color in [('DMSO','#8E9BA4'),('Pristimerin','#BC7068')]:
                d=subset[subset.Condition==cond].sort_values('Temperature_C');f=fit(d.Temperature_C.to_numpy(),d.Relative_signal_percent.to_numpy());by[cond]=f
                fits.append(dict(Dose_uM=dose,Repeat=rep,Condition=cond,**f))
                ax.scatter(d.Temperature_C,d.Relative_signal_percent,s=23,color=color,edgecolor='white',lw=.4,zorder=3)
                yy=sigmoid(grid,*f['parameters']);ax.plot(grid,yy,color=color,lw=1.5,label=cond)
                ax.vlines(f['T50_C'],0,50,color=color,linestyle=':',lw=.8)
                curves.extend(dict(Dose_uM=dose,Repeat=rep,Condition=cond,Temperature_C=t,Fitted_signal=y) for t,y in zip(grid,yy))
            delta=by['Pristimerin']['T50_C']-by['DMSO']['T50_C']
            ax.axhline(50,color='#B9C3CB',ls='--',lw=.7)
            ax.set_title(f'{dose} μM · Repeat {rep}',fontsize=10,fontweight='bold',pad=19)
            ax.text(.5,1.025,f'ΔTm = {delta:+.2f} °C',transform=ax.transAxes,ha='center',color='#A55851',fontsize=9)
            ax.text(.98,.92,f"T50: {by['DMSO']['T50_C']:.2f} → {by['Pristimerin']['T50_C']:.2f} °C",transform=ax.transAxes,ha='right',fontsize=7,color='#59636E')
            ax.set(xlim=(35,69),ylim=(-5,max(120,float(data.Relative_signal_percent.max())+10)),xticks=[37,42,47,52,57,62,67],yticks=[0,50,100])
            if row==1:ax.set_xlabel('Temperature (°C)')
            if col==0:ax.set_ylabel('Relative AKR1C3 signal (%)')
    fig.legend(*axes[0,0].get_legend_handles_labels(),loc='upper center',ncol=2,frameon=False,bbox_to_anchor=(.5,.985))
    normalisation='Vinculin-normalised' if USE_VINCULIN else 'Background-corrected AKR1C3; no Vinculin normalisation'
    baseline_label='both conditions scaled to matched 37 °C DMSO = 100%' if SHARED_DMSO_BASELINE else 'each condition scaled to 37 °C = 100%'
    fig.text(.5,.045,normalisation+'\n'+baseline_label+'; TIFF densitometry estimates',ha='center',fontsize=7,color='#59636E')
    for ext in ['svg','pdf','png']:fig.savefig(OUT/f'Pristimerin_CETSA_v2_2x2.{ext}',dpi=350)
    plt.close(fig)
    pd.DataFrame(curves).to_csv(OUT/'CETSA_v2_fitted_curves.csv',index=False)
    pd.DataFrame([{k:v for k,v in f.items() if k!='parameters'} for f in fits]).to_csv(OUT/'CETSA_v2_fit_parameters.csv',index=False)
    summary=[]
    for dose in [100,20]:
        for rep in [1,2]:
            fs={f['Condition']:f for f in fits if f['Dose_uM']==dose and f['Repeat']==rep}
            summary.append(dict(Dose_uM=dose,Repeat=rep,DMSO_T50_C=fs['DMSO']['T50_C'],Pristimerin_T50_C=fs['Pristimerin']['T50_C'],Delta_Tm_C=fs['Pristimerin']['T50_C']-fs['DMSO']['T50_C']))
    sensitivity=[]
    for scale in [.8,1,1.2]:
        _,dd=quantify(scale)
        for (dose,rep),g in dd.groupby(['Dose_uM','Repeat']):
            ff={c:fit(d.Temperature_C.to_numpy(),d.Relative_signal_percent.to_numpy()) for c,d in g.groupby('Condition')}
            sensitivity.append(dict(ROI_scale=scale,Dose_uM=dose,Repeat=rep,Delta_Tm_C=ff['Pristimerin']['T50_C']-ff['DMSO']['T50_C']))
    pd.DataFrame(sensitivity).to_csv(OUT/'CETSA_v2_ROI_sensitivity.csv',index=False)
    pd.DataFrame(summary).to_csv(OUT/'CETSA_v2_delta_Tm.csv',index=False)
    (OUT/'CETSA_v2_QA.json').write_text(json.dumps({'fits':fits,'summary':summary,'max_zero_pixel_fraction':raw.Zero_pixel_fraction.max(),'max_low_pixel_fraction':raw.Low_pixel_fraction.max(),'negative_integrated_signals':int((raw.Integrated_signal<0).sum()),'lane_mapping':'37,42,47,52,57,62,67 C; alternating pristimerin then DMSO; filenames define repeat','fit_bounds':[[0,50,37,.15],[40,160,67,15]],'model':'4-parameter descending sigmoid; T50 solves absolute relative signal=50; Delta=drug minus DMSO; no significance test'},indent=2),encoding='utf-8')
    print(pd.DataFrame(summary).to_string(index=False));print('Clipping:',raw.groupby('Protein').Zero_pixel_fraction.max().to_dict())

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--no-vinculin',action='store_true')
    parser.add_argument('--shared-dmso-baseline',action='store_true')
    args=parser.parse_args()
    if args.no_vinculin:
        USE_VINCULIN=False
        OUT=SOURCE/'CETSA_v2_no_vinculin'
        OUT.mkdir(exist_ok=True)
    if args.shared_dmso_baseline:
        USE_VINCULIN=False
        SHARED_DMSO_BASELINE=True
        OUT=SOURCE/'CETSA_v2_DMSO37_reference'
        OUT.mkdir(exist_ok=True)
    main()
