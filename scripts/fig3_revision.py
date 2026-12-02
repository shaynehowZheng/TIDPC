"""Trajectory and within-compound random-disease percentile views for Figure 3."""
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np


def read_source_statistics(path):
    """Read the existing S12 with the standard library; do not recalculate tests."""
    import posixpath
    import zipfile
    import xml.etree.ElementTree as ET
    import pandas as pd
    ns = {'s':'http://schemas.openxmlformats.org/spreadsheetml/2006/main'}
    with zipfile.ZipFile(path) as z:
        shared = []
        if 'xl/sharedStrings.xml' in z.namelist():
            shared = [''.join(node.itertext()) for node in ET.fromstring(z.read('xl/sharedStrings.xml'))]
        book = ET.fromstring(z.read('xl/workbook.xml'))
        sheet = next(s for s in book.find('s:sheets',ns) if s.attrib['name']=='S12')
        rid = sheet.attrib['{http://schemas.openxmlformats.org/officeDocument/2006/relationships}id']
        rel = next(r for r in ET.fromstring(z.read('xl/_rels/workbook.xml.rels')) if r.attrib['Id']==rid)
        target = rel.attrib['Target']
        target = target.lstrip('/') if target.startswith('/') else posixpath.normpath(posixpath.join('xl',target))
        matrix = []
        for row in ET.fromstring(z.read(target)).findall('.//s:sheetData/s:row',ns):
            if int(row.attrib['r']) < 5:
                continue
            found = {}
            for c in row:
                index = 0
                for char in c.attrib['r'].rstrip('0123456789'):
                    index = index*26 + ord(char)-64
                kind = c.attrib.get('t')
                value = c.find('s:v',ns)
                if kind == 'inlineStr':
                    value = ''.join(c.find('s:is',ns).itertext())
                elif value is not None:
                    if kind == 's':
                        value = shared[int(value.text)]
                    elif kind in ('str', 'e'):
                        value = value.text
                    else:
                        value = float(value.text)
                found[index-1]=value
            matrix.append([found.get(i) for i in range(max(found,default=-1)+1)])
    headers=matrix[0]
    return pd.DataFrame([r[:len(headers)]+[None]*max(0,len(headers)-len(r)) for r in matrix[1:]],columns=headers)


def build_figure(api, ablation, percentiles, stats, output_dir):
    fig, axes = plt.subplots(2, 2, figsize=(183/25.4, 174/25.4))
    fig.subplots_adjust(left=.095, right=.98, bottom=.085, top=.88, hspace=.48, wspace=.26)
    layer_colors = [api.LAYER_COLORS[name] for name in api.LAYER_ORDER]
    for col, dataset in enumerate(api.DATASET_ORDER):
        ax = axes[0,col]
        data = ablation[(ablation.Dataset == dataset) & (ablation.Metric == 'ROC AUC')]
        paired = data.pivot(index='Drug_ID', columns='Condition', values='Value')[api.LAYER_ORDER].dropna()
        for values in paired.to_numpy():
            ax.plot(range(3), values, color='#AAB1B7', alpha=.42, lw=.55, zorder=1)
        for i, color in enumerate(layer_colors):
            ax.scatter(np.full(len(paired),i),paired.iloc[:,i],s=6,color=color,alpha=.65,linewidths=0,zorder=2)
        median = paired.median().to_numpy()
        ax.plot(range(3), median, color=api.C_MEDIAN, lw=1.8, zorder=4)
        ax.scatter(range(3),median,s=27,c=layer_colors,edgecolors=api.C_MEDIAN,linewidths=.8,zorder=5)
        ax.set_xticks(range(3))
        ax.set_xticklabels(['Graph structure\nNetwork degree','+ disease prior\nDWPR','+ thermal evidence\nTIDPC'])
        ax.set_xlim(-.22,2.22)
        ax.set_ylim(0,1.28)
        ax.set_yticks(np.arange(0,1.01,.2))
        ax.set_ylabel('Per-compound ROC AUC' if col==0 else '')
        ax.axhline(.5,color='#A5ACB2',lw=.65,ls='--',zorder=0)
        ax.grid(axis='y',color='#E2E5E8',lw=.45)
        for level,(i,j) in enumerate([(0,1),(1,2),(0,2)]):
            q=api.comparison_q(stats,'Evidence-layer ablation',dataset,'ROC AUC',api.LAYER_ORDER[i],api.LAYER_ORDER[j])
            api.add_bracket(ax,i,j,1.035+level*.075,.014,api.significance_label(q))
        ax.text(.98,.035,f'n = {len(paired)}',transform=ax.transAxes,ha='right',fontsize=6,color='#596168')
        ax.text(-.17,1.04,'ab'[col],transform=ax.transAxes,fontsize=10,fontweight='bold')
        ax.set_title(dataset,fontsize=9,fontweight='bold',pad=25)

        ax=axes[1,col]
        data=percentiles[percentiles.Dataset.eq(dataset)]
        for i,(method,color) in enumerate([('DWPR',api.colors.DISEASE),('TIDPC',api.colors.TIDPC)]):
            values=data[f'{method}_Random_Percentile'].to_numpy()
            bp=ax.boxplot([values],positions=[i],widths=.26,patch_artist=True,showfliers=False,
                          medianprops={'color':api.C_MEDIAN,'linewidth':1.6,'zorder':5},
                          whiskerprops={'color':'#80898F','linewidth':.7},capprops={'color':'#80898F','linewidth':.7})
            bp['boxes'][0].set(facecolor=color,edgecolor=color,alpha=.24,linewidth=.9)
            jitter=api.stable_jitter(f'percentile|{dataset}|{method}',len(values),width=.18)
            ax.scatter(np.full(len(values),i)+jitter,values,s=12,color=color,alpha=.7,
                       edgecolors='white',linewidths=.25,zorder=3)
            top=int((values==100).sum())
            ax.text(i,108,f'{100*top/len(values):.0f}% at 100th percentile',ha='center',fontsize=6.2,color=color)
        ax.set_xticks([0,1]);ax.set_xticklabels(['DWPR\nNetwork only','TIDPC\nThermal + network'])
        ax.set_xlim(-.5,1.5);ax.set_ylim(-4,115);ax.set_yticks(np.arange(0,101,20))
        ax.set_ylabel('Assigned-disease AUC percentile\nwithin random contexts (%)' if col==0 else '')
        ax.axhline(50,color='#9AA2A9',lw=.7,ls='--',zorder=0)
        ax.grid(axis='y',color='#E2E5E8',lw=.45)
        ax.set_title('Assigned AUC at least as high as random AUC',fontsize=6.6,pad=6,color='#454E56')
        ax.text(-.17,1.04,'cd'[col],transform=ax.transAxes,fontsize=10,fontweight='bold')
    for ax in axes.flat:
        ax.spines['right'].set_visible(False);ax.spines['top'].set_visible(False)
    fig.text(.095,.986,'Evidence-layer ablation',fontsize=8.5,fontweight='bold',va='top')
    fig.legend(handles=[Line2D([0],[0],color='#AAB1B7',lw=.7,label='Compound trajectory'),
                        Line2D([0],[0],color=api.C_MEDIAN,lw=1.8,marker='o',mfc='white',markersize=3,label='Median')],
               loc='upper right',bbox_to_anchor=(.98,.994),ncol=2,fontsize=6.2)
    fig.text(.095,.478,'Assigned-disease specificity',fontsize=8.5,fontweight='bold')
    fig.text(.98,.478,'Dashed line: random-distribution midpoint',ha='right',fontsize=5.8,color='#596168')
    fig.add_artist(Line2D([.095,.98],[.516,.516],transform=fig.transFigure,color='#D7DDE1',lw=.6))
    api.save_png_svg(fig,output_dir/'Fig3_ablation_random_disease')
