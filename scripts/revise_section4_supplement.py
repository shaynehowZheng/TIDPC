"""Generate six target-rank panels and compact in-house supplementary tables."""
from pathlib import Path
import ast,json,shutil,sys
import numpy as np
import pandas as pd
from supplementary_tables import table_spec, artifact_operation
from openpyxl import load_workbook
from compact_public_tables import style_public_spec
import figure_palette as p

ROOT=Path(__file__).resolve().parents[1];OUT=ROOT/'results/figures/fig4';DATA=ROOT/'results/unsupervised_analysis';AUDIT=ROOT/'artifacts/section4_supplement_adjusted'
sys.path.insert(0,str(ROOT))
import importlib.util
_spec=importlib.util.spec_from_file_location("tidpc_ranking",ROOT/"src/tidpc/ranking.py")
_ranking=importlib.util.module_from_spec(_spec);_spec.loader.exec_module(_ranking)
add_tidpc_consensus_rank_for_drug=_ranking.add_tidpc_consensus_rank_for_drug
OFF_TARGETS = {"GSK3A", "CAMK2D", "CAMK2G"}
DRUGS=['Abemaciclib','Bireociclib','Olaparib','Rapamycin','Refametinib','Sapanisertib','Palbociclib','Clesacostat']
CAP='Candidate graph construction maps proteins to the knowledge graph, retains annotated targets first, and fills the remaining places up to 500 by decreasing absolute log2FC among other eligible proteins. Final ranking evaluation requires thermal response. Target-preserving truncation uses annotation labels; performance is conditional on these benchmark candidate pools, not a label-blind end-to-end recovery estimate.'

def auc(scores,labels):
    labels=np.asarray(labels,dtype=bool);n=labels.sum()
    return float((pd.Series(scores).rank(method="average").to_numpy()[labels].sum()-n*(n+1)/2)/(n*(len(labels)-n)))

def main():
    AUDIT.mkdir(parents=True,exist_ok=True);backup=AUDIT/'previous';backup.mkdir(exist_ok=True)
    for name in ['Supplementary_Tables_S13_S14.xlsx','Supplementary_Tables_S13_S14_revised.xlsx']:
        path=OUT/name
        if path.exists() and not (backup/name).exists():shutil.copy2(path,backup/name)
    metadata=pd.read_csv(DATA/'Unified_Compound_Metadata.csv')
    targets=[];cohort=[];aucs=[];candidates=[]
    for drug in DRUGS:
        m=metadata[metadata.Drug_ID.eq(drug)].iloc[0];annotations=list(dict.fromkeys(ast.literal_eval(m.Target_List)))
        raw=pd.read_csv(ROOT/f'data/processed/test/{drug}.csv',float_precision='round_trip')
        measurements=raw.dropna(subset=['Gene Symbol']).groupby('Gene Symbol')[['log2_FC','log10_adjp']].mean()
        path=DATA/drug/f'{drug}_Candidates_Rank.csv'
        f=pd.read_csv(path,float_precision='round_trip') if path.exists() else pd.DataFrame()
        if len(f):f=add_tidpc_consensus_rank_for_drug(f,mode='normalized_mean',thermal_basis='adjusted')
        eligible=bool(len(f) and f.Is_True_Target.sum()>0)
        cohort.append({'Compound':drug,'Assigned_disease':m.Indications,'Source_records':len(raw),
            'Responsive_records':int((raw.log10_adjp>-np.log10(.05)).sum()),'Ranked_candidates':len(f) if len(f) else None,
            'Annotated_targets':len(annotations),'Evaluable_targets':int(f.Is_True_Target.sum()) if len(f) else 0,
            'Evaluation_status':'Evaluable' if eligible else 'No responsive annotated target'})
        indexed=f.set_index('Gene') if len(f) else pd.DataFrame()
        for gene in annotations:
            detected=gene in measurements.index
            fc=float(measurements.loc[gene,'log2_FC']) if detected else None
            adj=float(10**(-measurements.loc[gene,'log10_adjp'])) if detected else None
            responsive=bool(detected and adj<.05 and fc!=0)
            retained=bool(len(f) and gene in indexed.index)
            reason='' if retained else 'Not detected' if not detected else 'Not responsive' if not responsive else 'Outside candidate pool'
            r={'Compound':drug,'Assigned_disease':m.Indications,'Target':gene,'Detected':detected,'Thermally_responsive':responsive,
               'log2FC':fc,'Adjusted_P':adj,'Thermal_adj_P_rank':None,'DWPR_rank':None,'TIDPC_rank':None,'Rank_change_from_adj_P':None,'Missing_rank_reason':reason}
            if retained:
                q=indexed.loc[gene];assert responsive and q.Is_True_Target==1
                for key,col in [('Thermal_adj_P_rank','P_Rank'),('DWPR_rank','DWPR_Rank'),('TIDPC_rank','TIDPC_Rank'),('Rank_change_from_adj_P','TIDPC_Rank_Change_From_P')]:r[key]=float(q[col])
            targets.append(r)
        if eligible:
            rec={'Compound':drug}
            for method,col in [('Thermal_adj_P_AUROC','P_Rank'),('PPI_PageRank_AUROC','HitPPI_Rank'),('DWPR_AUROC','DWPR_Rank'),('TIDPC_AUROC','TIDPC_Rank')]:rec[method]=auc(-f[col].to_numpy(),f.Is_True_Target)
            aucs.append(rec)
            c=f[['Compound','Gene','Is_True_Target','Signed_log2FC','log10_adjp','TIDPC_P_Norm','TIDPC_DWPR_Norm','TIDPC_Score','P_Rank','DWPR_Rank','TIDPC_Rank']].copy()
            c['log10_adjp']=10**(-c.log10_adjp);c['Top_10']=c.TIDPC_Rank<=10
            c['Rank_change_from_adj_P']=f.P_Rank-f.TIDPC_Rank
            c['Candidate_off_target']=(f.Gene.isin(OFF_TARGETS)&(drug=='Bireociclib'))
            c=c.rename(columns={'Gene':'Symbol','Is_True_Target':'Annotated_target','Signed_log2FC':'log2FC','log10_adjp':'Adjusted_P',
              'TIDPC_P_Norm':'Thermal_score','TIDPC_DWPR_Norm':'Network_score','TIDPC_Score':'TIDPC_score','P_Rank':'Thermal_adj_P_rank','DWPR_Rank':'DWPR_rank','TIDPC_Rank':'TIDPC_rank'})
            c.Annotated_target=c.Annotated_target.astype(bool)
            assert np.allclose(c.TIDPC_score,(c.Thermal_score+c.Network_score)/2)
            candidates.append(c.sort_values('TIDPC_rank'))
    target=pd.DataFrame(targets);cohort=pd.DataFrame(cohort);summary=pd.DataFrame(aucs);candidate=pd.concat(candidates,ignore_index=True)
    target.to_csv(OUT/'FigS2_target_ranks_source.csv',index=False)
    candidate.to_csv(OUT/'S14_adjusted_candidate_source.csv',index=False)
    verify_figure_sources(candidate)
    s13=style_public_spec(table_spec('S13','Supplementary Table S13. In-house coverage and annotated-target results.',
        'Eight-experiment coverage, per-compound AUROC and all annotated targets. Blank ranks denote unavailable evaluations, not rank zero.',target,
        ['Sources: data/processed/test/<Compound>.csv; Unified_Compound_Metadata.csv Target_List; candidate exports recomputed with the shared adjusted-P scoring function. Annotation classes are not reclassified. Four biological replicates per condition.',
         'Source/Responsive records count input protein records, including repeated gene symbols. Target measurements use within-gene means, matching preprocessing. Thermal response requires adjusted P < 0.05 and nonzero log2FC. Blank candidate count denotes no candidate ranking export, not zero candidates.',CAP,
         'Thermal adj P rank uses descending −log10(adjusted P). All ranks are recomputed competition ranks (ties receive their best occupied rank). Rank change from adj P = Thermal adj P rank minus TIDPC rank. Positive values indicate improvement. AUROC uses negative ranks with half credit for ties. Target-level results are descriptive; no target-level significance tests are performed.']))
    s13['headerRow']=34
    s13['rowHeights']={'34':58}
    def block(frame,row,title):
        spec=style_public_spec(table_spec('', '', '',frame))
        for i,c in enumerate(spec['columns']):
            if 'AUROC' in c:spec['formats'][i]='0.000'
        return dict(row=row,title=title,columns=spec['columns'],values=spec['values'],formats=spec['formats'])
    s13['blocks']=[block(cohort,5,'Experiment coverage'),block(summary,19,'Per-compound AUROC within the evaluated candidate pools')]
    s13['widths']=[25,38,18,12,18,14,15,15,15,15,19,28]
    s14=style_public_spec(table_spec('S14','Supplementary Table S14. Complete candidate prioritisation results.',
        'All candidates from the six evaluable compounds, ordered by TIDPC rank within each compound.',candidate,
        ['Source: results/unsupervised_analysis/<Compound>/<Compound>_Candidates_Rank.csv. All source candidates are retained. Annotation status reflects the existing benchmark labels, not binding validation in this study.',
         'Thermal score is min–max-normalised −log10(adjusted P); Network score is min–max-normalised ln(1 + 1000 × DWPR). Constant components receive 0.5. TIDPC score = (Thermal score + Network score)/2. Ranks are recomputed within each fixed candidate pool; Top 10 means TIDPC rank <= 10. Assigned disease and coverage are in S13.',
         'Candidate off target marks only GSK3A, CAMK2D and CAMK2G in Bireociclib, as highlighted in Fig. 4; it is a hypothesis for follow-up, not a validated interaction or a positive benchmark label. CDK2 remains an annotated target. Fig. 4 shows Abemaciclib/Bireociclib; Fig. S2 shows Rapamycin/Olaparib/Refametinib/Sapanisertib.',CAP]))
    for spec in [s13,s14]:
        for i,c in enumerate(spec['columns']):
            if c=='Adjusted P':spec['formats'][i]='0.00E+00'
            if c=='log2FC' or c.endswith('score'):spec['formats'][i]='0.0000'
            if c=='Rank change from adj P':spec['formats'][i]='+0;-0;0'
    payload=dict(action='export',sheets=[s13,s14],output=str(OUT/'Supplementary_Tables_S13_S14_revised.xlsx'),preview_dir=str(AUDIT/'after'))
    (AUDIT/'request.json').write_text(json.dumps(payload,allow_nan=False),encoding='utf-8')
    artifact_operation(payload)
    verify_workbook(Path(payload['output']),[s13,s14])
    shutil.copy2(payload['output'],OUT/'Supplementary_Tables_S13_S14.xlsx')
    (AUDIT/'verification.json').write_text(json.dumps(dict(targets=len(target),ranked_targets=int(target.TIDPC_rank.notna().sum()),candidates=len(candidate),compounds=int(len(summary)),figure_sources_match=True),indent=2))
    print('targets',len(target),'ranked target pairs',target.TIDPC_rank.notna().sum(),'candidates',len(candidate));print(cohort.to_string(index=False))

def verify_figure_sources(candidate):
    indexed=candidate.set_index(['Compound','Symbol'])
    for filename in ['Fig4_case_shortlists_source.csv','FigS2_case_shortlists_source.csv']:
        frame=pd.read_csv(OUT/filename,float_precision='round_trip')
        for r in frame.itertuples():
            row=indexed.loc[(r.Compound,r.Gene)]
            assert row.TIDPC_rank==r.TIDPC_Rank and row.Thermal_adj_P_rank==r.P_Rank
            assert row.Annotated_target==bool(r.Is_True_Target)
    assert candidate.Candidate_off_target.sum()==3
    assert not candidate.loc[candidate.Candidate_off_target,'Annotated_target'].any()

def verify_workbook(path,specs):
    w=load_workbook(path,read_only=True,data_only=True)
    for spec in specs:
        blocks=[dict(row=spec.get('headerRow',5),columns=spec['columns'],values=spec['values'])]+spec.get('blocks',[])
        for block in blocks:
            expected=[block['columns']]+block['values']
            actual=w[spec['name']].iter_rows(min_row=block['row'],max_row=block['row']+len(expected)-1,max_col=len(block['columns']),values_only=True)
            for found,wanted in zip(actual,expected):
                for a,b in zip(found,wanted):
                    if b=='':b=None
                    assert a==b,(spec['name'],a,b)
    w.close()

if __name__=='__main__':main()
