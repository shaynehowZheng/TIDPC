"""Publish S1–S12 from the current adjusted-P Fig2/Fig3 source exports."""
from pathlib import Path
import json
import shutil
import numpy as np
import pandas as pd
from rebuild_public_supplement import read_tables
from supplementary_tables import artifact_operation, table_spec, verify_tables

ROOT = Path(__file__).resolve().parents[1]
QA = ROOT / 'artifacts/fig23_tables_adjusted_p'
F2 = ROOT / 'results/figures/fig2'
F3 = ROOT / 'results/figures/fig3'
METHODS = ['Thermal effect', 'Thermal adjusted P-value', 'PPI PageRank', 'Network degree', 'TIDPC']
RENAME = {'Thermal p-value':'Thermal adjusted P-value', 'Hit-PPI PageRank':'PPI PageRank', 'Subnetwork degree':'Network degree'}
THERMAL = 'Thermal evidence is min–max-normalised −log10(BH-adjusted P) within each compound. TIDPC equally weights this evidence and min–max-normalised ln(1 + 1000 × DWPR). Candidate pools and target annotations are unchanged.'

def read(name):
    d = pd.read_csv(F2 / name)
    if 'Dataset' in d: d['Dataset'] = d.Dataset.replace({'Public PISA lysate':'Lysate','Public PISA cell':'Cell'})
    if 'Method' in d: d['Method'] = d.Method.replace(RENAME)
    return d.rename(columns=RENAME)

def sheet(name,title,desc,data,notes):
    return (name, f'Supplementary Table {name.split("_")[0]}. {title}',desc,data,notes)

def public_tables(old):
    auc=read('Fig2_auc_source.csv')
    hit=read('Fig2_hit_source.csv'); recall=read('Fig2_recall_source.csv')
    retrieval=hit.merge(recall,on=['Dataset','Method','K','N_Compounds'],validate='one_to_one')
    retrieval=retrieval[retrieval.K.isin([1,2,5,10,20,50])]
    context=old[1][3].drop(columns=['Thermal effect','Thermal p-value','PPI PageRank','Network degree','DWPR','TIDPC'])
    compounds=context.merge(auc[['Dataset','Compound']+METHODS],on=['Dataset','Compound'],validate='one_to_one')
    columns=['Dataset','Compound','Assigned disease context','N Candidates','N Targets']+METHODS+['Compound Type','Reported Indications','Context Reference','Context Review Status']
    compounds=compounds[columns]
    assert len(compounds)==116
    for c in ['Compound Type','Reported Indications','Context Reference','Context Review Status']:
        assert context.set_index(['Dataset','Compound'])[c].equals(compounds.set_index(['Dataset','Compound'])[c])
    summary=[]
    for dataset,g in auc.groupby('Dataset',sort=False):
        for method in METHODS:
            r=retrieval[(retrieval.Dataset==dataset)&(retrieval.Method==method)&(retrieval.K==10)].iloc[0]
            summary.append([dataset,method,g[method].median(),g[method].quantile(.25),g[method].quantile(.75),r.Recovery,r.Recall])
    summary=pd.DataFrame(summary,columns=['Dataset','Method','Median AUROC','Q1 AUROC','Q3 AUROC','Hit@10','Recall@10'])
    tests=pd.DataFrame(json.loads((F2/'Fig2_auc_tests.json').read_text())).replace({'Dataset':{'Public PISA lysate':'Lysate','Public PISA cell':'Cell'},'Method':RENAME})
    tests=tests[['Dataset','Method','N_Compounds','N_Tested_Pairs','N_Reference_Better','Median_Delta','P_Value','Q_Value_BH']].rename(columns=dict(zip(['Method','N_Compounds','N_Tested_Pairs','N_Reference_Better','Median_Delta','P_Value','Q_Value_BH'],['Comparator','N Compounds','N Nonzero Pairs','N TIDPC Higher','Median AUROC Difference','P Value','Q Value BH'])))
    retrieval=retrieval[['Dataset','Method','K','Recovery','Lo','Hi','Recall','Recall_Lo','Recall_Hi']].rename(columns={'Recovery':'Hit@K','Lo':'Hit Lower 95% CI','Hi':'Hit Upper 95% CI','Recall':'Recall@K','Recall_Lo':'Recall Lower 95% CI','Recall_Hi':'Recall Upper 95% CI'})
    scope=read('Fig2_h2h_scope.csv')
    scope['Published Missing Reason']=scope.Reference_Status.where(~scope.Reference_AUC_Defined,'')
    scope['TIDPC Missing Reason']=scope.TIDPC_Status.where(~scope.TIDPC_AUC_Defined,'')
    scope=scope[['Compound','Coverage_Category','Reference_AUC','TIDPC_AUC_AdjustedP_LT_0.01','TIDPC_N_Candidates','TIDPC_N_Positive','Published Missing Reason','TIDPC Missing Reason']].rename(columns={'Coverage_Category':'Coverage Category','Reference_AUC':'Published AUROC','TIDPC_AUC_AdjustedP_LT_0.01':'TIDPC AUROC','TIDPC_N_Candidates':'TIDPC N Candidates','TIDPC_N_Positive':'TIDPC N Targets'})
    h2h=read('Fig2_h2h_summary.csv')
    hsummary=h2h[h2h.Summary_Type.eq('AUC distribution')][['Cohort','Workflow','N_Compounds','Median_AUC','Q1_AUC','Q3_AUC']].rename(columns={'N_Compounds':'N Compounds','Median_AUC':'Median AUROC','Q1_AUC':'Q1 AUROC','Q3_AUC':'Q3 AUROC'})
    hsummary['_order']=hsummary.Workflow.eq('TIDPC').astype(int)
    hsummary=hsummary.sort_values(['Cohort','_order'],kind='stable').drop(columns='_order')
    paired=read('Fig2_h2h_paired.csv')[['Compound','Reference_AUC','TIDPC_AUC_AdjustedP_LT_0.01','Delta_AUC_TIDPC_minus_Published']].rename(columns={'Reference_AUC':'Published AUROC','TIDPC_AUC_AdjustedP_LT_0.01':'TIDPC AUROC','Delta_AUC_TIDPC_minus_Published':'AUROC Difference'})
    hp=h2h[h2h.Summary_Type.ne('Coverage') & h2h.P_Value.notna()].iloc[0]
    shared_notes=['Published AUROCs retain their source precision and are not recomputed. TIDPC uses adjusted-P fusion; evaluation restricts candidates to adjusted P < 0.01 without refitting scores. Undefined AUROCs remain blank.','Sources: Fig2_h2h_scope.csv, Fig2_h2h_summary.csv and Fig2_h2h_paired.csv.']
    targets=old[2][3].drop(columns='Neg log10 P')
    return [
        sheet('S1_Cohorts','Public PISA benchmark cohorts.','Coverage from source assays to the evaluation cohort.',old[0][3],[n.replace('�C','–') for n in old[0][4]]),
        sheet('S2_Compounds','Disease contexts and per-compound AUROC.','Five-method AUROC and reviewed pharmacological context; Fig. 2a,d and Supplementary Fig. S1.',compounds,[THERMAL,'All five method columns report AUROC. Source: Fig2_auc_source.csv. Reviewed context fields are retained from the previous S2.']),
        sheet('S3_Targets','Annotated-target coverage and thermal response.','All 417 source-annotated compound–target records, including targets outside the evaluation cohort.',targets,['Eligibility requires adjusted P < 0.05 and non-zero absolute log2 fold change; mapping and the benchmark size cap are applied as described in Supplementary Methods S1. Target annotations and coverage are unchanged.']),
        sheet('S4_Methods','Method performance summary.','AUROC distributions and retrieval at K = 10.',summary,[THERMAL,'Retrieval is conditional on eligible annotated targets in the candidate pool; each compound has equal weight. Other K values and bootstrap confidence intervals are in S6.']),
        sheet('S5_AUC_tests','Paired AUROC comparisons with TIDPC.','Four comparisons per dataset; statistics for Fig. 2a,d.',tests,['One-sided paired Wilcoxon tests favour TIDPC. BH correction covers four baseline comparisons separately within each dataset. Zero differences are excluded from the signed-rank calculation. Source: Fig2_auc_tests.json.']),
        sheet('S6_Retrieval','Hit@K and Recall@K curves.','K = 1, 2, 5, 10, 20 and 50; Fig. 2b,c,e,f.',retrieval,['Hit@K is the fraction of compounds with at least one annotated target within K; Recall@K is the mean fraction of eligible annotated targets retrieved per compound. Average ranks are used for ties.','95% CIs use 2,000 compound bootstrap resamples, seed 42. Sources: Fig2_hit_source.csv and Fig2_recall_source.csv.']),
        sheet('S7_H2H_coverage','External-comparison coverage and AUROC.','All 76 compounds, including undefined AUROCs; Fig. 2g,h.',scope,shared_notes),
        sheet('S8_H2H_summary','External-comparison AUROC distributions.','Available, shared and workflow-only sets; Fig. 2h,i.',hsummary,shared_notes),
        sheet('S9_H2H_paired','Paired external-comparison AUROCs.','The 24 compounds with defined AUROCs in both workflows; Fig. 2i.',paired,shared_notes+[f'One-sided paired Wilcoxon test favours TIDPC: P = {hp.P_Value:.15g}; a single comparison, without BH adjustment. Difference = TIDPC minus Published.'])]

def disease_tables():
    d=pd.read_csv(F3/'Fig3_compound_source.csv')
    runs=pd.read_csv(ROOT/'results/benchmark_adjusted_p_20260920/fig3_random/Random_Disease_Control_AUC_ByTask.csv')
    runs=runs.merge(d[['Dataset','Drug_ID','Compound']],on=['Dataset','Drug_ID'],validate='many_to_one')
    assert len(runs)==5916
    percentiles=[]
    for row in d.itertuples():
        r=runs[(runs.Dataset==row.Dataset)&(runs.Drug_ID==row.Drug_ID)]
        assigned=r[r.Condition.eq('True Disease')].TIDPC_ROC_AUC.to_numpy()
        random=r[~r.Condition.eq('True Disease')].TIDPC_ROC_AUC.to_numpy()
        assert len(assigned)==1 and len(random)==50
        assert np.isclose(assigned[0],row.TIDPC_AUROC,atol=1e-12,rtol=0)
        assert np.isclose(random.mean(),row.Random_mean_AUROC,atol=1e-12,rtol=0)
        percentiles.append(100*np.mean(random<=assigned[0]+1e-12))
    d['Ablation difference']=d.TIDPC_AUROC-d.Thermal_PPI_AUROC
    d['Random difference']=d.TIDPC_AUROC-d.Random_mean_AUROC
    d['Random percentile']=percentiles
    summary=d[['Dataset','Compound','Thermal_PPI_AUROC','TIDPC_AUROC','Ablation difference','Random_mean_AUROC','Random difference','Random percentile']].rename(columns={'Thermal_PPI_AUROC':'Thermal + PPI AUROC','TIDPC_AUROC':'TIDPC AUROC','Random_mean_AUROC':'Mean random AUROC'})
    detail=runs[['Dataset','Compound','Condition','Disease_Context','TIDPC_ROC_AUC']].rename(columns={'Disease_Context':'Disease context','TIDPC_ROC_AUC':'TIDPC AUROC'})
    detail['Condition']=np.where(detail.Condition.eq('True Disease'),'Assigned','Random')
    stats=pd.DataFrame(json.loads((F3/'Fig3_disease_ablation_statistics.json').read_text()))
    stats['N Nonzero Pairs']=stats.N-stats.N_ties
    stats=stats[['Evaluation','Dataset','N','N Nonzero Pairs','N_right_higher','Median_delta','P','Q']].rename(columns={'N':'N Compounds','N_right_higher':'N Improved','Median_delta':'Median Paired Difference','P':'P Value','Q':'Q Value BH'})
    assert len(stats)==4
    for row in stats.itertuples(index=False,name=None):
        evaluation,dataset,n,nonzero,improved,median,p,q=row
        values=d[d.Dataset.eq(dataset)]['Ablation difference' if evaluation=='Disease-layer ablation' else 'Random difference']
        assert nonzero==np.count_nonzero(np.round(values,12))
        assert improved==np.count_nonzero(np.round(values,12)>0)
        assert np.isclose(median,np.median(values),atol=1e-12,rtol=0)
    return [
        sheet('S10','Compound-level disease-context evaluation.','Disease-layer ablation and random-disease controls; Fig. 3b,c,e,f.',summary,[THERMAL,'Thermal + PPI equally integrates the same thermal evidence and PPI-only PageRank. Ablation difference = TIDPC minus Thermal + PPI. Random difference = assigned TIDPC minus the mean across 50 random contexts.','Random percentile = 100 × fraction of random AUROCs not higher than the assigned AUROC, with ties within 1e-12 counted in full. All-one ties receive 100%; this descriptive percentile is not a significance test.','All observations, including AUROC < 0.5, are retained. Dataset and Compound link to S2 for disease and pharmacological context. Source: Fig3_compound_source.csv and S11.']),
        sheet('S11','Assigned and random disease runs.','116 assigned and 5,800 random runs; no independent DWPR metric.',detail,[THERMAL,'Each compound retains its candidate pool, thermal measurements, PPI edges and annotations across 50 random diseases. Assigned is the researcher-specified context, not a verified indication. Random runs are not independent biological replicates.','Source: benchmark_adjusted_p_20260920/fig3_random/Random_Disease_Control_AUC_ByTask.csv.']),
        sheet('S12','Paired disease-context statistical comparisons.','Two evaluations × two datasets; Fig. 3b,c,e,f.',stats,['One-sided paired Wilcoxon tests favour TIDPC over Thermal + PPI for disease-layer ablation, and assigned over mean random TIDPC AUROC for random controls.','Differences are rounded to 12 decimals before testing; zero differences are excluded. Median Paired Difference uses unrounded compound-level differences. BH correction covers the two datasets separately within each evaluation.','N Improved counts compounds with positive rounded differences. All values remain in tests regardless of figure axis limits. Source: Fig3_disease_ablation_statistics.json.'])]

def export(path,tables):
    specs=[]
    for t in tables:
        s=table_spec(*t);s['publicLayout']=True
        s['widths']=[46 if c=='Context Reference' else 42 if c in ['Reported Indications','Disease context'] else 30 if c in ['Compound','Evaluation','Workflow','Assigned disease context','Context Review Status'] else 25 if c in ['Method','Comparator','Compound Type'] else 18 for c in s['columns']]
        s['formats']=['0.00E+00' if c in ['P Value','Q Value BH'] else '0.0%' if c.startswith(('Hit','Recall')) else '0.000' if ('AUROC' in c or c in METHODS or 'difference' in c.lower() or c.startswith(('Neg log','log2'))) else '0.0' if c=='Random percentile' else 'General' for c in s['columns']]
        specs.append(s)
    artifact_operation({'action':'export','output':str(path),'sheets':specs,'preview_dir':str(QA/path.stem)})
    verify_tables(path,specs)

def main():
    QA.mkdir(parents=True,exist_ok=True)
    previous=QA/'previous';previous.mkdir(exist_ok=True)
    for folder in [F2,F3]:
        for path in folder.glob('Supplementary_Tables_S*.xlsx'):
            backup=previous/path.name
            if not backup.exists():shutil.copy2(path,backup)
    old=read_tables(previous/'Supplementary_Tables_S1_S9_revised.xlsx')
    groups=[(F2,'Supplementary_Tables_S1_S9',public_tables(old)),(F3,'Supplementary_Tables_S10_S12',disease_tables())]
    report={}
    for folder,name,tables in groups:
        output=QA/(name+'_revised.xlsx')
        export(output,tables)
        for suffix in ['.xlsx','_revised.xlsx']:shutil.copy2(output,folder/(name+suffix))
        report[name]={t[0]:{'rows':len(t[3]),'columns':len(t[3].columns)} for t in tables}
    (QA/'verification.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
    print(json.dumps(report,indent=2))

if __name__=='__main__':main()
