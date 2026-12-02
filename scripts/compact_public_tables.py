"""Publication schema for S1–S9; preserves source values and removes redundant fields."""
import pandas as pd

METHOD_NAMES={'Hit-PPI PageRank':'PPI PageRank','Subnetwork degree':'Network degree'}
DATASETS={'Public PISA lysate':'Lysate','Public PISA cell':'Cell'}
METHODS=['Thermal effect','Thermal p-value','PPI PageRank','Network degree','DWPR','TIDPC']
N_NOTE='Public PISA: 50 lysate and 66 cell compounds. Response threshold: adjusted P < 0.05. Candidate pools are identical across methods within a compound.'
SOURCE='Target annotations: Van Vranken et al., Supplementary Table 1 (supp1-v1.xlsx), used without manual addition, removal or reassignment.'
H2H='Published workflow: combined Cell Painting + PISA, Johansson et al., Appendix Figs. S14–S17. AUCs were transcribed at the published two-decimal precision. All TIDPC head-to-head AUCs use adjusted P < 0.01.'


def compact_public_tables(sheets):
    if sheets[1][0]=='S2_Compounds':return sheets
    legacy={s[0]:s for s in sheets}
    def data(name):
        f=legacy[name][3].copy().rename(columns=METHOD_NAMES)
        for c in ['Dataset','Source']:
            if c in f:f[c]=f[c].replace(DATASETS)
        if 'Method' in f:f['Method']=f.Method.replace(METHOD_NAMES)
        return f
    result=[]
    def add(number,name,title,description,frame,notes):
        result.append((f'S{number}_{name}',f'Supplementary Table S{number}. {title}',description,frame,notes))

    c=data('S1_Cohort')
    assert c.Compounds_With_Engaged_Target.equals(c.Compounds_In_Primary_Benchmark)
    add(1,'Cohorts','Public PISA benchmark cohorts.',
        'Compound and annotated-target coverage from the source assays to the evaluation cohort.',
        c[['Dataset','Assayed_Compounds','Compounds_With_Curated_Targets','Compounds_With_Quantified_Target',
           'Compounds_In_Primary_Benchmark','Curated_Target_Pairs','Quantified_Target_Pairs',
           'Engaged_Target_Pairs','Candidate_Pool_Median','Candidate_Pool_Min']].rename(columns={
               'Compounds_In_Primary_Benchmark':'Benchmark_Compounds','Engaged_Target_Pairs':'Benchmark_Target_Pairs'}),
        [SOURCE,'Thermal response requires adjusted P < 0.05 and non-zero absolute log2 fold change. All compounds with an engaged annotated target were evaluable in this benchmark.',
         'Candidate-pool maximum is 500 in both datasets. Candidate counts here describe the evaluated pools. Target pairs are compound–target records, not unique proteins.'])

    compound=data('S6_Per_compound')
    assert not compound.duplicated(['Dataset','Compound']).any()
    selected=['Dataset','Compound','Assigned_disease_context','N_Candidates','N_Positive',*METHODS,
              'Compound_Type','Reported_Indications','Context_Reference','Context_Review_Status']
    dates=sorted(compound.Context_Review_Date.dropna().astype(str).unique())
    add(2,'Compounds','Disease contexts and per-compound AUC.',
        'Disease inputs, candidate counts, six-configuration ROC AUC and reviewed pharmacological context. Source data for Fig. 2b,e; Supplementary Fig. S1 shows the five original configurations.',
        compound[selected].rename(columns={'N_Positive':'N_Targets'}),
        [N_NOTE,'The six scoring columns contain ROC AUC. Thermal p-value, DWPR and TIDPC provide the component comparison. Dataset and Compound jointly identify each record. N_Targets counts positives within the candidate pool.',
         'Assigned disease contexts were selected by the researchers and are not necessarily approved indications. They were not supplied by the source PISA study.',
         'Context information was retrospectively reviewed for all compounds in this table. Review dates: '+', '.join(dates)+'. Sources document representative uses and do not establish the original rationale for the assigned disease inputs.',
         'Reported_Indications distinguishes approved indications from clinical and preclinical research uses. Compound categories describe evidence in the cited sources, not an exhaustive regulatory audit. Context_Review_Status retains evidence limitations.'])

    t=data('S2_Targets')
    assert t.Quantified.equals(t.Detected) and t.Engaged.equals(t.Benchmark_Positive)
    add(3,'Targets','Annotated-target coverage and thermal response.',
        'All 417 source-annotated compound–target records, including targets outside the evaluation cohort.',
        t[['Source','Compound','Target','Quantified','log2_FC','P_Val','log10_adjp','Benchmark_Positive']].rename(
            columns={'Source':'Dataset','P_Val':'Neg_log10_P','log10_adjp':'Neg_log10_Adjusted_P'}),
        [SOURCE,'Neg_log10_P and Neg_log10_Adjusted_P are negative base-10 logarithms of the raw and adjusted P values; source numbers are unchanged. Blank thermal measurements denote unavailable values.',
         'Benchmark_Positive requires the annotated target to be in the eligible candidate pool. In these records, Engaged equals Benchmark_Positive and Detected equals Quantified; duplicate columns were removed. Thermal response requires non-zero absolute log2FC and adjusted P < 0.05.'])

    curves=data('S5_TopK').rename(columns={'Recovery':'Hit','Lo':'Hit_Lo','Hi':'Hit_Hi'})
    assert curves[['Recall','Recall_Lo','Recall_Hi']].notna().all().all()
    summary=[]
    for _,row in data('S3_Method_summary').iterrows():
        values=compound.loc[compound.Dataset.eq(row.Dataset),row.Method]
        q=values.quantile([.25,.75])
        rec={'Dataset':row.Dataset,'Method':row.Method,'Median_AUC':row.Median_PerCompound_AUC,
             'Q1_AUC':q.loc[.25],'Q3_AUC':q.loc[.75]}
        for k in [5,10]:
            r=curves.loc[curves.Dataset.eq(row.Dataset)&curves.Method.eq(row.Method)&curves.K.eq(k)].iloc[0]
            rec[f'Hit@{k}']=r.Hit;rec[f'Recall@{k}']=r.Recall
        summary.append(rec)
    add(4,'Methods','Method performance summary.',
        'AUC distribution and short-list retrieval at K = 5 and 10 for each method.',
        pd.DataFrame(summary)[['Dataset','Method','Median_AUC','Q1_AUC','Q3_AUC','Hit@5','Hit@10','Recall@5','Recall@10']],
        [N_NOTE,'Q1/Q3 are the 25th/75th percentiles of per-compound AUC. AUC inference is in Supplementary Table S5.',
         'Hit@K is the fraction of compounds with at least one annotated target at average-tie rank <= K. Recall@K is the equal-weight compound mean of the fraction of candidate-pool annotated targets retrieved. Full curves and confidence intervals are in Supplementary Table S6.'])

    tests=data('S4_Paired_tests');tests=tests.loc[tests.Metric.eq('Per-compound ROC AUC')]
    add(5,'AUC_tests','Paired AUC comparisons with TIDPC.',
        'One comparison per baseline and dataset. Source statistics for Fig. 2b,e.',
        tests[['Dataset','Method','N_Tested_Pairs','N_Reference_Better','Median_Delta','P_Value','Q_Value_BH']].rename(
            columns={'Method':'Comparator','N_Tested_Pairs':'N_Nonzero_Pairs','N_Reference_Better':'N_TIDPC_Higher','Median_Delta':'Median_AUC_Difference'}),
        [N_NOTE,'All comparisons use one-sided paired Wilcoxon signed-rank tests favouring TIDPC. Zero differences are excluded; N_Nonzero_Pairs gives the resulting sample size. Median_AUC_Difference is the median of within-compound TIDPC minus comparator AUC differences.',
         'Q_Value_BH is the Benjamini–Hochberg-adjusted P value across five comparisons within each dataset, including DWPR.'])

    add(6,'Retrieval','Hit@K and Recall@K curves.',
        'Full curve values and 95% confidence intervals. Source data for Fig. 2c,d,f,g.',
        curves[['Dataset','Method','K','Hit','Hit_Lo','Hit_Hi','Recall','Recall_Lo','Recall_Hi']],
        [N_NOTE,'Hit is the fraction of compounds with at least one target at rank <= K. Recall is the equal-weight compound mean of targets retrieved divided by annotated targets in that candidate pool. Ranks use average ties, including at the K boundary.',
         'Lo/Hi are the 2.5th/97.5th percentiles from 2,000 compound bootstrap resamples (seed 42). All retrieval columns are stored as fractions and displayed as percentages. Candidate-pool coverage is reported separately in Supplementary Tables S1 and S3.'])

    h=data('S7_H2H_scope')
    h['Reference_Status']=h.Reference_Status.replace({'Defined':'','Reported as NA in source':'Reported NA','No published AUC':'No available AUC'})
    h['TIDPC_Status']=h.TIDPC_Status.replace({'Defined':'','No annotated target retained at adjusted P < 0.01':'No responsive annotated target',
        'Known target was not quantified or did not meet the thermal-engagement criterion':'No quantified/engaged annotated target'})
    add(7,'H2H_coverage','External-comparison coverage and AUC.',
        'All 76 compounds represented in the available comparison outputs, including undefined AUCs. Source data for Fig. 2h,i.',
        h[['Compound','Coverage_Category','TIDPC_AUC_AdjustedP_LT_0.01','Reference_AUC',
           'TIDPC_N_Candidates','TIDPC_N_Positive','TIDPC_Status','Reference_Status']].rename(columns={
               'TIDPC_AUC_AdjustedP_LT_0.01':'TIDPC_AUC','Reference_AUC':'Published_AUC','TIDPC_N_Positive':'TIDPC_N_Targets',
               'TIDPC_Status':'TIDPC_Missing_Reason','Reference_Status':'Published_Missing_Reason'}),
        [H2H,'Blank AUCs are undefined or unavailable, not zero. Missing-reason fields are blank when AUC is defined. Published source records reported as NA remain missing; no imputation was performed.',
         'Coverage refers to available benchmark outputs, not the intrinsic scope of an algorithm. N_Targets counts annotated targets within the TIDPC candidate pool.'])

    hsum=data('S8_H2H_summary');distribution=hsum.loc[hsum.Summary_Type.eq('AUC distribution')]
    add(8,'H2H_summary','External-comparison AUC distributions.',
        'Descriptive AUC summaries for all evaluable, shared and workflow-only compounds.',
        distribution[['Cohort','Workflow','N_Compounds','Median_AUC','Q1_AUC','Q3_AUC']],
        [H2H,'Coverage over 76 compounds: TIDPC only, 37; both workflows, 24; published workflow only, 8; neither, 7. All evaluable sets therefore contain 61 TIDPC and 32 published-workflow compounds.',
         'All-evaluable and workflow-only distributions are descriptive because the compound sets differ. Q1/Q3 are the 25th/75th percentiles. Paired inference is restricted to the 24 shared compounds and is reported in Supplementary Table S9.'])

    paired=data('S9_H2H_paired');inference=hsum.loc[hsum.Summary_Type.eq('Paired inference')].iloc[0]
    add(9,'H2H_paired','Paired external-comparison AUCs.',
        'Compound-level results for the 24 shared compounds. Source data for Fig. 2j.',
        paired[['Compound','TIDPC_AUC_AdjustedP_LT_0.01','Reference_AUC','Delta_AUC_TIDPC_minus_Published']].rename(
            columns={'TIDPC_AUC_AdjustedP_LT_0.01':'TIDPC_AUC','Reference_AUC':'Published_AUC','Delta_AUC_TIDPC_minus_Published':'AUC_Difference'}),
        [H2H,'AUC_Difference is TIDPC minus published-workflow AUC. Candidate counts and coverage are in Supplementary Table S7.',
         f'Exact one-sided paired Wilcoxon signed-rank test favouring TIDPC: P = {inference.P_Value:.15g}; {int(inference.N_Tested)} non-zero pairs, {int(inference.N_Tied)} ties. TIDPC has higher AUC for {int(inference.N_TIDPC_Higher)} compounds and lower AUC for {int(inference.N_Published_Higher)}. Median paired difference = {inference.Median_Delta:.15g}. This single comparison uses the nominal P value.'])
    return result


def style_public_spec(spec):
    spec['publicLayout']=True
    widths=[];formats=[]
    for c in spec['columns']:
        if c=='Context_Reference':width=46
        elif c=='Reported_Indications':width=40
        elif c in ['Assigned_disease_context','Context_Review_Status']:width=29
        elif c=='Compound':width=29
        elif c in ['Method','Comparator','Compound_Type']:width=24
        elif c=='Cohort':width=20
        elif c in ['TIDPC_Missing_Reason','Published_Missing_Reason','Workflow']:width=32
        elif c in ['Dataset','K']:width=12
        elif c in METHODS:width=15
        else:width=min(max(len(c)*.65,14),25)
        widths.append(width)
        if c.startswith(('Hit','Recall')):fmt='0.0%'
        elif c in ['P_Value','Q_Value_BH']:fmt='0.00E+00'
        elif c in METHODS or 'AUC' in c:fmt='0.000'
        elif c in ['log2_FC','Neg_log10_P','Neg_log10_Adjusted_P']:fmt='0.000'
        else:fmt='General'
        formats.append(fmt)
    spec['widths']=widths;spec['formats']=formats
    labels={c:c.replace('_',' ') for c in spec['columns']}
    spec['columns']=[labels[c] for c in spec['columns']]
    for old,new in sorted(labels.items(),key=lambda item:len(item[0]),reverse=True):
        if old!=new:spec['notes']=[note.replace(old,new) for note in spec['notes']]
    return spec
