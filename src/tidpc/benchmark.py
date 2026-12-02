"""公开数据复现与网页任务共用 analyze_compound 分析核心。"""
from dataclasses import asdict
from pathlib import Path
from types import SimpleNamespace
import json
import random
import platform
import importlib.metadata
import numpy as np
import pandas as pd
from .core import AnalysisConfig, AnalysisError, analyze_compound
from .resources import load_resources, sha256
from .public import load_public_pisa_data, normalize_inputs_before_engagement
from .artifacts import write_json
from .evaluation import auc, export_benchmark
from .kg import normalize_disease_key

def load_public(config):
    args = SimpleNamespace(
        public_pisa_processed_files=';'.join(config['public_files']),
        public_pisa_info_path=config['public_info'],
        public_pisa_default_indication=config.get('default_indication','cancer'),
        data_source_scope='public',
    )
    meta, omics, loading = load_public_pisa_data(args)
    if meta.empty or loading.get('Loaded', pd.Series(dtype=bool)).eq(False).any():
        raise ValueError('部分公开输入未能加载，请检查配置文件。')
    meta, omics = normalize_inputs_before_engagement(meta, omics)
    return meta, omics, loading

def run_benchmark(config, output, progress=print):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    write_json(output/'config.json', config)
    progress('Loading Public PISA measurements')
    meta, omics, loading = load_public(config)
    loading.to_csv(output/'Public_PISA_Loading_Report.csv',index=False)
    # 仅保留简洁元数据，不嵌入原始重复测量数组。
    meta[[c for c in ['Drug_ID','Compound Name','Indications','Source','Targets'] if c in meta]].to_csv(output/'metadata.csv',index=False)
    progress('Loading native knowledge graph')
    resources = load_resources(config['kg_nodes'], config['kg_edges'], config.get('ppi_default_weight',.01))
    analysis_config = AnalysisConfig(**{**config.get('analysis',{}), 'retain_known_targets': True})
    results, audits, successful = [], [], {}
    for number, (_, row) in enumerate(meta.iterrows(), 1):
        drug = row.Drug_ID
        try:
            result = analyze_compound(omics[drug], row.Indications, resources, analysis_config,
                                      drug_id=drug, compound=row['Compound Name'], source=row.Source,
                                      known_targets=row.Target_List)
            results.append(result.candidates)
            successful[drug] = (row, result)
            audits.append({'Drug_ID':drug, 'status':'success', **{k:v for k,v in result.diagnostics.items() if k!='resource_version'}})
        except AnalysisError as exc:
            audits.append({'Drug_ID':drug,'status':exc.code})
        if number % 10 == 0:
            progress(f'Ranked {number}/{len(meta)} public compounds')
    if not results:
        raise RuntimeError('没有可分析的公开化合物。')
    candidates = pd.concat(results,ignore_index=True)
    candidates.to_csv(output/'All_Candidates_Rank_All_Sources.csv',index=False)
    pd.DataFrame(audits).to_csv(output/'analysis_audit.csv',index=False)
    for source, group in candidates.groupby('Source'):
        slug = source.replace(' ','_')
        group.to_csv(output/f'All_Candidates_Rank_{slug}.csv',index=False)
        export_benchmark(group, output/f'Benchmark_{slug}', source)
    samples = int(config.get('random_disease_samples',0))
    if samples:
        rng = random.Random(int(config.get('random_disease_seed',42)))
        records = []
        eligible = sorted(drug for drug,(_,result) in successful.items() if result.candidates.Is_True_Target.any())
        for number, drug in enumerate(eligible,1):
            row, result = successful[drug]
            available = [d for d in resources.diseases if d != row.Indications]
            diseases = rng.choices(available,k=samples) if len(available)<samples else rng.sample(available,samples)
            pairs = [('True Disease',row.Indications,result)]
            for disease in diseases:
                control = analyze_compound(omics[drug],disease,resources,analysis_config,drug_id=drug,
                                           compound=row['Compound Name'],source=row.Source,known_targets=row.Target_List)
                pairs.append(('Random Disease',disease,control))
            for i,(condition,disease,value) in enumerate(pairs):
                frame=value.candidates
                records.append({'task_id': drug+'::TRUE' if i==0 else f'{drug}::RDM::{i-1}',
                                'Drug_ID':drug,'Compound':row['Compound Name'],'Source':row.Source,
                                'Condition':condition,'Disease_Context':disease,'N_Candidates':len(frame),
                                'N_Positive':int(frame.Is_True_Target.sum()),'N_Negative':int((frame.Is_True_Target==0).sum()),
                                'DWPR_ROC_AUC':auc(frame,'DiseaseWeighted_PageRank'),'TIDPC_ROC_AUC':auc(frame,'TIDPC_Score')})
            if number % 5 == 0:
                progress(f'Random-disease controls: {number}/{len(eligible)} compounds')
        pd.DataFrame(records).to_csv(output/'Random_Disease_Control_AUC_ByTask.csv',index=False)
    if config.get('comparison_file'):
        from .comparison import _read_reference_auc, _read_our_auc, build_comparison, summarize_comparison
        from .evaluation import SPECS
        comparison=output/'CellPainting_AUC_Comparison'
        comparison.mkdir()
        reference=_read_reference_auc(Path(config['comparison_file']))
        ours=_read_our_auc(output/'Benchmark_Public_PISA_cell/Compound_ROC/Compound_ROC_AUC_Summary.csv',SPECS[-1][2])
        matched,audit=build_comparison(reference,ours)
        audit.to_csv(comparison/'AUC_Comparison_Match_Audit.csv',index=False)
        matched.to_csv(comparison/'AUC_Comparison_23_Compounds.csv',index=False)
        summarize_comparison(matched).to_csv(comparison/'AUC_Comparison_Summary.csv',index=False)
    inputs=[config['kg_nodes'],config['kg_edges'],config['public_info'],*config['public_files']]
    if config.get('comparison_file'): inputs.append(config['comparison_file'])
    write_json(output/'manifest.json',{'schema':1,'core':'0.1.0','status':'complete','scope':'public',
               'config':config,'resources':resources.version,
               'python':platform.python_version(),
               'versions':{p:importlib.metadata.version(p) for p in ['numpy','pandas','scipy','networkx','pyarrow','openpyxl','scikit-learn']},
               'inputs':{str(p):sha256(p) for p in inputs},
               'outputs':{p.relative_to(output).as_posix():sha256(p) for p in output.rglob('*.csv')}})
    return output

# 保留兼容导入，共用一份比较实现。
from .baseline import compare_baseline
