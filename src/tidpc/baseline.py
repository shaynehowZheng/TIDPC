"""按键只读比较论文 CSV 基线快照。"""
from pathlib import Path
import numpy as np
import pandas as pd
from .artifacts import write_json

SOURCES = ('Public_PISA_cell', 'Public_PISA_lysate')
TABLES = {
    'Benchmark_Candidates_With_Consensus_Metrics.csv': ['Drug_ID', 'Gene'],
    'Benchmark_True_Target_Rank_Long.csv': ['Benchmark_ID', 'Method'],
    'Benchmark_Hit_MRR_Summary.csv': ['Method'],
    'Compound_ROC/Compound_ROC_AUC_Summary.csv': ['Drug_ID', 'Method'],
    'Benchmark_AUC_Summary.csv': ['Method'],
}
def compare_table(actual, baseline, keys, detail_path):
    old, new = pd.read_csv(baseline), pd.read_csv(actual)
    if old.duplicated(keys).any() or new.duplicated(keys).any():
        return {'passed': False, 'error': 'Duplicate row keys'}
    old, new = old.set_index(keys).sort_index(), new.set_index(keys).sort_index()
    missing, extra = old.index.difference(new.index), new.index.difference(old.index)
    common = old.index.intersection(new.index)
    report = {'baseline_rows': len(old), 'actual_rows': len(new), 'missing_rows': len(missing),
              'extra_rows': len(extra), 'missing_columns': sorted(set(old)-set(new)), 'columns': {}}
    differences = []
    for kind, rows in [('missing', missing), ('extra', extra)]:
        for key in rows: differences.append({'key': str(key), 'column': '', 'issue': kind})
    for col in old.columns.intersection(new.columns):
        a, b = old.loc[common, col], new.loc[common, col]
        numeric = pd.api.types.is_numeric_dtype(a)
        if numeric:
            av, bv = a.to_numpy(float), pd.to_numeric(b, errors='coerce').to_numpy(float)
            exact = (col.endswith('_Rank') or col == 'Rank' or col == 'TIDPC_Rank_Change_From_P') or col.startswith('N_') or col in ('Is_True_Target','Total_Candidates')
            equal = (av == bv) | (np.isnan(av) & np.isnan(bv)) if exact else np.isclose(av,bv,rtol=1e-7,atol=1e-10,equal_nan=True)
            finite = np.isfinite(av) & np.isfinite(bv)
            maximum = float(np.max(np.abs(av[finite]-bv[finite]))) if finite.any() else None
            report['columns'][col] = {'equal': bool(equal.all()), 'exact': exact, 'max_abs_difference': maximum}
        else:
            equal = (a.fillna('').astype(str).to_numpy() == b.fillna('').astype(str).to_numpy())
            report['columns'][col] = {'equal': bool(equal.all())}
        for i in np.flatnonzero(~equal):
            differences.append({'key': str(common[i]), 'column': col, 'issue': 'value',
                                'baseline': str(a.iloc[i]), 'actual': str(b.iloc[i])})
    pd.DataFrame(differences,columns=['key','column','issue','baseline','actual']).to_csv(detail_path,index=False)
    report['passed'] = not len(missing) and not len(extra) and not report['missing_columns'] and all(v['equal'] for v in report['columns'].values())
    return report

def compare_baseline(actual, baseline, output):
    output = Path(output)
    output.parent.mkdir(parents=True,exist_ok=True)
    detail_dir = output.parent / (output.stem + '_differences')
    detail_dir.mkdir(exist_ok=True)
    reports = []
    for source in SOURCES:
        for relative, keys in TABLES.items():
            directory = 'Benchmark_' + source
            a, b = Path(actual)/directory/relative, Path(baseline)/directory/relative
            report = {'source': source, 'table': relative}
            if not a.is_file() or not b.is_file():
                report.update(passed=False,error='Required table missing',actual_exists=a.is_file(),baseline_exists=b.is_file())
            else:
                report.update(compare_table(a,b,keys,detail_dir/(source+'_'+Path(relative).name)))
            reports.append(report)
            print(('通过' if report['passed'] else '失败')+' '+source+' / '+relative,flush=True)
    write_json(output, {'passed': all(r['passed'] for r in reports), 'actual': str(actual),
                       'baseline': str(baseline), 'tables': reports,
                       'scope': 'Candidate, target rank, Hit/MRR and ROC CSVs; random controls and figures require separate validation.'})
    return all(r['passed'] for r in reports)
