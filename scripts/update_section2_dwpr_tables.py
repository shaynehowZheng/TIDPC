"""Refresh DWPR tables from Fig2 sources, preserving curated workbook records.

Run with the bundled Python runtime after exporting current Fig2 source data.
Workbook authoring is delegated to the bundled artifact-tool exporter.
"""
import json
import shutil
from pathlib import Path
import pandas as pd
import openpyxl
from openpyxl.utils import get_column_letter
from supplementary_tables import artifact_operation

ROOT = Path(__file__).resolve().parents[1]
FIG = ROOT / 'results/figures/fig2'
AUDIT = ROOT / 'artifacts/s_tables_dwpr'
FILE = FIG / 'Supplementary_Tables_S1_S9_revised.xlsx'
METHODS = ['Thermal effect','Thermal p-value','PPI PageRank','Network degree','DWPR','TIDPC']
NAMES = {'Public PISA lysate':'Lysate','Public PISA cell':'Cell',
         'Hit-PPI PageRank':'PPI PageRank','Subnetwork degree':'Network degree'}

def source(name):
    f = pd.read_csv(FIG / name, float_precision='round_trip').rename(columns=NAMES)
    for c in ['Dataset','Method']:
        if c in f: f[c] = f[c].replace(NAMES)
    return f

def records(sheet):
    headers = [c.value for c in sheet[5]]
    rows = []
    for values in sheet.iter_rows(min_row=6, values_only=True):
        if values[0] is None: break
        rows.append(values)
    return pd.DataFrame(rows, columns=headers)

def main():
    AUDIT.mkdir(exist_ok=True, parents=True)
    backup = AUDIT / 'before.xlsx'
    if not backup.exists(): shutil.copy2(FILE, backup)
    workbook = openpyxl.load_workbook(backup)
    auc = source('Fig2_auc_source.csv')
    hit = source('Fig2_hit_source.csv')
    recall = source('Fig2_recall_source.csv')
    curves = hit.merge(recall,on=['Dataset','Method','K','N_Compounds'],validate='one_to_one')
    curves = curves.rename(columns={'Recovery':'Hit','Lo':'Hit Lo','Hi':'Hit Hi',
        'Recall_Lo':'Recall Lo','Recall_Hi':'Recall Hi'})
    tables = {}
    compounds = records(workbook['S2_Compounds'])
    compounds = compounds.merge(auc[['Dataset','Compound','DWPR']],on=['Dataset','Compound'],validate='one_to_one')
    cols = list(compounds.columns); cols.remove('DWPR'); cols.insert(cols.index('TIDPC'),'DWPR')
    tables['S2_Compounds'] = compounds[cols]
    summary = records(workbook['S4_Methods'])
    added = []
    for ds in ['Lysate','Cell']:
        vals = auc.loc[auc.Dataset.eq(ds),'DWPR']
        row = {'Dataset':ds,'Method':'DWPR','Median AUC':vals.median(),'Q1 AUC':vals.quantile(.25),'Q3 AUC':vals.quantile(.75)}
        for k in [5,10]:
            point = curves.loc[curves.Dataset.eq(ds)&curves.Method.eq('DWPR')&curves.K.eq(k)].iloc[0]
            for metric in ['Hit','Recall']: row[f'{metric}@{k}'] = point[metric]
        added.append(row)
    tables['S4_Methods'] = pd.concat([summary,pd.DataFrame(added)],ignore_index=True)
    tests = pd.DataFrame(json.loads((FIG/'Fig2_auc_tests.json').read_text()))
    tests['Dataset'] = tests.Dataset.replace(NAMES)
    tests['Method'] = tests.Method.replace(NAMES)
    tests = tests.rename(columns={'Method':'Comparator','N_Tested_Pairs':'N Nonzero Pairs',
        'N_Reference_Better':'N TIDPC Higher','Median_Delta':'Median AUC Difference','P_Value':'P Value','Q_Value_BH':'Q Value BH'})
    tables['S5_AUC_tests'] = tests[[c.value for c in workbook['S5_AUC_tests'][5]]]
    retrieval = records(workbook['S6_Retrieval'])
    tables['S6_Retrieval'] = pd.concat([retrieval,curves.loc[curves.Method.eq('DWPR'),retrieval.columns]],ignore_index=True)
    specs = []
    for name, frame in tables.items():
        s = workbook[name]; old = records(s)
        if name != 'S2_Compounds':
            method = 'Comparator' if name == 'S5_AUC_tests' else 'Method'
            frame = frame.sort_values(['Dataset',method]+(['K'] if 'K' in frame else []),
                key=lambda col: col.map({'Lysate':0,'Cell':1}) if col.name=='Dataset' else col.map(dict(zip(METHODS,range(6)))) if col.name==method else col)
        notes = [s.cell(r,1).value for r in range(7+len(old),s.max_row+1) if s.cell(r,1).value]
        description = s['A2'].value
        if name == 'S2_Compounds':
            description = 'Disease inputs, candidate counts, six-configuration ROC AUC and reviewed pharmacological context. Source data for Fig. 2b,e; Supplementary Fig. S1 shows the five original configurations.'
            notes[1] = 'The six scoring columns contain ROC AUC. Thermal p-value, DWPR and TIDPC provide the component comparison. Dataset and Compound jointly identify each record. N Targets counts positives within the candidate pool.'
        if name == 'S5_AUC_tests':
            description = 'Five paired comparisons with TIDPC per dataset, including DWPR. Source statistics for Fig. 2b,e.'
            notes[-1] = 'Q Value BH is the Benjamini-Hochberg-adjusted P value across five comparisons within each dataset, including DWPR.'
        oldcols = [c.value for c in s[5]]
        widths=[]; formats=[]
        for col in frame.columns:
            idx = oldcols.index('TIDPC' if col=='DWPR' else col)+1
            widths.append(s.column_dimensions[get_column_letter(idx)].width)
            formats.append(s.cell(6,idx).number_format)
        specs.append(dict(name=name,title=s['A1'].value,description=description,columns=list(frame.columns),
            values=frame.astype(object).where(frame.notna(),None).values.tolist(),notes=notes,publicLayout=True,
            widths=widths,formats=formats,oldMerges=[str(m) for m in s.merged_cells.ranges],
            clearRange=f'A1:{get_column_letter(max(s.max_column,len(frame.columns)))}{max(s.max_row,len(frame)+10)}',
            rowHeights={str(r):s.row_dimensions[r].height for r in range(6,6+len(old)) if s.row_dimensions[r].height} if name=='S2_Compounds' else {}))
    payload = dict(action='replace_tables',input=str(backup),output=str(FILE),sheets=specs,
        preview_dir=str(AUDIT/'after'),blankCells={s.title:[c.coordinate for row in s for c in row if c.value is None] for s in workbook})
    artifact_operation(payload)
    result = openpyxl.load_workbook(FILE)
    for name in workbook.sheetnames:
        if name not in tables:
            before = {(c.coordinate):c.value for row in workbook[name] for c in row if c.value is not None}
            after = {(c.coordinate):c.value for row in result[name] for c in row if c.value is not None}
            assert before == after, name
        else:
            actual = records(result[name])
            expected = tables[name]
            keys = ['Dataset','Compound'] if name=='S2_Compounds' else ['Dataset','Comparator'] if name=='S5_AUC_tests' else ['Dataset','Method']+(['K'] if name=='S6_Retrieval' else [])
            pd.testing.assert_frame_equal(actual.set_index(keys).sort_index(),expected.set_index(keys).sort_index(),check_dtype=False,rtol=1e-13,atol=1e-15)
            old = records(workbook[name]); common = list(old.columns)
            if name=='S5_AUC_tests': common.remove('Q Value BH')
            pd.testing.assert_frame_equal(actual.set_index(keys).loc[old.set_index(keys).index,[c for c in common if c not in keys]],old.set_index(keys)[[c for c in common if c not in keys]],check_dtype=False,rtol=1e-12,atol=1e-15)
    (AUDIT/'verification.json').write_text(json.dumps({'verified':True,'rows':{n:len(records(result[n])) for n in result.sheetnames},'preserved':'All original values except S5 BH q values; all curated S2 fields; all unaffected sheet contents'},indent=2))
    print('DWPR table refresh and preservation checks passed.')

if __name__ == '__main__': main()
