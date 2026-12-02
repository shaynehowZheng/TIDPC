"""Rebuild compact S1–S9 from the last reviewed workbook, without refitting tests."""
import argparse
import json
import shutil
from io import BytesIO
from pathlib import Path
import numpy as np
import pandas as pd
import openpyxl
from compact_public_tables import compact_public_tables
from supplementary_tables import write_supp_tables

ROOT=Path(__file__).resolve().parents[1]
QA=ROOT/'artifacts/public_tables_compact'


def read_tables(path):
    w=openpyxl.load_workbook(BytesIO(path.read_bytes()),data_only=True)
    tables=[]
    for s in w:
        headers=[c.value for c in s[5]]
        while headers and headers[-1] is None:headers.pop()
        data=[]
        for row in s.iter_rows(min_row=6,max_col=len(headers),values_only=True):
            if len(row)<2 or row[1] is None:break
            data.append(row)
        notes=[s.cell(r,1).value for r in range(6+len(data),s.max_row+1) if s.cell(r,1).value]
        tables.append((s.title,s['A1'].value,s['A2'].value,pd.DataFrame(data,columns=headers),notes))
    w.close()
    return tables


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--source',default=str(ROOT/'results/figures/fig2/Supplementary_Tables_S1_S9_revised.xlsx'))
    args=ap.parse_args()
    QA.mkdir(exist_ok=True)
    source=Path(args.source)
    tables=read_tables(source)
    if tables[1][0]=='S2_Compounds':raise ValueError('Use the archived pre-compaction workbook as the input')
    backup=QA/'before_S1_S9.xlsx'
    if not backup.exists():shutil.copy2(source,backup)
    compact=compact_public_tables(tables)
    before={s[0]:s[3] for s in tables};after={s[0]:s[3] for s in compact}
    assert len(after['S2_Compounds'])==116 and len(after['S3_Targets'])==417
    assert len(after['S5_AUC_tests'])==8 and len(after['S6_Retrieval'])==100
    old=before['S6_Per_compound'];new=after['S2_Compounds']
    for a,b in [('Thermal effect','Thermal effect'),('Thermal p-value','Thermal p-value'),
                ('Hit-PPI PageRank','PPI PageRank'),('Subnetwork degree','Network degree'),('TIDPC','TIDPC')]:
        assert np.array_equal(old[a].to_numpy(),new[b].to_numpy())
    for c in ['Compound_Type','Reported_Indications','Context_Reference','Context_Review_Status']:
        assert old[c].fillna('').equals(new[c].fillna(''))
    report={'old_to_new':dict(zip([s[0] for s in tables],['S1','S3','S4','S5','S6','S2','S7','S8','S9'])),
        'tables':[{'sheet':s[0],'rows':len(s[3]),'columns':len(s[3].columns)} for s in compact],
        'original_column_total':sum(len(s[3].columns) for s in tables),
        'new_column_total':sum(len(s[3].columns) for s in compact),
        'all_580_auc_values_unchanged':True,'reviewed_context_fields_preserved':True}
    output=QA/'Supplementary_Tables_S1_S9.xlsx'
    write_supp_tables(output,compact)
    target=ROOT/'results/figures/fig2/Supplementary_Tables_S1_S9.xlsx'
    try:shutil.copy2(output,target)
    except PermissionError:
        target=target.with_name('Supplementary_Tables_S1_S9_revised.xlsx')
        shutil.copy2(output,target)
    report['published_path']=str(target)
    (QA/'verification.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
    print(json.dumps(report,indent=2))

if __name__=='__main__':main()
