"""Refresh the four concise S11 percentile columns, preserving all raw AUCs."""
from pathlib import Path
import shutil
import json
import openpyxl
import pandas as pd
from compound_context import add_random_percentiles, random_percentiles, PERCENTILE_NOTE
from supplementary_tables import artifact_operation

ROOT=Path(__file__).resolve().parents[1]
QA=ROOT/'artifacts/context_review/inclusive_percentiles'


def main():
    QA.mkdir(parents=True,exist_ok=True)
    path=ROOT/'results/figures/fig3/Supplementary_Tables_S10_S12.xlsx'
    original=openpyxl.load_workbook(path)
    sheet=original['S11']
    headers=[sheet.cell(5,j).value for j in range(1,12)]
    records=[]
    for row in sheet.iter_rows(min_row=6,max_col=11,values_only=True):
        if row[1] is None: break
        records.append(row)
    raw=pd.DataFrame(records,columns=headers)
    result=add_random_percentiles(raw)
    added=[c for c in result if c not in raw]
    assert len(added)==4
    values=result[added].astype(object).where(result[added].notna(),None).values.tolist()
    summary=random_percentiles(raw)
    all_tied=summary.TIDPC_N_Random_Tied.eq(50)
    assert summary.loc[all_tied,'TIDPC_Random_Percentile'].eq(100).all()
    expected={'Lysate':35,'Cell':50}
    for dataset,n in expected.items():
        group=summary[summary.Dataset.eq(dataset)]
        assert group.TIDPC_Random_Percentile.eq(100).sum()==n
        assert group.TIDPC_Below_50.sum()==10
    blanks={s.title:[c.coordinate for row in s for c in row if c.value is None and c.has_style
                    and c.__class__.__name__!='MergedCell'] for s in original}
    backup=QA/'before.xlsx'
    if not backup.exists():shutil.copy2(path,backup)
    output=QA/path.name
    note_row=sheet.max_row
    artifact_operation({'action':'append_review','input':str(path),'output':str(output),'sheet':'S11',
       'columns':11,'addedColumns':added,'values':values,'widths':[30,24,30,24],
       'formats':['0.0','General']*2,'clearRange':f'L5:U{5+len(raw)}','blankCells':blanks,
       'notes':[{'address':f'A{note_row}','text':PERCENTILE_NOTE,'height':90}],
       'previews':{'headers':'L5:O7','assigned':'L56:O57','notes':f'A{note_row}:K{note_row}'},
       'preview_dir':str(QA)})
    revised=openpyxl.load_workbook(output)
    for s in original:
        for row in s:
            for c in row:
                if s.title=='S11' and (c.column>=12 or c.coordinate==f'A{note_row}'):continue
                assert revised[s.title][c.coordinate].value==c.value,(s.title,c.coordinate)
    for i,row in enumerate(values,6):
        assert [revised['S11'].cell(i,j).value for j in range(12,16)]==row
    assert all(revised['S11'].cell(5,j).value is None for j in range(16,22))
    report={d:{'n':len(g),'TIDPC_at_100':int(g.TIDPC_Random_Percentile.eq(100).sum()),
               'TIDPC_below_50':int(g.TIDPC_Below_50.sum()),'DWPR_below_50':int(g.DWPR_Below_50.sum())}
            for d,g in summary.groupby('Dataset')}
    report['reviewed_compound_union']=int(summary.loc[summary.DWPR_Below_50|summary.TIDPC_Below_50,'Compound'].nunique())
    assert report['reviewed_compound_union']==23
    (QA/'verification.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
    summary.to_json(ROOT/'artifacts/context_review/percentiles.json',orient='records',indent=2)
    original.close();revised.close();shutil.copy2(output,path)
    print(json.dumps(report))


if __name__=='__main__':main()
