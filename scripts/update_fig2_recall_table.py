"""Append audited Recall@K to S5 without rebuilding other supplementary sheets."""
from pathlib import Path
import json
import shutil
import numpy as np
import pandas as pd
import openpyxl
from supplementary_tables import artifact_operation

ROOT=Path(__file__).resolve().parents[1]
QA=ROOT/'artifacts/fig2_revision'

def main():
    path=ROOT/'results/figures/fig2/Supplementary_Tables_S1_S9.xlsx'
    source=openpyxl.load_workbook(path)
    sheet=source['S5_TopK']
    headers=[c.value for c in sheet[5]]
    count=headers.index('Recall') if 'Recall' in headers else len(headers)
    records=[]
    for row in sheet.iter_rows(min_row=6,max_col=count,values_only=True):
        if row[1] is None:break
        records.append(row)
    original=pd.DataFrame(records,columns=headers[:count])
    recall=pd.read_csv(QA/'Fig2_recall_source.csv')
    merged=original.merge(recall.drop(columns='N_Compounds'),on=['Dataset','Method','K'],
                          how='left',validate='one_to_one',sort=False)
    cols=['Recall','Recall_Lo','Recall_Hi']
    assert len(merged)==100 and merged[cols].notna().all().all()
    assert (merged.Recall <= merged.get('Hit',merged.get('Recovery'))+1e-12).all()
    values=merged[cols].values.tolist()
    blank={s.title:[c.coordinate for row in s for c in row if c.value is None and c.has_style
                  and c.__class__.__name__!='MergedCell'] for s in source}
    notes=[{'address':'A1','text':'Supplementary Table S5. Hit@K and Recall@K curves.'},
           {'address':'A2','text':'Hit@K: fraction of compounds with at least one annotated target by K. Recall@K: mean fraction of candidate-pool targets retrieved per compound. Intervals use 2,000 compound bootstrap resamples.','height':65}]
    for j,h in enumerate(headers[:count],1):
        if h in {'Recovery','Lo','Hi'}:
            notes.append({'address':f'{openpyxl.utils.get_column_letter(j)}5',
                          'text':{'Recovery':'Hit','Lo':'Hit_Lo','Hi':'Hit_Hi'}[h]})
    for row in range(6+len(records),sheet.max_row+1):
        value=sheet.cell(row,1).value
        if isinstance(value,str) and 'Lo and Hi' in value:
            notes.append({'address':f'A{row}','text':'Hit_Lo/Hi and Recall_Lo/Hi are 2.5th/97.5th bootstrap percentiles. Compounds are weighted equally. Retrieval uses average-tie rank <= K; recall denominator is the annotated targets in the candidate pool.','height':65})
    backup=QA/'before_S1_S9.xlsx'
    if not backup.exists():shutil.copy2(path,backup)
    output=QA/path.name
    artifact_operation({'action':'append_review','input':str(path),'output':str(output),
        'sheet':'S5_TopK','columns':count,'addedColumns':cols,'values':values,
        'styleAddedHeaders':True,'widths':[18]*3,'formats':['0.0000']*3,'blankCells':blank,'notes':notes,
        'preview_dir':str(QA/'table_preview'),'previews':{'S5':'A5:J11'}})
    revised=openpyxl.load_workbook(output)
    changed={n['address'] for n in notes}
    for s in source:
        for row in s:
            for c in row:
                if s.title=='S5_TopK' and (c.column>count or c.coordinate in changed):continue
                assert revised[s.title][c.coordinate].value==c.value,(s.title,c.coordinate)
    for i,row in enumerate(values,6):
        assert np.allclose([revised['S5_TopK'].cell(i,j).value for j in range(count+1,count+4)],row,rtol=0,atol=1e-14)
    source.close();revised.close()
    try:
        shutil.copy2(output,path)
    except PermissionError:
        path=path.with_name(path.stem+"_revised.xlsx")
        shutil.copy2(output,path)
    (QA/'table_verification.json').write_text(json.dumps({'rows':len(values),'unchanged_other_cells':True}),encoding='utf-8')
    print('S5 updated; all other original cells preserved')

if __name__=='__main__':main()
