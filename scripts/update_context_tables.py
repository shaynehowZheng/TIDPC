"""Append the reviewed S6 fields and per-compound S11 summaries without rebuilding other sheets."""
from pathlib import Path
import json
import shutil

import openpyxl
import pandas as pd

from compound_context import add_context_review, add_random_percentiles, random_percentiles, S6_NOTE, PERCENTILE_NOTE
from supplementary_tables import artifact_operation

ROOT = Path(__file__).resolve().parents[1]
QA = ROOT / 'artifacts/context_review'


def edit(path, sheetname, transform, note, widths, formats, row_height=None):
    workbook = openpyxl.load_workbook(path)
    sheet = workbook[sheetname]
    headers = [c.value for c in sheet[5]]
    while headers and headers[-1] is None:
        headers.pop()
    if 'Context_Review_Status' in headers or 'DWPR_Random_Percentile' in headers:
        raise ValueError('Enrichment already present; preserve reviewed columns rather than appending twice')
    records = []
    for row in sheet.iter_rows(min_row=6, max_col=len(headers), values_only=True):
        if row[1] is None:
            break
        records.append(row)
    frame = pd.DataFrame(records, columns=headers)
    result = transform(frame)
    added = [col for col in result if col not in headers]
    new_values = result[added].astype(object).where(result[added].notna(), None).values.tolist()
    blanks = {s.title: [cell.coordinate for row in s for cell in row
                         if cell.value is None and cell.has_style and cell.__class__.__name__ != 'MergedCell']
              for s in workbook}
    backup = QA / 'originals' / path.name
    backup.parent.mkdir(parents=True, exist_ok=True)
    if not backup.exists():
        shutil.copy2(path, backup)
    output = QA / path.name
    if sheetname == 'S6_Per_compound':
        previews = {'S6_context': 'V5:X10', 'S6_sources': 'Y5:AB10'}
    else:
        first = 6 + frame.index[frame.Condition.eq('True Disease')][0]
        previews = {'S11_summary': f'L{first}:U{first+1}', 'S11_headers': 'L5:U7'}
    artifact_operation({'action':'append_review','input':str(path),'output':str(output),
        'sheet':sheetname,'columns':len(headers),'addedColumns':added,'values':new_values,
        'widths':widths,'formats':formats,'rowHeight':row_height,'blankCells':blanks,
        'notes':[{'address':f'A{sheet.max_row}', 'text':str(sheet.cell(sheet.max_row,1).value or '')+' '+note}],
        'previews':previews,'preview_dir':str(QA/'after')})
    actual = openpyxl.load_workbook(output)
    assert actual.sheetnames == workbook.sheetnames
    for original in workbook:
        revised = actual[original.title]
        for row in original:
            for cell in row:
                if original.title == sheetname and cell.row == sheet.max_row and cell.column == 1:
                    continue
                if original.title == sheetname and cell.column > len(headers):
                    continue
                found = revised.cell(cell.row, cell.column).value
                assert found == cell.value, (original.title, cell.coordinate, cell.value, found)
    for i, row in enumerate(new_values,6):
        for j,value in enumerate(row,len(headers)+1):
            assert actual[sheetname].cell(i,j).value == value
    workbook.close()
    actual.close()
    shutil.copy2(output,path)
    print(f'Verified all original cells and {len(frame)} enriched rows: {sheetname}')


def main():
    QA.mkdir(parents=True, exist_ok=True)
    edit(ROOT/'results/figures/fig2/Supplementary_Tables_S1_S9.xlsx','S6_Per_compound',
         add_context_review,S6_NOTE,[32,70,80,80,45,22],['@']*6,90)
    edit(ROOT/'results/figures/fig3/Supplementary_Tables_S10_S12.xlsx','S11',
         add_random_percentiles,PERCENTILE_NOTE,[28]*4,
         ['0.0','General']*2)
    tasks = pd.read_csv(ROOT/'results/unsupervised_analysis/Random_Disease_Control_AUC_ByTask.csv')
    summary = random_percentiles(tasks)
    summary.to_json(QA/'percentiles.json',orient='records',indent=2)
    review = add_context_review(summary)
    low = review[review.DWPR_Below_50 | review.TIDPC_Below_50]
    assert low.Compound.nunique() == 23
    assert low.Context_Review_Status.ne('Not reviewed').all()
    report = {'n_compound_datasets': len(summary), 'n_low_distinct_compounds':23,
              'classes':low.drop_duplicates('Compound').Compound_Type.value_counts().to_dict()}
    (QA/'verification.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
    print(report)


if __name__ == '__main__':
    main()
