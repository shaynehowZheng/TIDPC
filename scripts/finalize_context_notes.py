"""Synchronise workbook notes after integrating the former S3 into Figure 3."""
from pathlib import Path
import shutil
import openpyxl
from supplementary_tables import artifact_operation

ROOT = Path(__file__).resolve().parents[1]
QA = ROOT/'artifacts/context_review'


def main():
    for name, sheetname in [('fig2/Supplementary_Tables_S1_S9.xlsx','S6_Per_compound'),
                            ('fig3/Supplementary_Tables_S10_S12.xlsx','S11')]:
        path=ROOT/'results/figures'/name
        original=openpyxl.load_workbook(path)
        sheet=original[sheetname]
        edits=[]
        heights={}
        if sheetname=='S11':
            edits=[{'sheet':'S11','address':'A2','text':'Task-level ROC AUCs and compound-level random-disease percentiles for TIDPC and DWPR. Source data for Fig. 3c,d.'},
                   {'sheet':'S12','address':'A2','text':'Compound-level comparisons for evidence-layer ablation and random-disease controls in Fig. 3 and Supplementary Fig. S2.'},
                   {'sheet':'S11','address':f'A{sheet.max_row-1}','text':str(sheet.cell(sheet.max_row-1,1).value).replace('For plots and paired tests','For paired tests')},
                   {'sheet':'S11','address':f'A{sheet.max_row}','text':sheet.cell(sheet.max_row,1).value,'height':120}]
            previews={'S11_notes':f'A{sheet.max_row-1}:K{sheet.max_row}'}
        else:
            # Retain original compact rows for compounds outside the targeted review.
            backup=openpyxl.load_workbook(QA/'originals'/path.name)
            for row in range(6,122):
                if sheet.cell(row,26).value=='Not reviewed':
                    heights[row]=backup[sheetname].row_dimensions[row].height or 18
            backup.close()
            edits=[{'sheet':sheetname,'address':f'A{sheet.max_row}','text':sheet.cell(sheet.max_row,1).value,'height':84}]
            previews={'S6_final': 'V5:AA11'}
        blanks={s.title:[c.coordinate for row in s for c in row if c.value is None and c.has_style
                        and c.__class__.__name__!='MergedCell'] for s in original}
        output=QA/path.name
        artifact_operation({'action':'append_review','input':str(path),'output':str(output),
            'sheet':sheetname,'columns':sheet.max_column,'addedColumns':[],'values':[],
            'widths':[],'formats':[],'notes':edits,'rowHeights':heights,'blankCells':blanks,
            'previews':previews,'preview_dir':str(QA/'after')})
        revised=openpyxl.load_workbook(output)
        expected={(e['sheet'],e['address']):e['text'] for e in edits}
        for s in original:
            for row in s:
                for c in row:
                    assert revised[s.title][c.coordinate].value==expected.get((s.title,c.coordinate),c.value),(s.title,c.coordinate)
        revised.close();original.close()
        shutil.copy2(output,path)
        print('Verified notes-only changes:',path.name)


if __name__=='__main__':
    main()
