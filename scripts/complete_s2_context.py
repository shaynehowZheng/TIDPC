"""Apply the source-grounded 2026-09-13 review without changing benchmark cells."""
import json
import math
import shutil
from pathlib import Path
from io import BytesIO
from openpyxl import load_workbook
from supplementary_tables import artifact_operation

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / 'results/figures/fig2/Supplementary_Tables_S1_S9_revised.xlsx'
QA = ROOT / 'artifacts/s2_context_completion'
QA.mkdir(parents=True, exist_ok=True)
review_path = ROOT / 'paper/compound_context_review.json'
old = json.loads(review_path.read_text(encoding='utf-8'))
extension = json.loads((ROOT / 'paper/compound_context_extension_20260913.json').read_text(encoding='utf-8'))
assert old['columns'] == extension['columns']
new = {r[0]: dict(zip(extension['columns'], r)) for r in extension['records']}
assert len(new) == 48
backup = QA / 'before_S1_S9.xlsx'
if not backup.exists():
    shutil.copyfile(SOURCE, backup)
before = load_workbook(BytesIO(backup.read_bytes()))
sheet = before['S2_Compounds']
fields = ['Compound_Type', 'Reported_Indications', 'Context_Reference', 'Context_Review_Status']
patches, expected = [], {}
for row in range(6, 122):
    name = sheet.cell(row, 2).value
    if name not in new:
        continue
    values = [new[name][f] for f in fields]
    height = max(sheet.row_dimensions[row].height or 18,
                 18 * max(math.ceil(len(v) / max(12, sheet.column_dimensions[chr(75+j)].width-5)) for j, v in enumerate(values)))
    patches.append(dict(sheet=sheet.title, range=f'K{row}:N{row}', values=[values], height=height))
    for col, value in enumerate(values, 11):
        expected[(sheet.title, row, col)] = value
notes = [
    'Context information was retrospectively reviewed for all 71 distinct compounds (116 dataset-compound records). The initial 23-compound review was completed on 2026-09-12 and the remaining 48 compounds on 2026-09-13. Sources document representative regulatory, clinical or preclinical uses; they do not establish the original rationale for the assigned disease inputs.',
    'Reported Indications distinguishes approved indications from clinical and preclinical research uses. Categories describe the cited evidence, not an exhaustive worldwide regulatory audit. Clinical-stage denotes documented human investigation, not necessarily active development or proven benefit. Context Review Status retains assigned-context and active-moiety limitations; absence of direct support is not evidence that no relevant study exists.'
]
note_patches = []
for row, value in zip((126,127),notes):
    note_patches.append(dict(sheet=sheet.title,address=f'A{row}',text=value))
    expected[(sheet.title,row,1)] = value
blanks = {s.title: [c.coordinate for cells in s for c in cells if c.value is None] for s in before}
output = QA / 'completed_S1_S9.xlsx'
artifact_operation(dict(action='patch_context',input=str(backup),output=str(output),
    blankCells=blanks, patches=patches, notes=note_patches, preview_dir=str(QA / 'preview'),
    previews=[dict(sheet=sheet.title,range='K5:N10',name='context_top'),
              dict(sheet=sheet.title,range='K112:N116',name='context_bottom')]))
after = load_workbook(BytesIO(output.read_bytes()))
assert before.sheetnames == after.sheetnames
checked = 0
for a in before:
    b = after[a.title]
    assert set(map(str,a.merged_cells.ranges)) == set(map(str,b.merged_cells.ranges))
    for cells in a:
        for cell in cells:
            key = (a.title,cell.row,cell.column)
            actual = b.cell(cell.row,cell.column)
            assert actual.value == expected.get(key,cell.value), (key,cell.value,actual.value)
            assert actual.number_format == cell.number_format, key
            checked += 1
for row in range(6,122):
    assert all(after[sheet.title].cell(row,c).value not in (None,'','Not reviewed') for c in range(11,15))
merged = {r[0]:r for r in old['records']}
for record in extension['records']:
    if record[0] in merged:
        assert merged[record[0]] == record
    merged[record[0]] = record
assert len(merged) == 71
dates = old.get('review_dates',{r[0]:old['review_date'] for r in old['records']})
dates.update({name:extension['review_date'] for name in new})
old.update(review_date=extension['review_date'],review_dates=dates,
    scope='All 71 distinct compounds in Supplementary Table S2, covering 116 dataset-compound records.',
    records=sorted(merged.values(),key=lambda r:r[0].casefold()))
shutil.copyfile(output,SOURCE)
review_path.write_text(json.dumps(old,indent=2,ensure_ascii=False)+'\n',encoding='utf-8')
report = dict(distinct_compounds=71,new_compounds=48,updated_rows=len(patches),
              verified_cells=checked,changed_cells=len(expected),output=str(SOURCE))
(QA / 'verification.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
print(json.dumps(report,indent=2))
