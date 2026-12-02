// Spreadsheet authoring for the Python figure exporters, run in a temporary workspace.
import fs from 'node:fs/promises';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const spec = JSON.parse(await fs.readFile(process.argv[2], 'utf8'));
const work = path.dirname(fileURLToPath(import.meta.url));
await fs.symlink(spec.modules, path.join(work, 'node_modules'), 'junction');
const { Workbook, SpreadsheetFile, FileBlob } = await import('@oai/artifact-tool');

function columnName(index) {
  let name = '';
  for (let n = index + 1; n; n = Math.floor((n - 1) / 26)) {
    name = String.fromCharCode(65 + (n - 1) % 26) + name;
  }
  return name;
}

async function preview(workbook, name, rows, columns, directory, range) {
  await fs.mkdir(directory, { recursive: true });
  const blob = await workbook.render({
    sheetName: name, range: range ?? `A1:${columnName(columns - 1)}${Math.min(rows, 12)}`,
    scale: 1, format: 'png',
  });
  await fs.writeFile(path.join(directory, `${name}.png`),
    new Uint8Array(await blob.arrayBuffer()));
}

if (spec.action === 'inspect') {
  for (const item of spec.inputs) {
    const workbook = await SpreadsheetFile.importXlsx(await FileBlob.load(item.path));
    for (const sheet of item.sheets) {
      await preview(workbook, sheet.name, sheet.rows, sheet.columns, item.preview_dir, sheet.range);
    }
  }
} else if (spec.action === 'patch_notes' || spec.action === 'patch_context') {
  const workbook = await SpreadsheetFile.importXlsx(await FileBlob.load(spec.input));
  for (const [name, addresses] of Object.entries(spec.blankCells ?? {})) {
    for (const address of addresses) workbook.worksheets.getItem(name).getRange(address).clear({applyTo:'contents'});
  }
  for (const note of spec.notes) {
    workbook.worksheets.getItem(note.sheet).getRange(note.address).values = [[note.text]];
  }
  for (const patch of spec.patches ?? []) {
    const sheet = workbook.worksheets.getItem(patch.sheet);
    const range = sheet.getRange(patch.range);
    range.values = patch.values;
    range.format.wrapText = true;
    if (patch.height) range.format.rowHeight = patch.height;
  }
  workbook.recalculate();
  await fs.mkdir(spec.preview_dir, {recursive:true});
  for (const item of spec.previews) {
    const blob = await workbook.render({sheetName:item.sheet,range:item.range,scale:1,format:'png'});
    await fs.writeFile(path.join(spec.preview_dir,`${item.name}.png`),new Uint8Array(await blob.arrayBuffer()));
  }
  await (await SpreadsheetFile.exportXlsx(workbook)).save(spec.output);
} else if (spec.action === 'append_review') {
  const workbook = await SpreadsheetFile.importXlsx(await FileBlob.load(spec.input));
  for (const [name, addresses] of Object.entries(spec.blankCells ?? {})) {
    for (const address of addresses) workbook.worksheets.getItem(name).getRange(address).clear({applyTo: 'contents'});
  }
  const sheet = workbook.worksheets.getItem(spec.sheet);
  const lastRow = 5 + spec.values.length;
  if (spec.clearRange) sheet.getRange(spec.clearRange).clear({applyTo:'all'});
  for (let j = 0; j < spec.addedColumns.length; j++) {
    const col = columnName(spec.columns + j);
    const target = sheet.getRange(`${col}5:${col}${lastRow}`);
    target.copyFrom(sheet.getRange(`${columnName(spec.columns-1)}5:${columnName(spec.columns-1)}${lastRow}`), 'all');
    target.values = [[spec.addedColumns[j]], ...spec.values.map(row => [row[j]])];
    target.format.columnWidth = spec.widths[j];
    target.format.wrapText = true;
    target.format.verticalAlignment = 'center';
    target.setNumberFormat(spec.formats[j]);
    if (spec.styleAddedHeaders) {
      const header = sheet.getRange(`${col}5`);
      header.format.font.bold = true;
      header.format.horizontalAlignment = 'center';
    }
  }
  if (spec.rowHeight) sheet.getRange(`A6:${columnName(spec.columns+spec.addedColumns.length-1)}${lastRow}`).format.rowHeight = spec.rowHeight;
  sheet.getRange(`A5:${columnName(spec.columns+spec.addedColumns.length-1)}5`).format.rowHeight = 54;
  for (const note of spec.notes ?? []) {
    const target = workbook.worksheets.getItem(note.sheet ?? spec.sheet).getRange(note.address);
    target.values = [[note.text]];
    if (note.height) target.format.rowHeight = note.height;
  }
  for (const [row, height] of Object.entries(spec.rowHeights ?? {})) sheet.getRange(`A${row}`).format.rowHeight = height;
  workbook.recalculate();
  console.log((await workbook.inspect({kind:'match',searchTerm:'#REF!|#DIV/0!|#VALUE!|#NAME\\?',options:{useRegex:true,maxResults:5},maxChars:1000})).ndjson);
  await fs.mkdir(spec.preview_dir, {recursive:true});
  for (const [label, range] of Object.entries(spec.previews)) {
    const blob = await workbook.render({sheetName: spec.sheet, range, scale: 1, format:'png'});
    await fs.writeFile(path.join(spec.preview_dir,`${label}.png`),new Uint8Array(await blob.arrayBuffer()));
  }
  await (await SpreadsheetFile.exportXlsx(workbook)).save(spec.output);
} else if (spec.action === 'append_context') {
  const workbook = await SpreadsheetFile.importXlsx(await FileBlob.load(spec.input));
  // Preserve empty source cells that the importer materialises as empty strings.
  for (const [name, addresses] of Object.entries(spec.blankCells ?? {})) {
    const originalSheet = workbook.worksheets.getItem(name);
    for (const address of addresses) {
      originalSheet.getRange(address).clear({applyTo: 'contents'});
    }
  }
  const sheet = workbook.worksheets.getItem(spec.sheet);
  const previous = columnName(spec.columns - 1);
  const added = columnName(spec.columns);
  const finalDataRow = 5 + spec.values.length;
  const target = sheet.getRange(`${added}5:${added}${finalDataRow}`);
  target.copyFrom(sheet.getRange(`${previous}5:${previous}${finalDataRow}`), 'all');
  target.values = [['Assigned_disease_context'], ...spec.values.map(value => [value])];
  target.setNumberFormat('@');
  target.format.columnWidth = 58;
  target.format.wrapText = true;
  target.format.verticalAlignment = 'center';
  for (const row of spec.mergedRows) {
    sheet.unmergeCells(`A${row}:${previous}${row}`);
    sheet.mergeCells(`A${row}:${added}${row}`);
  }
  sheet.getRange('A1').values = [[spec.title]];
  sheet.getRange('A2').values = [[spec.description]];
  const noteRow = spec.noteRow;
  sheet.getRange(`A${noteRow}:${added}${noteRow}`).merge();
  sheet.getRange(`A${noteRow}`).values = [[spec.note]];
  sheet.getRange(`A${noteRow}`).format = {
    font: {name: 'Calibri', size: 11}, wrapText: true, rowHeight: 42,
    verticalAlignment: 'center',
  };
  workbook.recalculate();
  await fs.mkdir(spec.preview_dir, {recursive: true});
  for (const [label, range] of [
    ['header', `A1:${added}9`],
    ['context', `${added}5:${added}${Math.min(finalDataRow, 18)}`],
    ['notes', `A${noteRow - 1}:${added}${noteRow}`],
  ]) {
    const blob = await workbook.render({sheetName: spec.sheet, range, scale: 1, format: 'png'});
    await fs.writeFile(path.join(spec.preview_dir, `${spec.sheet}_${label}.png`),
      new Uint8Array(await blob.arrayBuffer()));
  }
  const output = await SpreadsheetFile.exportXlsx(workbook);
  await fs.mkdir(path.dirname(spec.output), {recursive: true});
  await output.save(spec.output);
} else if (spec.action === 'export' || spec.action === 'replace_tables') {
  const workbook = spec.action === 'replace_tables'
    ? await SpreadsheetFile.importXlsx(await FileBlob.load(spec.input)) : Workbook.create();
  for (const [name, addresses] of Object.entries(spec.blankCells ?? {})) {
    for (const address of addresses) workbook.worksheets.getItem(name).getRange(address).clear({applyTo:'contents'});
  }
  for (const table of spec.sheets) {
    const sheet = spec.action === 'replace_tables' ? workbook.worksheets.getItem(table.name) : workbook.worksheets.add(table.name);
    for (const range of table.oldMerges ?? []) sheet.unmergeCells(range);
    if (table.clearRange) sheet.getRange(table.clearRange).clear({applyTo:'all'});
    const count = table.columns.length;
    const last = columnName(count - 1);
    const headerRow = table.headerRow ?? (table.flat ? 1 : 5);
    const lastRow = headerRow + table.values.length;
    const used = sheet.getRange(`A1:${last}${Math.max(lastRow, headerRow)}`);
    used.format.font.name = table.publicLayout ? 'Arial' : 'Calibri';
    used.format.font.size = table.publicLayout ? 10 : 11;
    used.format.rowHeight = 18;
    if (table.publicLayout) used.format.verticalAlignment = 'center';
    sheet.getRange(`A${headerRow}:${last}${lastRow}`).values = [table.columns, ...table.values];
    const header = sheet.getRange(`A${headerRow}:${last}${headerRow}`);
    header.format.font.bold = true;
    header.format.wrapText = true;
    header.format.rowHeight = 42;
    header.format.verticalAlignment = 'center';
    if (table.publicLayout) {
      header.format.fill = '#E6F2EE';
      header.format.font.color = '#24484B';
      header.format.horizontalAlignment = 'center';
    }
    if (table.flat) {
      header.format.fill = '#315A6B';
      header.format.font.color = '#FFFFFF';
    } else {
      sheet.getRange(`A1:${last}1`).merge();
      sheet.getRange('A1').values = [[table.title]];
      sheet.getRange('A1').format.font = { bold: true, size: 12 };
      sheet.getRange(`A2:${last}2`).merge();
      sheet.getRange('A2').values = [[table.description]];
      sheet.getRange('A2').format.wrapText = true;
      sheet.getRange('A2').format.verticalAlignment = 'top';
      sheet.getRange('A2').format.rowHeight = 46;
    }
    const widths = [];
    for (let c = 0; c < count; c++) {
      const column = columnName(c);
      const lengths = [table.columns[c], ...table.values.slice(0, 60).map(row => row[c])]
        .map(value => String(value ?? '').length);
      const width = table.widths?.[c] ?? Math.min(Math.max(Math.max(...lengths) + 3, 11), table.flat ? 34 : 42);
      widths.push(width);
      sheet.getRange(`${column}1:${column}${lastRow}`).format.columnWidth = width;
      if (table.formats?.[c] && table.values.length) {
        sheet.getRange(`${column}${headerRow+1}:${column}${lastRow}`).setNumberFormat(table.formats[c]);
      }
      if (/PDB_ID|^Gene$|^Drug_ID$|^Task_ID$/.test(table.columns[c]) && table.values.length) {
        sheet.getRange(`${column}${headerRow + 1}:${column}${lastRow}`).setNumberFormat('@');
      }
    }
    // Wrap only long source text; leave short records and numeric cells unchanged.
    for (let r = 0; r < table.values.length; r++) {
      let lines = 1;
      for (let c = 0; c < count; c++) {
        const value = table.values[r][c];
        if (typeof value === 'string' && value.length > widths[c] - 3) {
          const cell = sheet.getRange(`${columnName(c)}${headerRow + 1 + r}`);
          cell.format.wrapText = true;
          cell.format.verticalAlignment = 'center';
          lines = Math.max(lines, Math.ceil(value.length / (widths[c] - 5)));
        }
      }
      if (lines > 1) {
        sheet.getRange(`A${headerRow + 1 + r}:${last}${headerRow + 1 + r}`)
          .format.rowHeight = 18 * lines;
      }
    }
    for (const [i, note] of table.notes.entries()) {
      const row = lastRow + 2 + i;
      sheet.getRange(`A${row}:${last}${row}`).merge();
      sheet.getRange(`A${row}`).values = [[note]];
      sheet.getRange(`A${row}`).format.wrapText = true;
      const totalWidth = widths.reduce((a,b)=>a+b,0);
      sheet.getRange(`A${row}`).format.rowHeight = table.publicLayout ? Math.max(30, 15*Math.ceil(note.length/(totalWidth*.8))) : 30;
    }
    for (const block of table.blocks ?? []) {
      const endCol = columnName(block.columns.length - 1);
      const endRow = block.row + block.values.length;
      sheet.getRange(`A${block.row}:${endCol}${endRow}`).values = [block.columns,...block.values];
      const bh = sheet.getRange(`A${block.row}:${endCol}${block.row}`);
      bh.format = {fill:'#E6F2EE',font:{name:'Arial',size:10,bold:true,color:'#24484B'},wrapText:true,rowHeight:42,horizontalAlignment:'center',verticalAlignment:'center'};
      sheet.getRange(`A${block.row+1}:${endCol}${endRow}`).format.rowHeight = 30;
      sheet.getRange(`A${block.row+1}:${endCol}${endRow}`).format.wrapText = true;
      for (let c=0;c<block.columns.length;c++) {
        if (block.formats?.[c]) sheet.getRange(`${columnName(c)}${block.row+1}:${columnName(c)}${endRow}`).setNumberFormat(block.formats[c]);
      }
      if (block.title) {
        sheet.getRange(`A${block.row-1}:${last}${block.row-1}`).merge();
        sheet.getRange(`A${block.row-1}`).values = [[block.title]];
        sheet.getRange(`A${block.row-1}`).format.font.bold = true;
      }
    }
    for (const [row, height] of Object.entries(table.rowHeights ?? {})) sheet.getRange(`A${row}`).format.rowHeight = height;
    sheet.freezePanes.freezeRows(headerRow);
    // Literal source data remain numeric/text values; no analyses are refitted here.
    workbook.recalculate();
    await preview(workbook, table.name, lastRow, count, spec.preview_dir);
    console.log(`[Table] ${table.name}: ${table.values.length} rows x ${count} columns`);
  }
  const errors = await workbook.inspect({kind: 'match',
    searchTerm: '#REF!|#DIV/0!|#VALUE!|#NAME\\?|#N/A',
    options: {useRegex: true, maxResults: 20}, maxChars: 2000});
  console.log(errors.ndjson);
  await fs.mkdir(path.dirname(spec.output), {recursive: true});
  const output = await SpreadsheetFile.exportXlsx(workbook);
  await output.save(spec.output);
  const inspection = `${spec.output}.inspect.ndjson`;
  try {
    await fs.rename(inspection, path.join(spec.preview_dir, 'workbook.inspect.ndjson'));
  } catch (error) {
    if (error.code !== 'ENOENT') throw error;
  }
  console.log(`[Workbook] ${spec.output}`);
} else {
  throw new Error(`Unknown operation: ${spec.action}`);
}
