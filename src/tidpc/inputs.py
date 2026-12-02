"""Bounded file parsing and explicit upload column/scale mapping."""
from dataclasses import asdict, dataclass
from pathlib import Path
import csv
import io
import re
import zipfile
import numpy as np
import pandas as pd
from .core import AnalysisError, validate_measurements

MAX_BYTES = 50 * 1024 * 1024
MAX_ROWS = 100000
MAX_COLUMNS = 300


@dataclass(frozen=True)
class ParseOptions:
    sheet: str | int = 0
    header: int = 0
    delimiter: str = 'auto'
    encoding: str = 'utf-8-sig'


@dataclass(frozen=True)
class ColumnMapping:
    gene: str
    log2fc: str
    pvalue: str
    fdr: str
    p_scale: str = 'auto'
    fdr_scale: str = 'auto'
    fc_scale: str = 'log2'


def parse_table(path, options=None):
    options = options or ParseOptions()
    path = Path(path)
    if not 0 <= options.header <= 100:
        raise AnalysisError('header', 'Header row must be between 1 and 101.')
    if path.stat().st_size > MAX_BYTES:
        raise AnalysisError('file_size', 'Maximum upload size is 50 MB.')
    suffix = path.suffix.lower()
    if suffix == '.xlsx':
        with zipfile.ZipFile(path) as archive:
            if sum(x.file_size for x in archive.infolist()) > 200 * 1024 * 1024:
                raise AnalysisError('expanded_size', 'Expanded workbook exceeds 200 MB.')
        from openpyxl import load_workbook
        workbook = load_workbook(path, read_only=True, data_only=True)
        try:
            sheets = workbook.sheetnames
            sheet = workbook[sheets[options.sheet]] if isinstance(options.sheet, int) else workbook[options.sheet]
            if sheet.max_column and sheet.max_column > MAX_COLUMNS:
                raise AnalysisError('columns', 'Maximum column count is 300.')
            values = sheet.iter_rows(min_row=options.header + 1, values_only=True)
            header = list(next(values, []))
            rows = []
            source_rows = []
            for number, row in enumerate(values, options.header + 2):
                rows.append(row)
                source_rows.append(number)
                if len(rows) > MAX_ROWS:
                    raise AnalysisError('rows', 'Maximum protein row count is 100,000.')
        finally:
            workbook.close()
    elif suffix in {'.csv', '.txt'}:
        if options.encoding not in {'utf-8-sig', 'utf-8', 'gb18030', 'utf-16'}:
            raise AnalysisError('encoding', 'Unsupported text encoding.')
        text = path.read_text(encoding=options.encoding)
        delimiter = options.delimiter
        if delimiter == 'auto':
            try:
                delimiter = csv.Sniffer().sniff('\n'.join(text.splitlines()[options.header:options.header+20]), delimiters=',\t;').delimiter
            except csv.Error:
                raise AnalysisError('delimiter', 'Could not identify the delimiter. Select comma, tab or semicolon.')
        if delimiter not in {',', '\t', ';'}:
            raise AnalysisError('delimiter', 'Unsupported delimiter.')
        reader = csv.reader(io.StringIO(text), delimiter=delimiter)
        for _ in range(options.header):
            next(reader, None)
        header = next(reader, [])
        rows = []
        source_rows = []
        previous_line = reader.line_num
        for row in reader:
            number = previous_line + 1
            previous_line = reader.line_num
            if not row:
                continue
            if len(row) != len(header):
                raise AnalysisError('row_width', f'Row {number} has a different number of columns from the header.')
            rows.append(row)
            source_rows.append(number)
            if len(rows) > MAX_ROWS:
                raise AnalysisError('rows', 'Maximum protein row count is 100,000.')
        sheets = []
    else:
        raise AnalysisError('extension', 'Use .xlsx, .csv or a delimited .txt file.')
    header = ['' if x is None else str(x).strip() for x in header]
    if not header or len(header) > MAX_COLUMNS or any(not x for x in header) or len(set(header)) != len(header):
        raise AnalysisError('header', 'Select a header row with unique, nonempty column names (up to 300).')
    frame = pd.DataFrame(rows, columns=header).dropna(how='all')
    frame.attrs['source_rows'] = [source_rows[i] for i in frame.index]
    if frame.empty:
        raise AnalysisError('empty_input', 'The selected table contains no protein rows.')
    return frame, {'sheets': sheets, 'rows': len(frame), 'columns': header, 'options': asdict(options)}


def detect_scale(values):
    values = pd.to_numeric(values, errors='coerce')
    if values.empty or not np.isfinite(values.to_numpy(float)).all() or (values < 0).any():
        raise AnalysisError('invalid_number', 'P and FDR columns must contain finite, nonnegative numbers.')
    return 'probability' if values.le(1).all() else 'neglog10'



def suggest_columns(columns):
    """Bounded file parsing and explicit upload column/scale mapping."""
    aliases = {
        'gene': ['genesymbol', 'gene', 'symbol', 'genename', '\u57fa\u56e0\u7b26\u53f7', '\u57fa\u56e0\u540d\u79f0', '\u57fa\u56e0'],
        'log2fc': ['log2fc', 'log2foldchange', 'logfc', 'fc', 'foldchange', '\u500d\u6570\u53d8\u5316', '\u6bd4\u503c'],
        'pvalue': ['pvalue', 'pval', 'p', 'log10p', 'neglog10p', 'log10pvalue'],
        'fdr': ['fdr', 'adjp', 'padj', 'adjustedpvalue', 'adjpvalue', 'qvalue', 'qval', 'log10adjp', 'log10fdr', 'neglog10fdr'],
    }
    normalized = {}
    for column in columns:
        normalized.setdefault(re.sub(r'[^a-z0-9\u4e00-\u9fff]', '', str(column).lower()), column)
    selected = {}
    for field, names in aliases.items():
        for name in names:
            if name in normalized and normalized[name] not in selected.values():
                selected[field] = normalized[name]
                break
    return selected


def detect_fc_scale(values):
    """Bounded file parsing and explicit upload column/scale mapping."""
    values = pd.to_numeric(values, errors='coerce')
    if values.empty or not np.isfinite(values.to_numpy(float)).all():
        raise AnalysisError('invalid_number', 'FC values must all be finite numbers.')
    return 'log2' if values.lt(0).any() else 'ratio'


def resolve_mapping(frame, mapping):
    values = asdict(mapping)
    for field, column in [('p_scale', mapping.pvalue), ('fdr_scale', mapping.fdr)]:
        if column not in frame:
            raise AnalysisError('mapping', 'Select existing P and FDR columns.')
        if values[field] == 'auto':
            values[field] = detect_scale(frame[column])
    if mapping.fc_scale == 'auto':
        if mapping.log2fc not in frame:
            raise AnalysisError('mapping', 'Select an existing FC column.')
        values['fc_scale'] = detect_fc_scale(frame[mapping.log2fc])
    return ColumnMapping(**values)


def duplicate_rows(frame, gene_column):
    if gene_column not in frame:
        return frame.iloc[:0].copy(), []
    genes = frame[gene_column].astype('string').str.strip().str.upper()
    mask = genes.notna() & genes.ne('') & genes.duplicated(keep=False)
    positions = np.flatnonzero(mask)
    numbers = frame.attrs.get('source_rows', list(range(2, len(frame)+2)))
    return frame.iloc[positions].copy(), [numbers[i] for i in positions]


def normalize_upload(frame, mapping, duplicate_policy=None, skip_missing_genes=False):
    selected = [mapping.gene, mapping.log2fc, mapping.pvalue, mapping.fdr]
    if len(set(selected)) != 4 or not set(selected) <= set(frame.columns):
        raise AnalysisError('mapping', 'Select four distinct existing columns.')
    mapping = resolve_mapping(frame, mapping)
    result = frame[selected].copy()
    result.columns = ['Gene Symbol', 'log2_FC', 'log10_p', 'log10_adjp']
    result['Gene Symbol'] = result['Gene Symbol'].astype('string').str.strip().str.upper()
    missing=result['Gene Symbol'].isna() | result['Gene Symbol'].eq('')
    if missing.any():
        numbers=frame.attrs.get('source_rows',list(range(2,len(frame)+2)))
        affected=[numbers[i] for i in np.flatnonzero(missing)]
        if not skip_missing_genes:
            raise AnalysisError('missing_gene', f'{len(affected)} rows have no Gene Symbol (file rows: {affected[:20]}). Select the exclusion option or correct the input.')
        result=result.loc[~missing].copy()
    numeric = ['log2_FC','log10_p','log10_adjp']
    result[numeric] = result[numeric].apply(pd.to_numeric, errors='coerce')
    if not np.isfinite(result[numeric].to_numpy(float)).all():
        raise AnalysisError('invalid_number', 'Every mapped measurement must be a finite number.')
    if mapping.fc_scale not in {'log2', 'ratio'}:
        raise AnalysisError('scale', 'Choose log2FC or raw ratio FC.')
    if mapping.fc_scale == 'ratio' and result['log2_FC'].le(0).any():
        raise AnalysisError('fc_ratio', 'Raw ratio FC must be greater than zero. If the data are already log-transformed, select log2FC.')
    # Validate original values before aggregation so a mean cannot hide invalid rows.
    for column, scale in [('log10_p', mapping.p_scale), ('log10_adjp', mapping.fdr_scale)]:
        values = result[column]
        if scale == 'probability':
            if ((values <= 0) | (values > 1)).any():
                raise AnalysisError('probability', 'Probabilities must be in (0, 1]. Zero cannot be logged; supply finite -log10 values for rounded zeros.')
        elif scale == 'neglog10':
            if (values < 0).any():
                raise AnalysisError('probability', '-log10 values must be nonnegative.')
        else:
            raise AnalysisError('scale', 'Choose automatic, probability or -log10.')
    if result['Gene Symbol'].duplicated().any():
        if duplicate_policy not in {'max', 'median', 'mean'}:
            raise AnalysisError('duplicate_gene', 'Review duplicate rows and choose Max, median or mean.')
        result = result.groupby('Gene Symbol', sort=False, dropna=False, as_index=False)[numeric].agg(duplicate_policy)
    for column, scale in [('log10_p', mapping.p_scale), ('log10_adjp', mapping.fdr_scale)]:
        if scale == 'probability':
            result[column] = -np.log10(result[column])
    if mapping.fc_scale == 'ratio':
        result['log2_FC'] = np.log2(result['log2_FC'])
    return validate_measurements(result)
