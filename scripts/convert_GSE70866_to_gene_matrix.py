#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Convert a GEO series_matrix expression table from probe IDs to Ensembl Gene IDs
(or Gene Symbols when Ensembl IDs are unavailable), and save a gene × sample TSV.

Designed for:
  - GSE70866-GPL14550_series_matrix*.txt
  - GSE70867_family*.soft

Important:
The supplied GSE70867 family SOFT contains GPL570, whereas the expression matrix
uses GPL14550. If GPL14550 is absent, this script downloads the official
GPL14550 SOFT annotation from NCBI GEO automatically.

Output format:
sample    GSM...    GSM...
ENSG...   value     value
or:
sample    GSM...    GSM...
GENE1     value     value
"""

from __future__ import annotations

import argparse
import csv
import gzip
import io
import re
import sys
import urllib.request
from pathlib import Path
from typing import Iterable

import pandas as pd


GEO_GPL_SOFT_URL = (
    "https://ftp.ncbi.nlm.nih.gov/geo/platforms/"
    "GPL14nnn/GPL14550/soft/GPL14550_family.soft.gz"
)


def clean_text(value: object) -> str:
    """Normalize GEO text fields."""
    if value is None or pd.isna(value):
        return ""
    return str(value).strip().strip('"').strip()


def read_series_matrix(path: Path) -> tuple[pd.DataFrame, str, dict[str, str]]:
    """
    Read the expression table from a GEO series_matrix file.

    Returns
    -------
    expression:
        DataFrame whose first column is probe_id and remaining columns are samples.
    platform_id:
        Platform ID inferred from !Sample_platform_id.
    """
    start_line = None
    end_line = None
    platform_ids: list[str] = []
    sample_ids: list[str] = []
    diagnosis_values: list[str] = []

    with path.open("r", encoding="utf-8", errors="replace") as handle:
        for line_number, line in enumerate(handle):
            if line.startswith("!Sample_platform_id"):
                fields = next(csv.reader([line], delimiter="\t", quotechar='"'))
                platform_ids.extend(clean_text(x) for x in fields[1:] if clean_text(x))

            elif line.startswith("!Sample_geo_accession"):
                fields = next(csv.reader([line], delimiter="\t", quotechar='"'))
                sample_ids = [clean_text(x) for x in fields[1:]]

            elif line.startswith("!Sample_characteristics_ch1"):
                fields = next(csv.reader([line], delimiter="\t", quotechar='"'))
                values = [clean_text(x) for x in fields[1:]]
                if values and all(v.lower().startswith("diagnosis:") for v in values):
                    diagnosis_values = [v.split(":", 1)[1].strip() for v in values]

            elif line.startswith("!series_matrix_table_begin"):
                start_line = line_number + 1

            elif line.startswith("!series_matrix_table_end"):
                end_line = line_number
                break

    if start_line is None:
        raise ValueError(
            f"{path} 中没有找到 !series_matrix_table_begin，"
            "它可能不是标准 GEO series_matrix 文件。"
        )

    unique_platforms = sorted(set(platform_ids))
    if not unique_platforms:
        raise ValueError("无法从 series_matrix 中识别平台编号。")
    if len(unique_platforms) != 1:
        raise ValueError(
            "该文件包含多个平台，建议按平台拆分后分别处理："
            + ", ".join(unique_platforms)
        )

    nrows = None if end_line is None else end_line - start_line

    expression = pd.read_csv(
        path,
        sep="\t",
        skiprows=start_line,
        nrows=nrows,
        quotechar='"',
        low_memory=False,
    )

    expression.columns = [clean_text(c) for c in expression.columns]

    if "ID_REF" not in expression.columns:
        raise ValueError(
            f"表达矩阵中没有 ID_REF 列。检测到的前几个列名："
            f"{expression.columns[:5].tolist()}"
        )

    expression = expression.rename(columns={"ID_REF": "probe_id"})
    expression["probe_id"] = expression["probe_id"].map(clean_text)

    sample_columns = [c for c in expression.columns if c != "probe_id"]
    expression[sample_columns] = expression[sample_columns].apply(
        pd.to_numeric, errors="coerce"
    )

    if not sample_ids:
        sample_ids = sample_columns
    if not diagnosis_values or len(diagnosis_values) != len(sample_ids):
        raise ValueError("无法从 series_matrix 中完整读取 diagnosis 信息。")
    diagnosis_by_sample = dict(zip(sample_ids, diagnosis_values))
    return expression, unique_platforms[0], diagnosis_by_sample


def iter_soft_lines(path: Path) -> Iterable[str]:
    """Read plain-text or gzip-compressed SOFT files."""
    if path.suffix.lower() == ".gz":
        with gzip.open(path, "rt", encoding="utf-8", errors="replace") as handle:
            yield from handle
    else:
        with path.open("r", encoding="utf-8", errors="replace") as handle:
            yield from handle


def extract_platform_table(soft_path: Path, target_platform: str) -> pd.DataFrame | None:
    """
    Extract a specific GEO platform table from a family or standalone SOFT file.
    """
    in_target_platform = False
    in_table = False
    rows: list[str] = []

    for line in iter_soft_lines(soft_path):
        stripped = line.rstrip("\r\n")

        if stripped.startswith("^PLATFORM"):
            current = clean_text(stripped.split("=", 1)[1])
            in_target_platform = current == target_platform
            in_table = False
            rows = []
            continue

        if in_target_platform and stripped.startswith("!platform_table_begin"):
            in_table = True
            continue

        if in_target_platform and stripped.startswith("!platform_table_end"):
            if not rows:
                return None
            return pd.read_csv(
                io.StringIO("\n".join(rows)),
                sep="\t",
                dtype=str,
                low_memory=False,
            )

        if in_target_platform and in_table:
            rows.append(stripped)

    return None


def download_platform_soft(platform_id: str, output_path: Path) -> Path:
    """Download the official GEO platform SOFT annotation."""
    if platform_id != "GPL14550":
        prefix = re.sub(r"\d{3}$", "nnn", platform_id)
        url = (
            f"https://ftp.ncbi.nlm.nih.gov/geo/platforms/"
            f"{prefix}/{platform_id}/soft/{platform_id}_family.soft.gz"
        )
    else:
        url = GEO_GPL_SOFT_URL

    print(f"[INFO] 正在从 GEO 下载 {platform_id} 平台注释：\n       {url}")
    try:
        urllib.request.urlretrieve(url, output_path)
    except Exception as exc:
        raise RuntimeError(
            f"无法下载 {platform_id} 注释。\n"
            f"请手动下载：{url}\n"
            f"并通过 --platform-soft 指定文件路径。\n"
            f"原始错误：{exc}"
        ) from exc

    return output_path


def normalized_column_name(name: str) -> str:
    return re.sub(r"[^A-Z0-9]", "", clean_text(name).upper())


def find_column(columns: Iterable[str], candidates: Iterable[str]) -> str | None:
    """
    Match annotation columns despite differences in spaces, underscores and case.
    """
    normalized = {normalized_column_name(c): c for c in columns}
    for candidate in candidates:
        key = normalized_column_name(candidate)
        if key in normalized:
            return normalized[key]
    return None


def choose_annotation_columns(platform: pd.DataFrame) -> tuple[str, str | None, str | None]:
    """Identify probe, Ensembl and Gene Symbol columns."""
    probe_col = find_column(
        platform.columns,
        ["ID", "ID_REF", "PROBE_ID", "PROBEID", "NAME"],
    )

    ensembl_col = find_column(
        platform.columns,
        [
            "ENSEMBL_GENE_ID",
            "ENSEMBL GENE ID",
            "ENSEMBL_ID",
            "ENSEMBL ID",
            "ENSEMBL",
        ],
    )

    symbol_col = find_column(
        platform.columns,
        [
            "GENE_SYMBOL",
            "GENE SYMBOL",
            "GENESYMBOL",
            "SYMBOL",
        ],
    )

    if probe_col is None:
        raise ValueError(
            "无法识别平台注释中的探针 ID 列。\n"
            f"平台列名为：{platform.columns.tolist()}"
        )

    if ensembl_col is None and symbol_col is None:
        raise ValueError(
            "平台注释中既没有识别到 Ensembl Gene ID，也没有识别到 Gene Symbol。\n"
            f"平台列名为：{platform.columns.tolist()}"
        )

    return probe_col, ensembl_col, symbol_col


def split_annotation_values(value: object) -> list[str]:
    """
    Split GEO annotation cells that contain multiple identifiers.
    """
    text = clean_text(value)
    if not text or text.lower() in {"na", "n/a", "null", "---"}:
        return []

    values = re.split(r"\s*(?:///|;|\||,)\s*", text)
    return [v.strip() for v in values if v.strip()]


def normalize_ensembl(value: str, keep_version: bool) -> str | None:
    """
    Return a valid human Ensembl Gene ID.

    Accepts ENSG00000123456 and ENSG00000123456.3.
    """
    match = re.search(r"(ENSG\d{11})(?:\.(\d+))?", value)
    if not match:
        return None

    base, version = match.group(1), match.group(2)
    if keep_version and version:
        return f"{base}.{version}"
    return base


def build_probe_annotation(
    platform: pd.DataFrame,
    keep_ensembl_version: bool,
) -> tuple[pd.DataFrame, str]:
    """
    Build a two-column table: probe_id, gene_id.

    Ensembl is preferred. If no usable Ensembl IDs are present, Gene Symbol is used.
    """
    probe_col, ensembl_col, symbol_col = choose_annotation_columns(platform)

    base = pd.DataFrame({
        "probe_id": platform[probe_col].map(clean_text),
    })

    # Prefer Ensembl only when the column contains at least one valid ENSG.
    if ensembl_col is not None:
        records: list[tuple[str, str]] = []

        for probe, raw_value in zip(base["probe_id"], platform[ensembl_col]):
            for item in split_annotation_values(raw_value):
                ensembl = normalize_ensembl(item, keep_ensembl_version)
                if ensembl:
                    records.append((probe, ensembl))

        if records:
            annotation = pd.DataFrame(records, columns=["probe_id", "gene_id"])
            annotation = annotation.drop_duplicates()
            return annotation, "Ensembl Gene ID"

    if symbol_col is None:
        raise ValueError(
            "Ensembl 列没有可用 ENSG，且平台注释中没有 Gene Symbol 列。"
        )

    records = []
    for probe, raw_value in zip(base["probe_id"], platform[symbol_col]):
        for symbol in split_annotation_values(raw_value):
            symbol = symbol.strip()
            if symbol and symbol not in {"---", "NA", "N/A"}:
                records.append((probe, symbol))

    if not records:
        raise ValueError("平台注释的 Gene Symbol 列中没有可用基因符号。")

    annotation = pd.DataFrame(records, columns=["probe_id", "gene_id"])
    annotation = annotation.drop_duplicates()
    return annotation, "Gene Symbol"


def aggregate_expression(
    expression: pd.DataFrame,
    annotation: pd.DataFrame,
    method: str,
) -> tuple[pd.DataFrame, dict[str, int]]:
    """Merge probes with genes and collapse multiple probes per gene."""
    merged = expression.merge(annotation, on="probe_id", how="inner")

    sample_columns = [c for c in expression.columns if c != "probe_id"]

    if merged.empty:
        raise ValueError(
            "表达矩阵的探针 ID 与平台注释完全没有匹配。\n"
            "请确认 series_matrix 与平台注释属于同一个 GPL。"
        )

    grouped = merged.groupby("gene_id", sort=True)[sample_columns]

    if method == "mean":
        gene_expression = grouped.mean()
    elif method == "median":
        gene_expression = grouped.median()
    elif method == "max_mean_probe":
        # For each gene, retain the probe having the largest mean expression.
        merged = merged.copy()
        merged["_probe_mean"] = merged[sample_columns].mean(axis=1, skipna=True)
        selected_rows = (
            merged.sort_values("_probe_mean", ascending=False)
            .drop_duplicates("gene_id", keep="first")
        )
        gene_expression = selected_rows.set_index("gene_id")[sample_columns]
        gene_expression = gene_expression.sort_index()
    else:
        raise ValueError(f"不支持的聚合方法：{method}")

    stats = {
        "matrix_probes": expression["probe_id"].nunique(),
        "annotated_probes": merged["probe_id"].nunique(),
        "output_genes": gene_expression.index.nunique(),
    }

    return gene_expression, stats


def save_output(gene_expression: pd.DataFrame, output_path: Path) -> None:
    """
    Save exactly in the requested orientation:

    sample    sample1    sample2 ...
    gene_id   value      value   ...
    """
    output_path.parent.mkdir(parents=True, exist_ok=True)

    result = gene_expression.copy()
    result.index.name = "sample"
    result.to_csv(
        output_path,
        sep="\t",
        na_rep="NA",
        float_format="%.6g",
    )


def main() -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Convert a GEO probe-level series_matrix to an Ensembl/Gene-Symbol "
            "gene × sample expression matrix."
        )
    )
    parser.add_argument(
        "--matrix",
        required=True,
        type=Path,
        help="GEO series_matrix TXT file.",
    )
    parser.add_argument(
        "--family-soft",
        required=True,
        type=Path,
        help="Uploaded family SOFT file; checked first for the matching GPL.",
    )
    parser.add_argument(
        "--platform-soft",
        type=Path,
        default=None,
        help=(
            "Optional matching platform SOFT file. When omitted and the family "
            "SOFT lacks the target GPL, the script downloads it from GEO."
        ),
    )
    parser.add_argument("--healthy-output", type=Path, default=Path("GSE70866_healthy_gene_expression.tsv"))
    parser.add_argument("--patient-output", type=Path, default=Path("GSE70866_IPF_gene_expression.tsv"))
    parser.add_argument(
        "--aggregation",
        choices=["mean", "median", "max_mean_probe"],
        default="mean",
        help="How to collapse multiple probes mapped to the same gene.",
    )
    parser.add_argument(
        "--keep-ensembl-version",
        action="store_true",
        help=(
            "Keep Ensembl version suffixes when present. Note that most array "
            "platform annotations do not contain version suffixes."
        ),
    )
    args = parser.parse_args()

    for path in [args.matrix, args.family_soft]:
        if not path.exists():
            raise FileNotFoundError(f"输入文件不存在：{path}")

    expression, platform_id, diagnosis_by_sample = read_series_matrix(args.matrix)
    print(
        f"[INFO] 表达矩阵：{expression.shape[0]:,} 个探针，"
        f"{expression.shape[1] - 1:,} 个样本"
    )
    print(f"[INFO] 表达矩阵平台：{platform_id}")

    platform = extract_platform_table(args.family_soft, platform_id)

    if platform is not None:
        print(f"[INFO] 已从 family SOFT 中找到 {platform_id} 注释。")
    else:
        print(
            f"[INFO] family SOFT 中没有 {platform_id}；"
            "将使用匹配的平台 SOFT。"
        )

        if args.platform_soft is not None:
            if not args.platform_soft.exists():
                raise FileNotFoundError(
                    f"--platform-soft 指定的文件不存在：{args.platform_soft}"
                )
            platform_soft = args.platform_soft
        else:
            platform_soft = args.healthy_output.parent / f"{platform_id}_family.soft.gz"
            if not platform_soft.exists():
                download_platform_soft(platform_id, platform_soft)
            else:
                print(f"[INFO] 使用已下载的平台注释：{platform_soft}")

        platform = extract_platform_table(platform_soft, platform_id)

        if platform is None:
            raise ValueError(
                f"在 {platform_soft} 中仍然没有找到 {platform_id} 平台表。"
            )

    annotation, identifier_type = build_probe_annotation(
        platform,
        keep_ensembl_version=args.keep_ensembl_version,
    )
    print(f"[INFO] 输出行标识类型：{identifier_type}")
    print(
        f"[INFO] 平台注释中得到 {annotation['probe_id'].nunique():,} 个探针、"
        f"{annotation['gene_id'].nunique():,} 个基因标识"
    )

    gene_expression, stats = aggregate_expression(
        expression,
        annotation,
        method=args.aggregation,
    )

    healthy_samples = [c for c in gene_expression.columns if diagnosis_by_sample.get(c, "").strip().lower() == "healthy donor"]
    patient_samples = [c for c in gene_expression.columns if diagnosis_by_sample.get(c, "").strip().lower() == "ipf"]
    if not healthy_samples:
        raise ValueError("没有识别到 healthy donor 样本。")
    if not patient_samples:
        raise ValueError("没有识别到 IPF 样本。")
    save_output(gene_expression[healthy_samples], args.healthy_output)
    save_output(gene_expression[patient_samples], args.patient_output)

    print(f"[INFO] 表达矩阵探针数：{stats['matrix_probes']:,}")
    print(f"[INFO] 成功注释探针数：{stats['annotated_probes']:,}")
    print(f"[INFO] 输出基因数：{stats['output_genes']:,}")
    print(f"[INFO] 正常人样本数：{len(healthy_samples):,}")
    print(f"[INFO] IPF 病人样本数：{len(patient_samples):,}")
    print(f"[DONE] 正常人文件：{args.healthy_output.resolve()}")
    print(f"[DONE] 病人文件：{args.patient_output.resolve()}")

    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as exc:
        print(f"[ERROR] {exc}", file=sys.stderr)
        raise SystemExit(1)
