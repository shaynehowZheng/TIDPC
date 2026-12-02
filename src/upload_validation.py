from __future__ import annotations

from dataclasses import dataclass
from io import BytesIO
from pathlib import Path
from typing import Sequence

import pandas as pd

from user_workspace import safe_filename


MAX_UPLOAD_SIZE_BYTES = 50 * 1024 * 1024


class UploadValidationError(ValueError):
    """Raised when an uploaded file fails platform validation."""


@dataclass
class UploadValidationResult:
    filename: str
    safe_name: str
    size_bytes: int
    row_count: int
    gene_symbol_nonempty_count: int
    log2fc_numeric_ratio: float
    log10p_numeric_ratio: float | None
    dataframe: pd.DataFrame


def _file_bytes(uploaded_file) -> bytes:
    if hasattr(uploaded_file, "getvalue"):
        return uploaded_file.getvalue()
    if hasattr(uploaded_file, "read"):
        return uploaded_file.read()
    return bytes(uploaded_file)


def _validate_filename(filename: str) -> str:
    if not filename:
        raise UploadValidationError("Uploaded file must have a filename.")
    if "/" in filename or "\\" in filename or Path(filename).name != filename:
        raise UploadValidationError("Filename must not contain path separators or parent directories.")
    if Path(filename).suffix.lower() != ".csv":
        raise UploadValidationError("Only .csv files are allowed.")

    safe_name = safe_filename(filename)
    if not safe_name.lower().endswith(".csv"):
        safe_name = f"{safe_filename(Path(filename).stem)}.csv"
    return safe_name


def _nonempty_mask(series: pd.Series) -> pd.Series:
    return series.notna() & series.astype(str).str.strip().ne("")


def _numeric_ratio(series: pd.Series, denominator_mask: pd.Series) -> tuple[float, int, int]:
    denominator = int(denominator_mask.sum())
    if denominator == 0:
        return 0.0, 0, 0
    numeric = pd.to_numeric(series[denominator_mask], errors="coerce").notna()
    numerator = int(numeric.sum())
    return numerator / denominator, numerator, denominator


def validate_csv_upload(
    uploaded_file,
    required_columns: Sequence[str],
    *,
    max_size_bytes: int = MAX_UPLOAD_SIZE_BYTES,
    require_log10_p: bool = False,
    log2fc_min_numeric_ratio: float = 1.0,
    log10p_min_numeric_ratio: float = 1.0,
) -> UploadValidationResult:
    """Validate a Streamlit uploaded CSV before saving or analysis."""
    filename = str(getattr(uploaded_file, "name", "") or "")
    safe_name = _validate_filename(filename)

    data = _file_bytes(uploaded_file)
    size_bytes = len(data)
    if size_bytes > max_size_bytes:
        max_mb = max_size_bytes / 1024 / 1024
        got_mb = size_bytes / 1024 / 1024
        raise UploadValidationError(f"File is too large: {got_mb:.1f} MB. Maximum allowed size is {max_mb:.0f} MB.")
    if size_bytes == 0:
        raise UploadValidationError("Uploaded CSV is empty.")

    try:
        df = pd.read_csv(BytesIO(data))
    except Exception as exc:
        raise UploadValidationError(f"Could not read CSV: {exc}") from exc

    missing = [column for column in required_columns if column not in df.columns]
    if missing:
        raise UploadValidationError(f"Missing required columns: {', '.join(missing)}")
    if require_log10_p and "log10_p" not in df.columns:
        raise UploadValidationError("Missing required column: log10_p")

    gene_mask = _nonempty_mask(df["Gene Symbol"])
    gene_nonempty_count = int(gene_mask.sum())
    if gene_nonempty_count == 0:
        raise UploadValidationError("Gene Symbol must contain at least one non-empty value.")

    log2fc_ratio, log2fc_numeric, log2fc_total = _numeric_ratio(df["log2_FC"], gene_mask)
    if log2fc_total == 0:
        raise UploadValidationError("log2_FC must contain at least one non-empty numeric value.")
    if log2fc_ratio < log2fc_min_numeric_ratio:
        raise UploadValidationError(
            "log2_FC values must be numeric. "
            f"Convertible values: {log2fc_numeric}/{log2fc_total} ({log2fc_ratio:.1%})."
        )

    log10p_ratio: float | None = None
    if "log10_p" in df.columns:
        log10p_mask = gene_mask if require_log10_p else (gene_mask & _nonempty_mask(df["log10_p"]))
        log10p_ratio, log10p_numeric, log10p_total = _numeric_ratio(df["log10_p"], log10p_mask)
        if require_log10_p and log10p_total == 0:
            raise UploadValidationError("log10_p must contain at least one non-empty numeric value.")
        if log10p_total > 0 and log10p_ratio < log10p_min_numeric_ratio:
            raise UploadValidationError(
                "log10_p values must be numeric when provided. "
                f"Convertible values: {log10p_numeric}/{log10p_total} ({log10p_ratio:.1%})."
            )

    return UploadValidationResult(
        filename=filename,
        safe_name=safe_name,
        size_bytes=size_bytes,
        row_count=int(len(df)),
        gene_symbol_nonempty_count=gene_nonempty_count,
        log2fc_numeric_ratio=log2fc_ratio,
        log10p_numeric_ratio=log10p_ratio,
        dataframe=df,
    )
