from __future__ import annotations

from argparse import Namespace
from contextlib import redirect_stderr, redirect_stdout
from dataclasses import dataclass
from pathlib import Path
import io
import re
import subprocess
import sys
import traceback
from typing import Any, Optional


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SCRIPT_PATH = PROJECT_ROOT / "scripts" / "run_unsupervised_discovery.py"


@dataclass
class SingleCompoundJobConfig:
    input_csv: Path
    compound_name: str
    disease_name: str
    output_dir: Path
    kg_path: Path
    nodes_annotated_path: Path
    matrix_cache_dir: Path
    engagement_abs_log2fc_cutoff: float = 0.2
    engagement_z_cutoff: float = 3.0
    max_diff_nodes: int = 500
    summary_path: Path = PROJECT_ROOT / "data" / "processed" / "compounds_summary.csv"
    csv_dir: Path = PROJECT_ROOT / "data" / "processed" / "test"
    public_pisa_info_path: Path = PROJECT_ROOT / "data" / "processed" / "elife-95595-supp1-v1.xlsx"
    public_pisa_matrix_path: Path = PROJECT_ROOT / "data" / "processed" / "elife-95595-supp4-v1.xlsx"
    single_targets: str = ""
    single_incubation_status: str = "lysate"
    single_public_state: str = ""
    rebuild_matrix_cache: bool = False
    max_workers: int = 1
    job_dir: Optional[Path] = None


def _safe_name(value: object, max_len: int = 150) -> str:
    name = re.sub(r"[^A-Za-z0-9_.-]+", "_", str(value).strip())
    name = re.sub(r"_+", "_", name).strip("_")
    return (name or "NA")[:max_len]


def _drug_id(config: SingleCompoundJobConfig) -> str:
    return _safe_name(config.compound_name or config.input_csv.stem)


def _job_dir(config: SingleCompoundJobConfig) -> Path:
    if config.job_dir is not None:
        return Path(config.job_dir)
    return Path(config.output_dir) / _drug_id(config)


def _log_file(config: SingleCompoundJobConfig) -> Path:
    return _job_dir(config) / "job.log"


def _ensure_job_dirs(config: SingleCompoundJobConfig) -> None:
    _job_dir(config).mkdir(parents=True, exist_ok=True)
    Path(config.output_dir).mkdir(parents=True, exist_ok=True)
    Path(config.matrix_cache_dir).mkdir(parents=True, exist_ok=True)


def _build_namespace(config: SingleCompoundJobConfig) -> Namespace:
    return Namespace(
        summary_path=str(config.summary_path),
        csv_dir=str(config.csv_dir),
        kg_path=str(config.kg_path),
        output_dir=str(config.output_dir),
        nodes_annotated_path=str(config.nodes_annotated_path),
        public_pisa_info_path=str(config.public_pisa_info_path),
        public_pisa_matrix_path=str(config.public_pisa_matrix_path),
        public_pisa_default_indication="cancer",
        data_source_scope="both",
        engagement_abs_log2fc_cutoff=float(config.engagement_abs_log2fc_cutoff),
        engagement_z_cutoff=float(config.engagement_z_cutoff),
        max_diff_nodes=int(config.max_diff_nodes),
        max_workers=int(config.max_workers),
        matrix_cache_dir=str(config.matrix_cache_dir),
        rebuild_matrix_cache=bool(config.rebuild_matrix_cache),
        single_input_csv=str(config.input_csv),
        single_compound_name=config.compound_name or None,
        single_disease_name=config.disease_name,
        single_targets=config.single_targets,
        single_incubation_status=config.single_incubation_status,
        single_public_state=config.single_public_state,
        run_random_disease_control=False,
        random_disease_samples=0,
        random_disease_seed=42,
    )


def _build_subprocess_command(config: SingleCompoundJobConfig) -> list[str]:
    cmd = [
        sys.executable,
        str(SCRIPT_PATH),
        "--summary_path",
        str(config.summary_path),
        "--csv_dir",
        str(config.csv_dir),
        "--kg_path",
        str(config.kg_path),
        "--output_dir",
        str(config.output_dir),
        "--nodes_annotated_path",
        str(config.nodes_annotated_path),
        "--public_pisa_info_path",
        str(config.public_pisa_info_path),
        "--public_pisa_matrix_path",
        str(config.public_pisa_matrix_path),
        "--engagement_abs_log2fc_cutoff",
        str(config.engagement_abs_log2fc_cutoff),
        "--engagement_z_cutoff",
        str(config.engagement_z_cutoff),
        "--max_diff_nodes",
        str(config.max_diff_nodes),
        "--max_workers",
        str(config.max_workers),
        "--matrix_cache_dir",
        str(config.matrix_cache_dir),
        "--single_input_csv",
        str(config.input_csv),
        "--single_compound_name",
        config.compound_name,
        "--single_disease_name",
        config.disease_name,
        "--single_targets",
        config.single_targets,
        "--single_incubation_status",
        config.single_incubation_status,
        "--single_public_state",
        config.single_public_state,
    ]
    if config.rebuild_matrix_cache:
        cmd.append("--rebuild_matrix_cache")
    return cmd


def _write_log(log_file: Path, *sections: str) -> None:
    log_file.parent.mkdir(parents=True, exist_ok=True)
    text = "\n".join(section for section in sections if section)
    log_file.write_text(text, encoding="utf-8")


def _normalise_result(config: SingleCompoundJobConfig, result: dict[str, Any] | None, log_file: Path) -> dict[str, str]:
    result = result or {}
    job_dir = _job_dir(config)
    analysis_output_dir = Path(result.get("output_dir") or Path(config.output_dir) / _drug_id(config))
    drug_id = analysis_output_dir.name

    candidates_rank_csv = Path(result.get("candidates_rank") or analysis_output_dir / f"{drug_id}_Candidates_Rank.csv")
    subnetwork_html = Path(result.get("subnetwork_html") or analysis_output_dir / f"{drug_id}_Subnetwork.html")
    engagement_all_csv = analysis_output_dir / "Compound_Engagement_All_Proteins.csv"
    engagement_positive_csv = analysis_output_dir / "Compound_Engagement_Positive_Proteins.csv"

    return {
        "job_dir": str(job_dir),
        "analysis_output_dir": str(analysis_output_dir),
        "candidates_rank_csv": str(candidates_rank_csv),
        "subnetwork_html": str(subnetwork_html),
        "engagement_all_csv": str(engagement_all_csv),
        "engagement_positive_csv": str(engagement_positive_csv),
        "log_file": str(log_file),
        "output_dir": str(analysis_output_dir),
        "candidates_rank": str(candidates_rank_csv),
    }


def _run_via_subprocess(config: SingleCompoundJobConfig, log_file: Path, import_failure_log: str) -> dict[str, str]:
    cmd = _build_subprocess_command(config)
    try:
        process = subprocess.run(
            cmd,
            cwd=str(PROJECT_ROOT),
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            check=False,
        )
    except Exception as exc:
        _write_log(
            log_file,
            import_failure_log,
            "[Fallback subprocess command]\n" + " ".join(cmd),
            "[traceback]\n" + traceback.format_exc(),
        )
        raise RuntimeError(f"Single-compound analysis failed. See log_file: {log_file}") from exc

    log_sections = [
        import_failure_log,
        "[Fallback subprocess command]\n" + " ".join(cmd),
        "[stdout]\n" + process.stdout,
        "[stderr]\n" + process.stderr,
    ]
    _write_log(log_file, *log_sections)

    if process.returncode != 0:
        raise RuntimeError(f"Single-compound analysis failed. See log_file: {log_file}")

    return _normalise_result(config, None, log_file)


def run_single_compound_job(config: SingleCompoundJobConfig) -> dict[str, str]:
    """Run the existing single-compound analysis and return platform output paths."""
    _ensure_job_dirs(config)
    log_file = _log_file(config)

    if str(PROJECT_ROOT) not in sys.path:
        sys.path.insert(0, str(PROJECT_ROOT))

    try:
        from scripts.run_unsupervised_discovery import run_single_compound_analysis
    except Exception:
        import_failure_log = "[Direct import failed]\n" + traceback.format_exc()
        return _run_via_subprocess(config, log_file, import_failure_log)

    stdout_buffer = io.StringIO()
    stderr_buffer = io.StringIO()
    try:
        with redirect_stdout(stdout_buffer), redirect_stderr(stderr_buffer):
            result = run_single_compound_analysis(_build_namespace(config))
    except Exception as exc:
        _write_log(
            log_file,
            "[stdout]\n" + stdout_buffer.getvalue(),
            "[stderr]\n" + stderr_buffer.getvalue(),
            "[traceback]\n" + traceback.format_exc(),
        )
        raise RuntimeError(f"Single-compound analysis failed. See log_file: {log_file}") from exc

    _write_log(
        log_file,
        "[stdout]\n" + stdout_buffer.getvalue(),
        "[stderr]\n" + stderr_buffer.getvalue(),
    )
    return _normalise_result(config, result, log_file)
