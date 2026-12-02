"""Compute/export-only wrapper for the TIDPC benchmark runner.

The wrapper mirrors the normal runner arguments, suppresses PNG/PDF rendering,
and optionally collects plot-data CSV payloads under ``<output_dir>/Plot_Data``.
"""

from __future__ import annotations

import argparse
import importlib.util
import os
from pathlib import Path
import shlex
import shutil
import sys
from typing import Iterable


def _default_max_workers() -> int:
    """Mirror ``src.data_builder.resolve_max_workers``.

    Duplicated rather than imported because this wrapper builds its parser
    before the runner (and therefore torch/sklearn) is loaded, and must stay
    importable on its own.  Keep the two in sync.
    """
    cpu_count = os.cpu_count() or 1
    return max(1, min(cpu_count - 2, 12))


def build_parser() -> argparse.ArgumentParser:
    """Build an explicit parser whose defaults can be edited in this file.

    The parameters below mirror the current benchmark runner.  Unlike the
    previous wrapper version, no -- --downstream arguments block is needed.
    Edit any default=... value here to change the normal run configuration.
    """
    parser = argparse.ArgumentParser(
        description="Run the benchmark in compute/export-only mode; never render figures."
    )

    # ==================================================================
    # Wrapper settings
    # ==================================================================
    parser.add_argument(
        "--runner",
        type=str,
        default="scripts/run_unsupervised_discovery.py",
        help="Existing benchmark runner executed after plotting functions are patched.",
    )
    parser.add_argument(
        "--plot_data_dir", "--plot-data-dir",
        dest="plot_data_dir",
        type=str,
        default=None,
        help="Plot payload directory. Default: <output_dir>/Plot_Data.",
    )
    parser.add_argument(
        "--extra_runner_args",
        type=str,
        default="",
        help="Optional additional raw runner arguments for future parameters not listed below.",
    )

    # ==================================================================
    # Input/output paths
    # ==================================================================
    parser.add_argument("--summary_path", type=str, default="data/processed/compounds_summary.csv")
    parser.add_argument("--csv_dir", type=str, default="data/processed/test")
    parser.add_argument("--kg_edges_path", type=str, default="datasets/edges.parquet")
    parser.add_argument("--kg_nodes_path", type=str, default="datasets/nodes.parquet")
    parser.add_argument("--output_dir", type=str, default="results/unsupervised_analysis")
    parser.add_argument("--nodes_annotated_path", type=str, default="datasets/nodes_annotated_with_ncbi.csv")

    # ==================================================================
    # Public PISA input
    # ==================================================================
    parser.add_argument(
        "--public_pisa_processed_files",
        type=str,
        default=(
            "data/processed/elife-95595-fig1-data2-v1.xlsx;"
            "data/processed/elife-95595-fig1-data3-v1.xlsx;"
            "data/processed/elife-95595-fig1-data4-v1.xlsx"
        ),
    )
    parser.add_argument(
        "--public_pisa_info_path",
        type=str,
        default="data/processed/elife-95595-supp1-v1.xlsx",
    )
    parser.add_argument("--public_pisa_default_indication", type=str, default="cancer")

    # ==================================================================
    # Scope and engagement rules
    # ==================================================================
    parser.add_argument(
        "--data_source_scope",
        type=str,
        default="both",
        choices=["both", "inhouse", "public"],
    )
    parser.add_argument("--engagement_abs_log2fc_cutoff", type=float, default=0)
    parser.add_argument("--inhouse_engagement_fdr_cutoff", type=float, default=0.05)

    # ==================================================================
    # Graph, ranking and compute settings
    # ==================================================================
    parser.add_argument(
        "--ppi_default_weight", "--default_ppi_weight",
        dest="ppi_default_weight",
        type=float,
        default=0.1,
    )
    parser.add_argument("--thermal_basis", choices=["adjusted", "raw"], default="adjusted")
    parser.add_argument(
        "--tidpc_consensus_mode",
        type=str,
        default="normalized_mean",
        choices=["borda_rank", "normalized_mean"],
    )
    parser.add_argument("--max_diff_nodes", type=int, default=500)
    parser.add_argument("--max_workers", type=int, default=_default_max_workers())

    # ==================================================================
    # Matrix cache
    # ==================================================================
    parser.add_argument("--matrix_cache_dir", type=str, default="data/processed/matrix_cache")
    parser.add_argument("--rebuild_matrix_cache", action="store_true", default=False)

    # ==================================================================
    # Single-compound API mode
    # ==================================================================
    parser.add_argument("--single_input_csv", type=str, default=None)
    parser.add_argument("--single_compound_name", type=str, default=None)
    parser.add_argument("--single_disease_name", type=str, default=None)
    parser.add_argument("--single_targets", type=str, default="")
    parser.add_argument("--single_incubation_status", type=str, default="lysate")
    parser.add_argument("--single_public_state", type=str, default="")

    # ==================================================================
    # Export/control settings
    # ==================================================================
    # In compute-only mode, "all" means save network/scatter payloads for all
    # compounds. It still does not render any figure.
    parser.add_argument(
        "--batch_plot_mode",
        type=str,
        default="all",
        choices=["benchmark", "all", "none"],
    )
    parser.add_argument("--plot_compound_rocs", action="store_true", default=False)
    parser.add_argument("--export_benchmark_candidate_tables", action="store_true", default=False)
    parser.add_argument("--export_all_candidate_tables", action="store_true", default=False)
    parser.add_argument("--run_random_disease_control", action="store_true", default=False)
    parser.add_argument("--random_disease_samples", type=int, default=50)
    parser.add_argument("--random_disease_seed", type=int, default=42)
    parser.add_argument(
        "--random_disease_scope",
        choices=["pisa", "pisa_lysate", "pisa_cell", "inhouse", "all"],
        default="pisa",
        help="Compounds included in the random-disease control.",
    )

    return parser


def _runner_argv(args: argparse.Namespace) -> list[str]:
    """Translate wrapper options to the benchmark runner's CLI arguments."""
    skip = {"runner", "plot_data_dir", "extra_runner_args"}
    bool_flags = {
        "rebuild_matrix_cache",
        "plot_compound_rocs",
        "export_benchmark_candidate_tables",
        "export_all_candidate_tables",
        "run_random_disease_control",
    }
    result: list[str] = []
    for name, value in vars(args).items():
        if name in skip:
            continue
        flag = f"--{name}"
        if name in bool_flags:
            if bool(value):
                result.append(flag)
            continue
        if value is None:
            continue
        result.extend([flag, str(value)])
    if args.extra_runner_args.strip():
        result.extend(shlex.split(args.extra_runner_args))
    return result


def _load_runner(runner_path: Path):
    spec = importlib.util.spec_from_file_location("tidpc_benchmark_runner", runner_path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot import benchmark runner: {runner_path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _disable_figure_writes():
    """Patch Matplotlib save methods so compute-only runs emit no PNG/PDF."""
    os.environ.setdefault("MPLBACKEND", "Agg")
    import matplotlib.pyplot as plt
    from matplotlib.figure import Figure

    original_pyplot_savefig = plt.savefig
    original_figure_savefig = Figure.savefig

    def _no_save(*_args, **_kwargs):
        return None

    plt.savefig = _no_save
    Figure.savefig = _no_save
    return plt, Figure, original_pyplot_savefig, original_figure_savefig


def _restore_figure_writes(state) -> None:
    plt, Figure, pyplot_savefig, figure_savefig = state
    plt.savefig = pyplot_savefig
    Figure.savefig = figure_savefig


def _collect_plot_payloads(output_dir: Path, plot_data_dir: Path) -> int:
    """Collect existing CSV payloads without deleting their original copies."""
    plot_data_dir.mkdir(parents=True, exist_ok=True)
    patterns = (
        "*_PlotData.csv",
        "*_Subnetwork_Nodes.csv",
        "*_Subnetwork_Edges.csv",
        "Benchmark_*Matrix.csv",
        "Benchmark_Group_Index.csv",
    )
    found: set[Path] = set()
    for pattern in patterns:
        found.update(output_dir.rglob(pattern))
    copied = 0
    for src in sorted(found):
        if plot_data_dir in src.parents:
            continue
        rel = src.relative_to(output_dir)
        dst = plot_data_dir / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dst)
        copied += 1
    return copied


def main(argv: Iterable[str] | None = None):
    args = build_parser().parse_args(argv)
    runner_path = Path(args.runner).expanduser().resolve()
    if not runner_path.exists():
        raise FileNotFoundError(f"Benchmark runner not found: {runner_path}")

    runner_args = _runner_argv(args)
    state = _disable_figure_writes()
    try:
        runner = _load_runner(runner_path)
        if not hasattr(runner, "build_parser"):
            raise AttributeError("Runner does not expose build_parser().")
        parsed = runner.build_parser().parse_args(runner_args)
        result = runner.main(parsed)
    finally:
        _restore_figure_writes(state)

    output_dir = Path(args.output_dir).expanduser().resolve()
    plot_data_dir = (
        Path(args.plot_data_dir).expanduser().resolve()
        if args.plot_data_dir
        else output_dir / "Plot_Data"
    )
    copied = _collect_plot_payloads(output_dir, plot_data_dir) if output_dir.exists() else 0
    print(f"[Compute-only] Figure files suppressed; plot payloads copied: {copied}")
    print(f"[Compute-only] Plot payload directory: {plot_data_dir}")
    return result


if __name__ == "__main__":
    main()
