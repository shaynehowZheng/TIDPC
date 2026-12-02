#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Render all benchmark figures from data saved by run_benchmark_compute_only.py.

Recommended placement
---------------------
    scripts/plot_benchmark_from_saved_data.py

Example
-------
python scripts/plot_benchmark_from_saved_data.py \
  --output-dir results/unsupervised_analysis \
  --sections all

The script imports the project's current ``src.unsupervised_viz`` module, so all
existing publication styles and plotting implementations are reused rather than
copied into a second large visualization module.
"""
from __future__ import annotations

import argparse
import json
import os
import pickle
import re
import sys
import traceback
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Set

import pandas as pd

SCRIPT_VERSION = "1.1-explicit-parser-defaults"
VALID_SECTIONS = {
    "benchmark",
    "candidate-counts",
    "compound-network",
    "compound-scatter",
    "source-qc",
    "network-qc",
    "random-control",
}


def _safe_name(value: Any, max_len: int = 180) -> str:
    text = re.sub(r"[^A-Za-z0-9_.-]+", "_", str(value).strip())
    text = re.sub(r"_+", "_", text).strip("_")
    return (text or "NA")[:max_len]


def _load_json(path: Path) -> Dict[str, Any]:
    with path.open("r", encoding="utf-8") as fh:
        obj = json.load(fh)
    return obj if isinstance(obj, dict) else {}


def _load_object(path: Path, serialization: Optional[str] = None) -> Any:
    if serialization == "pickle" or path.suffix.lower() == ".pkl":
        pkl_path = path if path.exists() else path.with_suffix(".pkl")
        with pkl_path.open("rb") as fh:
            return pickle.load(fh)
    try:
        import torch
        try:
            return torch.load(path, map_location="cpu", weights_only=False)
        except TypeError:
            return torch.load(path, map_location="cpu")
    except Exception:
        pkl_path = path.with_suffix(".pkl")
        if pkl_path.exists():
            with pkl_path.open("rb") as fh:
                return pickle.load(fh)
        raise


def _project_root(script_file: Path) -> Path:
    candidates = [Path.cwd(), script_file.resolve().parent.parent, script_file.resolve().parent]
    for candidate in candidates:
        if (candidate / "src").is_dir() and (candidate / "scripts").is_dir():
            return candidate.resolve()
    return Path.cwd().resolve()


def _parse_sections(text: str) -> Set[str]:
    values = {x.strip().lower() for x in str(text).split(",") if x.strip()}
    if not values or "all" in values:
        return set(VALID_SECTIONS)
    unknown = values - VALID_SECTIONS
    if unknown:
        raise ValueError(f"Unknown sections: {sorted(unknown)}; allowed: {sorted(VALID_SECTIONS)} or all")
    return values


def _matches_compound(name: str, selected: Set[str]) -> bool:
    if not selected:
        return True
    key = str(name).strip().casefold()
    safe_key = _safe_name(name).casefold()
    return any(x.casefold() in {key, safe_key} for x in selected)


def render_aggregate_benchmark(viz: Any, plot_data_dir: Path, output_dir: Path, plot_compound_rocs: bool) -> None:
    candidate_path = plot_data_dir / "Benchmark" / "All_Candidates_For_Benchmark_Plots.csv.gz"
    if not candidate_path.is_file():
        print(f"[跳过] 未找到 aggregate benchmark 数据：{candidate_path}")
        return
    print(f"[绘图] 读取 aggregate candidates：{candidate_path}")
    candidate_df = pd.read_csv(candidate_path, low_memory=False)
    viz.generate_benchmark_outputs(
        candidate_df,
        str(output_dir),
        plot_compound_rocs=bool(plot_compound_rocs),
        export_candidate_tables=False,
    )


def render_candidate_counts(viz: Any, plot_data_dir: Path, output_dir: Path) -> None:
    candidate_path = plot_data_dir / "Benchmark" / "All_Candidates_For_Benchmark_Plots.csv.gz"
    if not candidate_path.is_file():
        print(f"[跳过] 未找到 candidate count 输入：{candidate_path}")
        return
    candidate_df = pd.read_csv(candidate_path, low_memory=False)
    viz.generate_candidate_count_outputs(candidate_df, str(output_dir))


def render_compound_networks(viz: Any, plot_data_dir: Path, selected: Set[str]) -> None:
    base = plot_data_dir / "Per_Compound"
    if not base.is_dir():
        print(f"[跳过] 未找到 per-compound payload：{base}")
        return
    for folder in sorted(base.glob("*/Network")):
        meta_path = folder / "meta.json"
        ranks_path = folder / "ranks.csv"
        if not meta_path.is_file() or not ranks_path.is_file():
            continue
        meta = _load_json(meta_path)
        title = str(meta.get("Title", folder.parent.name))
        if not _matches_compound(title, selected):
            continue
        graph_path = folder / "graph_data.pt"
        data = _load_object(graph_path, str(meta.get("Serialization", "torch")))
        ranks_df = pd.read_csv(ranks_path, low_memory=False)
        save_path = str(meta.get("Requested_Save_Path", "")).strip()
        if not save_path:
            save_path = str(folder.parent.parent.parent / title / f"{_safe_name(title)}_Subnetwork.pdf")
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        true_targets = meta.get("True_Targets", [])
        print(f"[绘图] compound network：{title}")
        viz.plot_prediction_network(data, ranks_df, save_path, title, true_targets)


def render_compound_scatters(viz: Any, plot_data_dir: Path, selected: Set[str]) -> None:
    if not hasattr(viz, "plot_candidate_p_dwpr_tidpc_scatter"):
        print("[跳过] 当前 src.unsupervised_viz 没有 plot_candidate_p_dwpr_tidpc_scatter")
        return
    base = plot_data_dir / "Per_Compound"
    if not base.is_dir():
        return
    for folder in sorted(base.glob("*/Scatter")):
        meta_path = folder / "meta.json"
        data_path = folder / "candidates.csv"
        if not meta_path.is_file() or not data_path.is_file():
            continue
        meta = _load_json(meta_path)
        title = str(meta.get("Title", folder.parent.name))
        if not _matches_compound(title, selected):
            continue
        df = pd.read_csv(data_path, low_memory=False)
        save_path = str(meta.get("Requested_Save_Path", "")).strip()
        if not save_path:
            save_path = str(folder.parent.parent.parent / title / f"{_safe_name(title)}_P_vs_DWPR_TIDPC_Top10.png")
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        top_k = int(meta.get("Top_K", 10))
        print(f"[绘图] compound scatter：{title}")
        viz.plot_candidate_p_dwpr_tidpc_scatter(df, save_path, title, top_k=top_k)


def render_source_qc(viz: Any, plot_data_dir: Path, output_dir: Path) -> None:
    payload = plot_data_dir / "Source_QC"
    meta_path = payload / "metadata.csv"
    manifest_path = payload / "omics_manifest.csv"
    if not meta_path.is_file() or not manifest_path.is_file():
        print(f"[跳过] Source QC payload 不完整：{payload}")
        return
    metadata_df = pd.read_csv(meta_path, low_memory=False)
    engagement_path = payload / "engagement.csv"
    engagement_df = pd.read_csv(engagement_path, low_memory=False) if engagement_path.is_file() else pd.DataFrame()
    manifest = pd.read_csv(manifest_path, low_memory=False)
    drug_omics_dict: Dict[str, pd.DataFrame] = {}
    for _, row in manifest.iterrows():
        drug_id = str(row.get("Drug_ID", ""))
        fname = str(row.get("File", ""))
        path = payload / "omics" / fname
        if drug_id and path.is_file():
            drug_omics_dict[drug_id] = pd.read_csv(path, low_memory=False)
    print(f"[绘图] Source QC：{len(drug_omics_dict)} compounds")
    viz.generate_source_qc_plots(metadata_df, drug_omics_dict, engagement_df, str(output_dir))


def render_network_qc(viz: Any, plot_data_dir: Path, output_dir: Path) -> None:
    payload = plot_data_dir / "Network_QC"
    kg_path = payload / "kg_dataframe.pkl"
    meta_path = payload / "metadata.csv"
    graph_path = payload / "graph_results.pt"
    if not kg_path.is_file() or not meta_path.is_file() or not (graph_path.is_file() or graph_path.with_suffix(".pkl").is_file()):
        print(f"[跳过] Network QC payload 不完整：{payload}")
        return
    df_kg = pd.read_pickle(kg_path)
    metadata_df = pd.read_csv(meta_path, low_memory=False)
    graph_results = _load_object(graph_path)
    print("[绘图] Network QC")
    viz.generate_kg_and_subnetwork_summary(df_kg, graph_results, metadata_df, str(output_dir))


def render_random_control(viz: Any, plot_data_dir: Path, output_dir: Path) -> None:
    path = plot_data_dir / "Random_Disease_Control" / "Random_Disease_Control_Raw.csv.gz"
    if not path.is_file():
        print(f"[跳过] 未找到 random-disease control 数据：{path}")
        return
    df = pd.read_csv(path, low_memory=False)
    print("[绘图] Random-disease control")
    viz.plot_random_disease_control(df, str(output_dir))


def build_parser() -> argparse.ArgumentParser:
    """Build an explicit parser with editable defaults for every plot group."""
    parser = argparse.ArgumentParser(
        description="Render benchmark figures from saved compute-only payloads."
    )

    # ==================================================================
    # Paths: edit default=... here for your routine project configuration.
    # ==================================================================
    parser.add_argument(
        "--output_dir", "--output-dir",
        dest="output_dir",
        type=str,
        default="results/unsupervised_analysis",
    )
    parser.add_argument(
        "--plot_data_dir", "--plot-data-dir",
        dest="plot_data_dir",
        type=str,
        default=None,
        help="Default: <output_dir>/Plot_Data",
    )

    # ==================================================================
    # Plot switches. Change each default to True/False directly in code.
    # Each switch also has a --no-... command-line counterpart.
    # ==================================================================
    parser.add_argument("--plot_benchmark", "--plot-benchmark", dest="plot_benchmark", action="store_true")
    parser.add_argument("--no_plot_benchmark", "--no-plot-benchmark", dest="plot_benchmark", action="store_false")
    parser.set_defaults(plot_benchmark=True)

    parser.add_argument("--plot_candidate_counts", "--plot-candidate-counts", dest="plot_candidate_counts", action="store_true")
    parser.add_argument("--no_plot_candidate_counts", "--no-plot-candidate-counts", dest="plot_candidate_counts", action="store_false")
    parser.set_defaults(plot_candidate_counts=True)

    parser.add_argument("--plot_compound_network", "--plot-compound-network", dest="plot_compound_network", action="store_true")
    parser.add_argument("--no_plot_compound_network", "--no-plot-compound-network", dest="plot_compound_network", action="store_false")
    parser.set_defaults(plot_compound_network=True)

    parser.add_argument("--plot_compound_scatter", "--plot-compound-scatter", dest="plot_compound_scatter", action="store_true")
    parser.add_argument("--no_plot_compound_scatter", "--no-plot-compound-scatter", dest="plot_compound_scatter", action="store_false")
    parser.set_defaults(plot_compound_scatter=True)

    parser.add_argument("--plot_source_qc", "--plot-source-qc", dest="plot_source_qc", action="store_true")
    parser.add_argument("--no_plot_source_qc", "--no-plot-source-qc", dest="plot_source_qc", action="store_false")
    parser.set_defaults(plot_source_qc=True)

    parser.add_argument("--plot_network_qc", "--plot-network-qc", dest="plot_network_qc", action="store_true")
    parser.add_argument("--no_plot_network_qc", "--no-plot-network-qc", dest="plot_network_qc", action="store_false")
    parser.set_defaults(plot_network_qc=True)

    parser.add_argument("--plot_random_control", "--plot-random-control", dest="plot_random_control", action="store_true")
    parser.add_argument("--no_plot_random_control", "--no-plot-random-control", dest="plot_random_control", action="store_false")
    parser.set_defaults(plot_random_control=True)

    # Optional legacy override. When supplied, --sections takes precedence over
    # the individual switches above.
    parser.add_argument(
        "--sections",
        type=str,
        default=None,
        help=("Optional comma-separated override: benchmark,candidate-counts,"
              "compound-network,compound-scatter,source-qc,network-qc,"
              "random-control; or all"),
    )

    # Empty list means all compounds. To set defaults in code, for example use
    # default=["Olaparib", "Abemaciclib"].
    parser.add_argument(
        "--compound",
        action="append",
        default=[],
        help="Only render selected compound; repeat this argument for multiple compounds.",
    )

    parser.add_argument("--plot_compound_rocs", "--plot-compound-rocs", dest="plot_compound_rocs", action="store_true")
    parser.add_argument("--no_plot_compound_rocs", "--no-plot-compound-rocs", dest="plot_compound_rocs", action="store_false")
    parser.set_defaults(plot_compound_rocs=False)

    parser.add_argument("--continue_on_error", "--continue-on-error", dest="continue_on_error", action="store_true")
    parser.add_argument("--stop_on_error", "--stop-on-error", dest="continue_on_error", action="store_false")
    parser.set_defaults(continue_on_error=False)

    return parser


def _sections_from_args(args: argparse.Namespace) -> Set[str]:
    if args.sections is not None and str(args.sections).strip():
        return _parse_sections(args.sections)

    sections: Set[str] = set()
    if args.plot_benchmark:
        sections.add("benchmark")
    if args.plot_candidate_counts:
        sections.add("candidate-counts")
    if args.plot_compound_network:
        sections.add("compound-network")
    if args.plot_compound_scatter:
        sections.add("compound-scatter")
    if args.plot_source_qc:
        sections.add("source-qc")
    if args.plot_network_qc:
        sections.add("network-qc")
    if args.plot_random_control:
        sections.add("random-control")
    return sections


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    root = _project_root(Path(__file__))
    os.chdir(root)
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))

    output_dir = Path(args.output_dir)
    if not output_dir.is_absolute():
        output_dir = root / output_dir
    plot_data_dir = Path(args.plot_data_dir) if args.plot_data_dir else output_dir / "Plot_Data"
    if not plot_data_dir.is_absolute():
        plot_data_dir = root / plot_data_dir
    output_dir.mkdir(parents=True, exist_ok=True)

    import src.unsupervised_viz as viz

    sections = _sections_from_args(args)
    selected = {str(x).strip() for x in args.compound if str(x).strip()}
    print(f"脚本版本：{SCRIPT_VERSION}")
    print(f"结果目录：{output_dir}")
    print(f"画图数据目录：{plot_data_dir}")
    print("绘图模块：" + (", ".join(sorted(sections)) if sections else "无"))
    print("指定化合物：" + (", ".join(sorted(selected)) if selected else "全部"))

    jobs = [
        ("candidate-counts", lambda: render_candidate_counts(viz, plot_data_dir, output_dir)),
        ("benchmark", lambda: render_aggregate_benchmark(viz, plot_data_dir, output_dir, args.plot_compound_rocs)),
        ("compound-network", lambda: render_compound_networks(viz, plot_data_dir, selected)),
        ("compound-scatter", lambda: render_compound_scatters(viz, plot_data_dir, selected)),
        ("source-qc", lambda: render_source_qc(viz, plot_data_dir, output_dir)),
        ("network-qc", lambda: render_network_qc(viz, plot_data_dir, output_dir)),
        ("random-control", lambda: render_random_control(viz, plot_data_dir, output_dir)),
    ]

    failures = []
    for name, func in jobs:
        if name not in sections:
            continue
        try:
            func()
        except Exception as exc:
            failures.append((name, str(exc)))
            print(f"[错误] {name}: {exc}", file=sys.stderr)
            traceback.print_exc()
            if not args.continue_on_error:
                return 1

    if failures:
        print("部分绘图失败：" + "; ".join(f"{n}={e}" for n, e in failures), file=sys.stderr)
        return 1
    print("所有指定绘图任务完成。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
