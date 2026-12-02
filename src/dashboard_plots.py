from __future__ import annotations

from pathlib import Path


_PROJECT_ROOT = Path(__file__).resolve().parents[1]
_GOLDEN_DASHBOARD = _PROJECT_ROOT / "scripts" / "streamlit_app.py"
_APP_MARKER = "\nst.set_page_config("


def _load_golden_dashboard_functions() -> None:
    """
    Re-export the original dashboard compute/plot functions from the golden
    Streamlit app without executing its UI block.

    This keeps pages/2_Dashboard.py aligned with scripts/streamlit_app.py and
    avoids maintaining a second hand-written copy of the plotting logic.
    """
    source = _GOLDEN_DASHBOARD.read_text(encoding="utf-8")
    if _APP_MARKER not in source:
        raise RuntimeError(f"Cannot find Streamlit UI marker in {_GOLDEN_DASHBOARD}")
    prefix = source.split(_APP_MARKER, 1)[0]
    exec(compile(prefix, str(_GOLDEN_DASHBOARD), "exec"), globals())


_load_golden_dashboard_functions()

try:
    from dashboard_data import USER_UPLOAD_SOURCE

    SOURCE_COLOR_MAP.setdefault(USER_UPLOAD_SOURCE, "#2ca02c")
except Exception:
    pass


__all__ = [
    "compute_known_target_pair_details",
    "compute_known_target_compound_details",
    "compute_known_target_quantification_pair_details",
    "compute_known_target_quantification_compound_details",
    "compute_source_overlap_tables",
    "compute_source_protein_sets",
    "filter_pie",
    "format_p_value",
    "plot_all_log2fc_hist",
    "plot_compound_level_known_target_hit_rate",
    "plot_compound_scatter",
    "plot_known_target_compound_quantification_rate",
    "plot_known_target_hit_rate_by_source",
    "plot_known_target_pair_quantification_rate",
    "plot_known_target_pairs",
    "plot_protein_centric",
    "plot_protein_counts",
    "plot_selected_proteins_compounds",
    "plot_source_protein_venn",
    "plot_source_quant_frequency_scatter",
    "plot_source_sd_scatter",
    "plot_total_changes",
    "plot_two_compound_correlation",
    "plot_volcano",
]
