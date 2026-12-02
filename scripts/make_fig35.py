#!/usr/bin/env python3
"""Figure 4 and supplementary figures for the in-house iTSA evaluation.

Usage
-----
python make_fig35.py \
    --analysis_root results/unsupervised_analysis \
    --drug Abemaciclib --drug Bireociclib --drug Olaparib \
    --drug Rapamycin --drug Refametinib --drug Sapanisertib \
    --case_drug Abemaciclib \
    --output_dir results/figures/fig4

Each drug folder is expected to hold {drug}_Candidates_Rank.csv; the case drug
additionally needs {drug}_Core_Subnetwork_Edges.csv.

Panel logic
-----------
a  Every annotated target across the panel, shown under thermal p-value,
   Hit-PPI PageRank and TIDPC ranking. A log axis is used because the candidate
   pools differ by more than an order of magnitude (28 to 500), so an absolute
   rank axis would compress the smaller pools to invisibility.
b  Thermal evidence and Hit-PPI context for the case compound, with the TIDPC
   top ten highlighted. Hit-PPI is shown as a benchmark/context metric here;
   it is not labelled as a direct component of the TIDPC fusion formula.
c  The case drug's core subnetwork, showing what the top of the ranking looks
   like as biology rather than as a list.

Target-level ranks remain descriptive; inferential comparisons use the six
compounds as the independent units and per-compound ROC AUC as the outcome.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from matplotlib.lines import Line2D
from scipy.stats import rankdata, wilcoxon

if __package__:
    from . import figure_palette as colors
    from .supplementary_tables import FILENAMES, inhouse_tables, retire_previous_tables, write_supp_tables
else:
    import figure_palette as colors
    from supplementary_tables import FILENAMES, inhouse_tables, retire_previous_tables, write_supp_tables
FONT_FAMILY = ["Arial", "Liberation Sans", "DejaVu Sans", "sans-serif"]
BASE, LABEL, TICK, LEGEND, TITLE, SUPTITLE = 12, 12, 12, 12, 14, 16
DPI, FONT_SCALE = 300, 1.35

C_P = colors.THERMAL_P
C_TIDPC = colors.TIDPC
C_HITPPI = colors.HIT_PPI
C_TARGET = colors.TARGET
C_NODE = colors.NODE
C_OTHER = colors.BACKGROUND

AUC_METHODS = [
    ("Thermal p-value", "P_Rank", "Benchmark baseline"),
    ("Hit-PPI PageRank", "HitPPI_Rank", "Benchmark baseline"),
    ("TIDPC", "TIDPC_Rank", "Prioritisation method"),
]


def set_theme():
    rc = {
        "font.family": "sans-serif", "font.sans-serif": FONT_FAMILY,
        "font.size": BASE * FONT_SCALE, "axes.titlesize": TITLE * FONT_SCALE,
        "axes.labelsize": LABEL * FONT_SCALE, "xtick.labelsize": TICK * FONT_SCALE,
        "ytick.labelsize": TICK * FONT_SCALE, "legend.fontsize": LEGEND * FONT_SCALE,
        "figure.titlesize": SUPTITLE * FONT_SCALE, "axes.linewidth": 1.0,
        "lines.linewidth": 2.0, "savefig.dpi": DPI, "savefig.facecolor": "white",
        "figure.facecolor": "white", "axes.facecolor": "white",
        "pdf.fonttype": 42, "ps.fonttype": 42, "svg.fonttype": "none",
    }
    sns.set_theme(style="ticks", context="paper", rc=rc)
    matplotlib.rcParams.update(rc)


def fmt_p(p):
    if not np.isfinite(p):
        return "$P$ = n/a"
    return f"$P$ = {p:.1e}" if p < 1e-3 else f"$P$ = {p:.3f}"


def add_panel_labels(fig, axes, labels, pad_points=7):
    """Align labels with the first title line and place them just to its left."""
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    inv = fig.transFigure.inverted()
    pad = (pad_points / 72) / fig.get_figwidth()
    for ax, label in zip(axes, labels):
        title = ax.title
        bbox = title.get_window_extent(renderer=renderer).transformed(inv)
        title_lines = title.get_text().split("\n")
        n_lines = max(len(title_lines), 1)
        line_height = bbox.height / n_lines
        first_line_y = bbox.y1 - line_height / 2
        anchor_px = title.get_transform().transform(title.get_position())
        first_line_width_px = renderer.get_text_width_height_descent(
            title_lines[0], title.get_fontproperties(), ismath=False)[0]
        first_line_left = inv.transform(
            (anchor_px[0] - first_line_width_px / 2, anchor_px[1]))[0]
        fig.text(first_line_left - pad, first_line_y, label,
                 ha="right", va="center", fontsize=TITLE * FONT_SCALE,
                 fontweight="bold", color="#111111")


# The journal keeps table legends and footnotes with the table file rather than
# in the manuscript, so each sheet carries its own title, description and notes
# and the text cites only the number. Table text then stays out of the word count.


def candidate_table_path(root: Path, drug: str) -> Path:
    path = root / drug / f"{drug}_Candidates_Rank.csv"
    return path if path.exists() else root / f"{drug}_Candidates_Rank.csv"


def load_targets(root: Path, drugs):
    rows = []
    for d in drugs:
        f = candidate_table_path(root, d)
        if not f.exists():
            print(f"[Warn] no candidate table for {d}")
            continue
        t = pd.read_csv(f)
        t = t[t["Is_True_Target"] == 1]
        for _, r in t.iterrows():
            rows.append({
                "Drug": d, "Gene": str(r["Gene"]),
                "N_Candidates": int(r["Total_Candidates"]),
                "P_Rank": float(r["P_Rank"]),
                "HitPPI_Rank": float(r.get("HitPPI_Rank", np.nan)),
                "TIDPC_Rank": float(r["TIDPC_Rank"]),
            })
    a = pd.DataFrame(rows)
    a["Improvement"] = a["P_Rank"] - a["TIDPC_Rank"]
    return a


def auc_from_scores(scores, labels):
    """Mann-Whitney ROC AUC with half credit for tied scores."""
    scores = np.asarray(scores, dtype=float)
    labels = np.asarray(labels, dtype=int)
    ok = np.isfinite(scores) & np.isfinite(labels)
    scores, labels = scores[ok], labels[ok]
    n_pos = int(labels.sum())
    n_neg = int(len(labels) - n_pos)
    if n_pos == 0 or n_neg == 0:
        return np.nan
    ranks = rankdata(scores)
    return float(
        (ranks[labels == 1].sum() - n_pos * (n_pos + 1) / 2) /
        (n_pos * n_neg)
    )


def load_compound_auc(root: Path, drugs):
    """Compute one ROC AUC per compound and method from candidate ranks."""
    rows = []
    for drug in drugs:
        path = candidate_table_path(root, drug)
        if not path.exists():
            continue
        candidates = pd.read_csv(path)
        if "Is_True_Target" not in candidates.columns:
            raise ValueError(f"{path} has no Is_True_Target column")
        labels = pd.to_numeric(candidates["Is_True_Target"], errors="coerce").fillna(0).astype(int)
        n_pos = int(labels.sum())
        n_neg = int(len(labels) - n_pos)
        if n_pos == 0 or n_neg == 0:
            print(f"[Warn] ROC AUC undefined for {drug}: {n_pos} positives, {n_neg} negatives")
            continue
        record = {
            "Compound": drug,
            "N_Candidates": int(len(candidates)),
            "N_Positive": n_pos,
            "N_Negative": n_neg,
        }
        for method, rank_col, _ in AUC_METHODS:
            if rank_col not in candidates.columns:
                record[method] = np.nan
                continue
            rank = pd.to_numeric(candidates[rank_col], errors="coerce")
            record[method] = auc_from_scores(-rank, labels)
        rows.append(record)
    return pd.DataFrame(rows)


def compound_auc_tests(compound_auc):
    """Compound-level comparisons of TIDPC with the two displayed baselines."""
    reference = compound_auc["TIDPC"].astype(float)
    comparisons = [
        ("Thermal p-value", "Benchmark baseline", True),
        ("Hit-PPI PageRank", "Benchmark baseline", True),
    ]
    rows = []
    for method, role, run_test in comparisons:
        other = compound_auc[method].astype(float)
        ok = np.isfinite(reference) & np.isfinite(other)
        delta = (reference[ok] - other[ok]).to_numpy()
        n_tied = int(np.isclose(delta, 0.0).sum())
        p_value = np.nan
        test = "Descriptive only"
        if run_test and int((~np.isclose(delta, 0.0)).sum()) >= 3:
            try:
                _, p_value = wilcoxon(reference[ok], other[ok], alternative="greater")
                test = "Paired Wilcoxon signed-rank, one-sided (TIDPC > baseline)"
            except ValueError:
                p_value = np.nan
        rows.append({
            "Comparison": f"TIDPC vs {method}",
            "Other_Method_Role": role,
            "Independent_Unit": "Compound",
            "N_Compounds": int(ok.sum()),
            "N_TIDPC_Higher": int((delta > 0).sum()),
            "N_Other_Higher": int((delta < 0).sum()),
            "N_Tied": n_tied,
            "Median_AUC_Other": float(np.nanmedian(other[ok])),
            "Median_AUC_TIDPC": float(np.nanmedian(reference[ok])),
            "Median_AUC_Delta": float(np.nanmedian(delta)),
            "P_Value": p_value,
            "Test": test,
        })
    return pd.DataFrame(rows)


def panel_shift(ax, a):
    """One row per annotated target under the three displayed rankings."""
    a = a.sort_values(["Drug", "TIDPC_Rank"], ascending=[True, True]).reset_index(drop=True)
    y = np.arange(len(a))[::-1]
    for yi, (_, r) in zip(y, a.iterrows()):
        ax.plot([r["P_Rank"], r["TIDPC_Rank"]], [yi, yi], "-",
                color="#ced4da", linewidth=2.4, zorder=1, solid_capstyle="round")
    ax.scatter(a["P_Rank"], y, s=54, color=C_P, zorder=4, edgecolor="white",
               linewidth=0.8, label="Thermal p-value")
    ax.scatter(a["HitPPI_Rank"], y, s=40, marker="D", color=C_HITPPI, zorder=5,
               edgecolor="white", linewidth=0.7, label="Hit-PPI PageRank")
    ax.scatter(a["TIDPC_Rank"], y, s=64, color=C_TIDPC, zorder=6,
               edgecolor="white", linewidth=0.9, label="TIDPC")
    ax.set_yticks(y)
    ax.set_yticklabels([f"{r.Gene}  ({r.Drug})" for r in a.itertuples()],
                       fontsize=TICK * FONT_SCALE * 0.72)
    ax.set_xscale("log")
    ticks = [1, 3, 10, 30, 100, 300]
    ax.set_xticks(ticks)
    ax.get_xaxis().set_major_formatter(matplotlib.ticker.ScalarFormatter())
    ax.set_xlim(0.7, max(500, a["P_Rank"].max() * 1.3))
    ax.axvline(10, color="#adb5bd", linestyle=":", linewidth=1.4, zorder=2)
    ax.set_xlabel("Rank within the candidate pool", fontweight="bold")
    ax.set_title("Annotated targets across six in-house compounds",
                 fontweight="bold", fontsize=TITLE * FONT_SCALE, pad=10)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.1), ncol=3,
              frameon=False, fontsize=LEGEND * FONT_SCALE * 0.76)
    ax.grid(axis="x", alpha=0.22, linestyle=":")
    ax.set_axisbelow(True)


def panel_axes(ax, ranks, drug, top_n=10):
    """Thermal evidence against Hit-PPI context for the case compound."""
    d = ranks.copy()
    d["neglog10p"] = pd.to_numeric(d["P_Val"], errors="coerce")
    d["hitppi"] = pd.to_numeric(d["HitPPI_PageRank"], errors="coerce")
    d["TIDPC_Rank"] = pd.to_numeric(d["TIDPC_Rank"], errors="coerce")
    d = d[np.isfinite(d["neglog10p"]) & np.isfinite(d["hitppi"]) &
          np.isfinite(d["TIDPC_Rank"])].copy()
    top = d[d["TIDPC_Rank"] <= top_n]
    rest = d[d["TIDPC_Rank"] > top_n]
    ax.scatter(rest["neglog10p"], rest["hitppi"], s=30, color=C_OTHER, alpha=0.65,
               edgecolor="none", zorder=3, label="Other candidates")
    ax.scatter(top["neglog10p"], top["hitppi"], s=88, color=C_TIDPC, alpha=0.9,
               edgecolor="white", linewidth=1.0, zorder=5,
               label=f"TIDPC top {top_n}")
    for _, r in top.iterrows():
        ax.annotate(str(r["Gene"]), xy=(r["neglog10p"], r["hitppi"]),
                    xytext=(6, 5), textcoords="offset points",
                    fontsize=LABEL * FONT_SCALE * 0.68, fontweight="bold",
                    color="#212529")
    ax.set_xlabel("Thermal statistical evidence ($-$log$_{10}$ $P$)",
                  fontweight="bold")
    ax.set_ylabel("Hit-PPI PageRank", fontweight="bold")
    ax.set_title(f"Thermal and PPI context — {drug}", fontweight="bold",
                 fontsize=TITLE * FONT_SCALE, pad=10)
    # This panel's axis label is a single line, so the legend needs a larger
    # offset than the two-line label in the neighbouring panel.
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.1), ncol=2,
              frameon=False, fontsize=LEGEND * FONT_SCALE * 0.76)
    ax.grid(alpha=0.2, linestyle=":")
    ax.set_axisbelow(True)


def panel_network(ax, edges, ranks, drug):
    """Core subnetwork: TIDPC top-ranked proteins plus minimal connectors."""
    import networkx as nx

    g = nx.Graph()
    for _, r in edges.iterrows():
        g.add_edge(str(r["Source"]), str(r["Target"]),
                   kind=str(r.get("Core_Edge_Type", "")))
    info = ranks.set_index("Gene") if "Gene" in ranks.columns else pd.DataFrame()
    # Kamada-Kawai respects graph distances; spring_layout collapses this mostly
    # path-like graph onto a diagonal and wastes most of the panel.
    try:
        pos = nx.kamada_kawai_layout(g)
    except Exception:
        pos = nx.spring_layout(g, seed=7, iterations=400)
    xs = np.array([p[0] for p in pos.values()])
    ys = np.array([p[1] for p in pos.values()])
    xr, yr = float(np.max(xs) - np.min(xs)), float(np.max(ys) - np.min(ys))
    if xr > 0 and yr > 0 and xr < yr:
        pos = {k: np.array([v[1], v[0]]) for k, v in pos.items()}

    for u, v, dd in g.edges(data=True):
        connector = "Connector" in dd.get("kind", "")
        # Solid throughout: a dashed edge reads as a different kind of
        # interaction, but every edge here is the same protein-protein
        # relation. Weight and tone carry the distinction instead.
        ax.plot([pos[u][0], pos[v][0]], [pos[u][1], pos[v][1]], "-",
                color="#adb5bd" if connector else "#6c757d",
                linewidth=1.6 if connector else 2.4, zorder=1)

    for n in g.nodes():
        is_target = False
        size = 420
        if len(info) and n in info.index:
            row = info.loc[n]
            is_target = bool(row.get("Is_True_Target", 0) == 1)
            hitppi = float(row.get("HitPPI_PageRank", np.nan))
            hitppi_all = pd.to_numeric(info["HitPPI_PageRank"], errors="coerce")
            if np.isfinite(hitppi):
                size = 260 + 340 * (hitppi - hitppi_all.min()) / max(
                    hitppi_all.max() - hitppi_all.min(), 1e-9)
        in_pool = len(info) and n in info.index
        ax.scatter([pos[n][0]], [pos[n][1]], s=size,
                   color=C_NODE if in_pool else "#E4E9EC",
                   edgecolor=C_TARGET if is_target else "#495057",
                   linewidth=2.6 if is_target else 1.2, zorder=4)
        ax.annotate(n, xy=pos[n], xytext=(0, -20), textcoords="offset points",
                    ha="center", fontsize=LABEL * FONT_SCALE * 0.68,
                    fontweight="bold" if is_target else "normal",
                    color=C_TARGET if is_target else "#212529", zorder=6)

    ax.set_title(f"Core subnetwork — {drug}", fontweight="bold",
                 fontsize=TITLE * FONT_SCALE, pad=10)
    ax.text(0.5, 0.99, "Node area reflects Hit-PPI PageRank",
            transform=ax.transAxes, ha="center", va="top",
            fontsize=LABEL * FONT_SCALE * 0.68, color="#5F6B73")
    ax.set_xticks([])
    ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_visible(False)
    ax.margins(0.16)
    ax.legend(handles=[
        Line2D([0], [0], marker="o", color="none", markerfacecolor=C_NODE,
               markeredgecolor=C_TARGET, markeredgewidth=2.4, markersize=13,
               label="Annotated target"),
        Line2D([0], [0], marker="o", color="none", markerfacecolor=C_NODE,
               markeredgecolor="#495057", markersize=13, label="Other candidate"),
        Line2D([0], [0], marker="o", color="none", markerfacecolor="#E4E9EC",
               markeredgecolor="#495057", markersize=13, label="Connector protein"),
    ], loc="lower center", bbox_to_anchor=(0.5, -0.13), ncol=3, frameon=False,
        fontsize=LEGEND * FONT_SCALE * 0.72)


def panel_full_network(ax, nodes, edges, drug, top_n=10, label_all_targets=True):
    """The complete disease-contextualised subnetwork behind the core figure.

    Its purpose is to show what the core panel was drawn from. Components are
    laid out separately rather than forced into one blob, because the giant
    component carries most of the structure and a shared layout would squash it.

    Candidates with no protein-protein edge are not drawn: as free-floating
    marks they convey no topology and only compete for space with the component
    that matters. Their number is stated in the subtitle so the panel still
    reports the full size of the candidate pool.
    """
    import networkx as nx

    ppi = edges[edges["Relation"].astype(str) == "protein_protein"]
    prot = nodes[nodes["Is_Disease"].fillna(0).astype(float) != 1].copy()
    prot["Node_Name"] = prot["Node_Name"].astype(str)
    info = prot.set_index("Node_Name")

    g = nx.Graph()
    g.add_nodes_from(info.index)
    for r in ppi.itertuples():
        u, v = str(r.Source), str(r.Target)
        # Self-loops are placeholder rows, not interactions. Keeping them would
        # give an otherwise unconnected protein a degree of two and smuggle it
        # past the edge-free filter as a one-node component.
        if u != v and u in info.index and v in info.index:
            g.add_edge(u, v)

    # Drop edge-free candidates from the graph outright rather than skipping
    # them at draw time, so every downstream count, layout and component
    # calculation refers to the same object that is actually drawn.
    n_pool = g.number_of_nodes()
    isolated = [n for n in g.nodes if g.degree(n) == 0]
    g.remove_nodes_from(isolated)
    sub = g
    comps = sorted(nx.connected_components(sub), key=len, reverse=True)

    # The giant component holds most nodes while the rest are pairs and
    # triples, so laying components out on a single row gives them equal width
    # and squashes the one that matters. Instead the giant component takes the
    # main area and the small ones are tiled beneath it.
    pos = {}
    giant = comps[0] if comps else set()
    small = comps[1:] if len(comps) > 1 else []

    if giant:
        h = sub.subgraph(giant)
        try:
            p = nx.kamada_kawai_layout(h)
        except Exception:
            p = nx.spring_layout(h, seed=3, iterations=300)
        arr = np.array(list(p.values()))
        sx = max(float(np.max(arr[:, 0]) - np.min(arr[:, 0])), 1e-6)
        sy = max(float(np.max(arr[:, 1]) - np.min(arr[:, 1])), 1e-6)
        for k, v in p.items():
            pos[k] = np.array([(v[0] - np.min(arr[:, 0])) / sx * 10.0,
                               (v[1] - np.min(arr[:, 1])) / sy * 6.0 + 3.2])

    per_row = 10
    for i, comp in enumerate(small):
        cx = (i % per_row) * (10.0 / per_row) + 0.4
        cy = 1.9 - (i // per_row) * 1.05
        h = sub.subgraph(comp)
        if len(comp) == 1:
            pos[list(comp)[0]] = np.array([cx, cy])
            continue
        try:
            p = nx.kamada_kawai_layout(h)
        except Exception:
            p = nx.spring_layout(h, seed=3, iterations=150)
        arr = np.array(list(p.values()))
        span = max(float(np.max(np.abs(arr))), 1e-6)
        for k, v in p.items():
            pos[k] = np.array([cx + v[0] / span * 0.32, cy + v[1] / span * 0.32])

    for u, v in sub.edges():
        ax.plot([pos[u][0], pos[v][0]], [pos[u][1], pos[v][1]], "-",
                color="#ced4da", linewidth=0.8, alpha=0.8, zorder=1)

    hitppi = pd.to_numeric(info.get("HitPPI_PageRank"), errors="coerce")
    lo, hi = float(np.nanmin(hitppi)), float(np.nanmax(hitppi))
    rank = pd.to_numeric(info.get("TIDPC_Rank"), errors="coerce")
    tgt = pd.to_numeric(info.get("Is_True_Target"), errors="coerce").fillna(0)

    for n in g.nodes:
        v = hitppi.get(n, np.nan)
        size = 26 + 150 * ((v - lo) / max(hi - lo, 1e-9) if np.isfinite(v) else 0)
        is_top = np.isfinite(rank.get(n, np.nan)) and rank.get(n) <= top_n
        is_tgt = tgt.get(n, 0) == 1
        ax.scatter([pos[n][0]], [pos[n][1]], s=size,
                   color=C_TIDPC if is_top else C_NODE,
                   edgecolor=C_TARGET if is_tgt else "white",
                   linewidth=1.5 if is_tgt else 0.5,
                   alpha=0.95 if (is_top or is_tgt) else 0.7, zorder=4)
        if is_top or (label_all_targets and is_tgt):
            ax.annotate(n, xy=pos[n], xytext=(0, 7), textcoords="offset points",
                        ha="center", fontsize=LABEL * FONT_SCALE * 0.44,
                        fontweight="bold",
                        color=C_TARGET if is_tgt else "#212529", zorder=6)

    ax.set_title(f"Complete subnetwork — {drug}\n"
                 f"{n_pool} candidate proteins, {sub.number_of_edges()} "
                 f"protein–protein edges, {len(comps)} components; "
                 f"{len(isolated)} proteins without an edge not shown",
                 fontweight="bold", fontsize=TITLE * FONT_SCALE * 0.8, pad=8)
    ax.set_xticks([])
    ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_visible(False)
    ax.margins(0.05)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--analysis_root", required=True)
    ap.add_argument("--drug", action="append", required=True)
    ap.add_argument("--case_drug", required=True)
    ap.add_argument("--output_dir", required=True)
    ap.add_argument("--figures_only", action="store_true",
                    help="redraw PNG/SVG without overwriting source tables")
    ap.add_argument("--excluded_drug", action="append", default=None,
                    help="accepted for CLI compatibility; excluded-cohort tables "
                         "are no longer part of the supplementary workbook")
    ap.add_argument("--top_n", type=int, default=10)
    ap.add_argument("--skip_complete_subnetworks", action="store_true",
                    help="skip the Fig. S4 layouts when only Fig. 4 "
                         "and supplementary statistics need regeneration")
    args = ap.parse_args()

    root, out = Path(args.analysis_root), Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)

    a = load_targets(root, args.drug)
    compound_auc = load_compound_auc(root, args.drug)
    print(f"[Info] {len(a)} annotated targets across {a['Drug'].nunique()} compounds; "
          f"candidate pools {a['N_Candidates'].min()}–{a['N_Candidates'].max()}")
    print(f"[Info] compound-level ROC AUC available for {len(compound_auc)} compounds")

    case = args.case_drug
    cdir = root / case if (root / case).exists() else root
    edges = pd.read_csv(cdir / f"{case}_Core_Subnetwork_Edges.csv")
    ranks = pd.read_csv(cdir / f"{case}_Candidates_Rank.csv")

    set_theme()
    fig = plt.figure(figsize=(20.5, 7.6))
    gs = fig.add_gridspec(1, 3, width_ratios=[1.25, 1.0, 1.05], wspace=0.30,
                          left=0.135, right=0.985, top=0.90, bottom=0.155)
    main_axes = [fig.add_subplot(gs[0, i]) for i in range(3)]
    panel_shift(main_axes[0], a)
    panel_axes(main_axes[1], ranks, case, args.top_n)
    panel_network(main_axes[2], edges, ranks, case)
    sns.despine(fig=fig, offset=4)
    add_panel_labels(fig, main_axes, "abc")
    fig.savefig(out / "Fig4_inhouse_itsa.png", dpi=DPI, bbox_inches="tight")
    fig.savefig(out / "Fig4_inhouse_itsa.svg", bbox_inches="tight")
    plt.close(fig)

    # ---- supplementary: the complete subnetwork behind each core figure ----
    net_drugs = [d for d in args.drug
                 if (root / d / f"{d}_Subnetwork_Nodes.csv").exists()
                 or (root / f"{d}_Subnetwork_Nodes.csv").exists()]
    if net_drugs and not args.skip_complete_subnetworks:
        ncol = 2
        nrow = int(np.ceil(len(net_drugs) / ncol))
        fig2, axes = plt.subplots(nrow, ncol, figsize=(11.0 * ncol, 8.4 * nrow),
                                  squeeze=False)
        for ax, d in zip(axes.ravel(), net_drugs):
            dd = root / d if (root / d).exists() else root
            panel_full_network(ax, pd.read_csv(dd / f"{d}_Subnetwork_Nodes.csv"),
                               pd.read_csv(dd / f"{d}_Subnetwork_Edges.csv"),
                               d, args.top_n)
        for ax in axes.ravel()[len(net_drugs):]:
            ax.axis("off")
        fig2.tight_layout()
        add_panel_labels(fig2, axes.ravel()[:len(net_drugs)],
                         "abcdef"[:len(net_drugs)])
        fig2.savefig(out / "FigS4_complete_subnetworks.png",
                     dpi=DPI, bbox_inches="tight")
        fig2.savefig(out / "FigS4_complete_subnetworks.svg",
                     bbox_inches="tight")
        plt.close(fig2)
        print(f"[Info] complete subnetworks drawn for {len(net_drugs)} compounds")

    # ---- tables ----
    if args.figures_only:
        print(f"[Success] Figure 4 and S4 redrawn; source tables unchanged: {out}")
        return
    write_supp_tables(out / FILENAMES[4], inhouse_tables(
        a, compound_auc, root / "Unified_Compound_Metadata.csv"))
    retire_previous_tables(out, 4)

    print(f"\n[Success] outputs written to {out}")
    for f in sorted(out.iterdir()):
        print("   ", f.name)


if __name__ == "__main__":
    main()
