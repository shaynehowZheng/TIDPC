#!/usr/bin/env python3
"""Create the publication workflow schematic for TIDPC (Fig. 1).

The figure is intentionally data-light: it explains the analytical contract,
the two evidence axes, and the scope of the completed evaluation. Quantitative
effect sizes remain in the dedicated Results figures.

Outputs are written as editable SVG and 600-dpi PNG files.
"""

from __future__ import annotations

import argparse
import json
import xml.etree.ElementTree as ET
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch, Rectangle

if __package__:
    from . import figure_palette as colors
else:
    import figure_palette as colors

# Final double-column dimensions (Nature-family convention).
WIDTH_MM = 183.0
HEIGHT_MM = 94.2
MM_PER_INCH = 25.4
DPI = 600

# Figure 1 macaron palette: separate pastel marks from darker readable titles.
# These local presentation colours do not change other manuscript figures.
TIDPC = colors.TIDPC
TIDPC_TITLE = "#347D78"
TIDPC_ACCENT = "#78B6AE"
TIDPC_LIGHT = "#E0F1EC"
TIDPC_ROW = "#CBE5DF"
THERMAL = "#CF8B82"
THERMAL_LIGHT = "#F9E5E1"
THERMAL_TITLE = "#96564F"
NETWORK = "#83A5C5"
NETWORK_LIGHT = "#E5EFF8"
NETWORK_TITLE = "#466B8D"
LAVENDER = "#AE9ABD"
LAVENDER_LIGHT = "#EEE7F5"
LAVENDER_TITLE = "#736080"
EVALUATION_LIGHT = "#F7F9FA"
EVALUATION_BORDER = "#8DBDB3"
EVALUATION_ACCENT = "#4E958A"
INK = "#27313A"
MID = "#59636E"
LIGHT = "#DFE5E9"
PALE = "#F7F9FA"
WHITE = "#FFFFFF"


def set_theme() -> None:
    matplotlib.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Liberation Sans", "DejaVu Sans", "sans-serif"],
        "font.size": 6.2,
        "axes.linewidth": 0.7,
        "lines.linewidth": 1.0,
        "figure.facecolor": WHITE,
        "savefig.facecolor": WHITE,
        "savefig.dpi": DPI,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "svg.fonttype": "none",
    })


def rounded_box(ax, x, y, w, h, face=WHITE, edge=LIGHT, lw=0.8,
                radius=1.7, zorder=1):
    patch = FancyBboxPatch(
        (x, y), w, h,
        boxstyle=f"round,pad=0.35,rounding_size={radius}",
        facecolor=face, edgecolor=edge, linewidth=lw, zorder=zorder,
    )
    ax.add_patch(patch)
    return patch


def flow_arrow(ax, start, end, color=TIDPC, lw=1.0, zorder=10):
    arrow = FancyArrowPatch(
        start, end, arrowstyle="-|>", mutation_scale=8.5,
        linewidth=lw, color=color, shrinkA=0, shrinkB=0, zorder=zorder,
    )
    ax.add_patch(arrow)
    return arrow


def module_heading(ax, x, y, w, title, accent, title_color=INK):
    """Draw a centered module heading with a restrained reference-style frame."""
    rounded_box(ax, x, y, w, 5.2, face=WHITE, edge=accent, lw=0.75,
                radius=1.1, zorder=6)
    ax.text(x + w / 2, y + 2.6, title, fontsize=6.5, fontweight="bold",
            color=title_color, ha="center", va="center", zorder=7)


def draw_thermal_input(ax):
    x, y, w, h = 3.0, 45.0, 34.0, 27.0
    rounded_box(ax, x, y, w, h, face=THERMAL_LIGHT, edge=THERMAL)
    ax.text(x + 2.4, y + h - 2.8, "Thermal proteomics", fontsize=6.6,
            fontweight="bold", color=THERMAL_TITLE, ha="left", va="top")
    ax.text(x + 2.4, y + h - 6.5, "TPP / PISA / iTSA", fontsize=5.2,
            color=MID, ha="left", va="top")

    # A compact thermal-response glyph; curves are illustrative, not data.
    x0, x1 = x + 2.7, x + 16.5
    y0, y1 = y + 3.5, y + 15.2
    ax.plot([x0, x0, x1], [y1, y0, y0], color=MID, lw=0.55, zorder=4)
    t = np.linspace(0, 1, 80)
    for midpoint, color, style in [(0.47, THERMAL, "-"), (0.61, MID, "--")]:
        frac = 1.0 / (1.0 + np.exp((t - midpoint) * 13.0))
        ax.plot(x0 + t * (x1 - x0), y0 + frac * (y1 - y0), color=color,
                lw=1.1, linestyle=style, zorder=5)
    ax.text((x0 + x1) / 2, y0 - 1.2, "temperature", fontsize=5.0,
            color=MID, ha="center", va="top")

    # Candidate list and evidence strength.
    list_x = x + 17.9
    for i, frac in enumerate((0.88, 0.63, 0.41, 0.24)):
        yy = y + 14.6 - i * 2.75
        ax.add_patch(Circle((list_x, yy), 0.65, facecolor=THERMAL,
                            edgecolor=WHITE, linewidth=0.5, zorder=5))
        ax.plot([list_x + 1.6, list_x + 10.2], [yy, yy], color=WHITE,
                lw=2.2, solid_capstyle="round", zorder=4)
        ax.plot([list_x + 1.6, list_x + 1.6 + 8.6 * frac], [yy, yy],
                color=THERMAL, lw=2.2, solid_capstyle="round", zorder=5)
    ax.text(list_x - 0.8, y + 2.0, "responsive proteins\n+ thermal evidence",
            fontsize=5.0, color=INK, ha="left", va="center",
            linespacing=0.95)


def draw_disease_input(ax):
    x, y, w, h = 3.0, 32.0, 34.0, 10.8
    rounded_box(ax, x, y, w, h, face=NETWORK_LIGHT, edge=NETWORK)
    ax.add_patch(Circle((x + 4.7, y + 5.4), 3.0, facecolor=NETWORK,
                        edgecolor=WHITE, linewidth=0.8, zorder=4))
    ax.text(x + 4.7, y + 5.4, "D", fontsize=7.2, fontweight="bold",
            color=INK, ha="center", va="center", zorder=5)
    ax.text(x + 9.2, y + 7.1, "Specified disease context", fontsize=5.7,
            fontweight="bold", color=INK, ha="left", va="center")
    ax.text(x + 9.2, y + 3.5, "sets the prioritisation context", fontsize=5.0,
            color=MID, ha="left", va="center", linespacing=0.95)


def draw_contextual_network(ax):
    x, y, w, h = 42.0, 32.0, 39.0, 40.0
    rounded_box(ax, x, y, w, h, face=LAVENDER_LIGHT, edge=LAVENDER)
    ax.text(x + w / 2, y + h - 3.0,
            "Disease-contextualised\ncandidate network", fontsize=6.0,
            fontweight="bold", color=LAVENDER_TITLE, ha="center", va="center",
            linespacing=1.12)
    ax.text(x + w / 2, y + h - 8.2, "From OptimusKG", fontsize=5.0,
            color=MID, ha="center", va="center")
    ax.text(x + w / 2, y + h - 11.0,
            "PPI + disease–protein associations", fontsize=5.0,
            color=MID, ha="center", va="center")

    disease = (x + 7.0, y + 16.5)
    proteins = {
        "P1": (x + 17.0, y + 23.8),
        "P2": (x + 28.0, y + 24.8),
        "P3": (x + 32.0, y + 16.5),
        "P4": (x + 26.0, y + 10.0),
        "P5": (x + 15.0, y + 10.8),
        "P6": (x + 22.0, y + 16.5),
    }

    ppi_edges = [
        ("P1", "P2"), ("P1", "P6"), ("P1", "P5"),
        ("P2", "P6"), ("P2", "P3"), ("P6", "P3"),
        ("P6", "P4"), ("P6", "P5"), ("P3", "P4"),
        ("P4", "P5"),
    ]
    for a, b in ppi_edges:
        ax.plot([proteins[a][0], proteins[b][0]],
                [proteins[a][1], proteins[b][1]], color="#9AA5AD",
                lw=0.9, zorder=2)
    for target in ("P1", "P6", "P5"):
        ax.plot([disease[0], proteins[target][0]],
                [disease[1], proteins[target][1]], color=NETWORK,
                lw=1.0, linestyle=(0, (2.2, 1.6)), zorder=2)

    ax.add_patch(Circle(disease, 3.2, facecolor=NETWORK, edgecolor=WHITE,
                        linewidth=0.8, zorder=5))
    ax.text(*disease, "D", fontsize=7.0, fontweight="bold", color=INK,
            ha="center", va="center", zorder=6)

    for name, pos in proteins.items():
        ax.add_patch(Circle(pos, 2.4,
                            facecolor=THERMAL_LIGHT,
                            edgecolor=THERMAL,
                            linewidth=1.0, zorder=5))

    # All protein nodes belong to the thermal candidate pool.
    ax.add_patch(Circle((x + 4.5, y + 4.8), 0.8, facecolor=THERMAL_LIGHT,
                        edgecolor=THERMAL, linewidth=0.8, zorder=5))
    ax.text(x + 7.0, y + 4.8, "Candidate protein", fontsize=5.0, color=MID,
            ha="left", va="center")
    ax.add_patch(Circle((x + 27.0, y + 4.8), 1.15, facecolor=NETWORK,
                        edgecolor=WHITE, linewidth=0.5, zorder=5))
    ax.text(x + 27.0, y + 4.8, "D", fontsize=5.0, fontweight="bold",
            color=INK, ha="center", va="center", zorder=6)
    ax.text(x + 29.0, y + 4.8, "Disease", fontsize=5.0, color=MID,
            ha="left", va="center")
    ax.plot([x + 3.0, x + 6.0], [y + 2.0, y + 2.0], color="#9AA5AD", lw=1.0)
    ax.text(x + 7.0, y + 2.0, "PPI", fontsize=5.0, color=MID,
            ha="left", va="center")
    ax.plot([x + 14.0, x + 17.0], [y + 2.0, y + 2.0], color=NETWORK,
            lw=1.0, linestyle=(0, (2.2, 1.6)))
    ax.text(x + 18.0, y + 2.0, "Disease–protein", fontsize=5.0, color=MID,
            ha="left", va="center")


def evidence_box(ax, x, y, w, h, color, face, title, line1, line2,
                 bar_fractions, title_color):
    rounded_box(ax, x, y, w, h, face=face, edge=color, lw=0.85)
    ax.add_patch(Rectangle((x, y), 1.2, h, facecolor=color, edgecolor="none",
                           zorder=3))
    ax.text(x + 2.8, y + h - 3.5, title, fontsize=5.9, fontweight="bold",
            color=title_color, ha="left", va="top", linespacing=1.0)
    ax.text(x + 2.8, y + h - 11.0, line1, fontsize=5.0, color=INK,
            ha="left", va="top", linespacing=1.05)
    for i, frac in enumerate(bar_fractions):
        yy = y + 8.0 + i * 3.6
        ax.plot([x + 3.0, x + w - 2.8], [yy, yy], color=WHITE,
                lw=2.0, solid_capstyle="round", zorder=3)
        ax.plot([x + 3.0, x + 3.0 + (w - 5.8) * frac], [yy, yy],
                color=color, lw=2.0, solid_capstyle="round", zorder=4)
    ax.text(x + 2.8, y + 2.7, line2, fontsize=5.0, color=MID,
            ha="left", va="bottom", linespacing=1.0)


def draw_evidence_integration(ax):
    evidence_box(
        ax, 86.0, 44.0, 19.5, 28.0, THERMAL, THERMAL_LIGHT,
        "Thermal\nevidence", r"$-\log_{10}$(BH-adj. $P$)" + "\nMin–max → $s_{\mathrm{t}}$",
        "Benjamini–Hochberg\nadjusted $P$ values", (0.68, 0.92), THERMAL_TITLE,
    )
    evidence_box(
        ax, 107.0, 44.0, 20.0, 28.0, NETWORK, NETWORK_LIGHT,
        "Network\nevidence", "ln(1 + 1000π)\nMin–max → $s_{\mathrm{d}}$",
        "Weighted PageRank\nprobability: π", (0.55, 0.86), NETWORK_TITLE,
    )

    # Explicitly retain the current, unfitted fusion rule.
    rounded_box(ax, 91.0, 32.0, 31.0, 5.5, face=TIDPC, edge=TIDPC, radius=1.3)
    ax.text(106.5, 34.75, r"$\mathrm{TIDPC} = 0.5s_{\mathrm{t}} + 0.5s_{\mathrm{d}}$", fontsize=6.0,
            fontweight="bold", color=WHITE, ha="center", va="center")
    flow_arrow(ax, (95.8, 43.6), (100.5, 37.8), color=THERMAL, lw=0.8)
    flow_arrow(ax, (117.2, 43.6), (112.5, 37.8), color=NETWORK, lw=0.8)


def draw_ranked_output(ax):
    x, y, w, h = 132.0, 32.0, 49.0, 40.0
    rounded_box(ax, x, y, w, h, face=TIDPC_LIGHT, edge=TIDPC_ACCENT, lw=0.95)
    ax.text(x + w / 2, y + h - 4.0, "Prioritised candidate list",
            fontsize=6.3, fontweight="bold", color=TIDPC_TITLE,
            ha="center", va="center")
    ax.text(x + 4.0, y + h - 9.0, "Rank", fontsize=5.0, fontweight="bold",
            color=MID, ha="center", va="center")
    ax.text(x + 10.0, y + h - 9.0, "Candidate", fontsize=5.0,
            fontweight="bold", color=MID, ha="left", va="center")
    ax.text(x + 31.4, y + h - 9.0, "evidence components", fontsize=5.0,
            fontweight="bold", color=MID, ha="center", va="center")

    rows = [
        ("1", "Protein A", 0.82, 0.95),
        ("2", "Protein B", 0.97, 0.66),
        ("3", "Protein C", 0.58, 0.87),
        ("4", "Protein D", 0.75, 0.55),
    ]
    for i, (rank, name, thermal_frac, network_frac) in enumerate(rows):
        yy = y + h - 14.0 - i * 5.0
        if i == 0:
            ax.add_patch(Rectangle((x + 1.5, yy - 2.2), w - 3.0, 4.4,
                                   facecolor=TIDPC_ROW, edgecolor="none", zorder=2))
        ax.text(x + 4.0, yy, rank, fontsize=5.3, fontweight="bold",
                color=TIDPC, ha="center", va="center", zorder=4)
        ax.text(x + 10.0, yy, name, fontsize=5.2, color=INK,
                ha="left", va="center", zorder=4)
        bx = x + 22.5
        bar_width = 20.5
        ax.plot([bx, bx + bar_width], [yy + 0.9, yy + 0.9], color=LIGHT,
                lw=1.8, solid_capstyle="round", zorder=3)
        ax.plot([bx, bx + bar_width * thermal_frac], [yy + 0.9, yy + 0.9],
                color=THERMAL, lw=1.8, solid_capstyle="round", zorder=4)
        ax.plot([bx, bx + bar_width], [yy - 1.1, yy - 1.1], color=LIGHT,
                lw=1.8, solid_capstyle="round", zorder=3)
        ax.plot([bx, bx + bar_width * network_frac], [yy - 1.1, yy - 1.1],
                color=NETWORK, lw=1.8, solid_capstyle="round", zorder=4)

    ax.plot([x + 19.6, x + 23.1], [y + 7.0, y + 7.0], color=THERMAL,
            lw=1.8, solid_capstyle="round")
    ax.text(x + 23.9, y + 7.0, "thermal", fontsize=5.0, color=MID,
            ha="left", va="center")
    ax.plot([x + 33.6, x + 37.1], [y + 7.0, y + 7.0], color=NETWORK,
            lw=1.8, solid_capstyle="round")
    ax.text(x + 37.9, y + 7.0, "network", fontsize=5.0, color=MID,
            ha="left", va="center")
    ax.text(x + w / 2, y + 2.9, "Target-engagement validation",
            fontsize=5.0, color=INK, ha="center", va="center")


def evidence_column(ax, x, title, first, second):
    width, y = 43.3, -2.2
    rounded_box(ax, x, y, width, 28.2, face=EVALUATION_LIGHT,
                edge=EVALUATION_BORDER, lw=0.75, radius=1.5)
    ax.text(x+width/2, 22.5, title, fontsize=6.1, fontweight='bold',
            color=INK, ha='center', va='center', linespacing=1.4)
    for top, (heading, lines) in [(16, first), (5.5, second)]:
        ax.text(x+2.5, top, heading, fontsize=5.8, fontweight='bold',
                color=TIDPC_TITLE, ha='left', va='center')
        for i, line in enumerate(lines):
            ax.text(x+2.5, top-4.3-i*3.8, line,
                    fontsize=5.5 if line.startswith('Thermal + PPI') else (5.0 if len(line) > 36 else 5.5),
                    color=INK, ha='left', va='center')
    ax.plot([x+2.5,x+width-2.5],[8.6,8.6],color='#DFE5E9',lw=.55)


def draw_evaluation_band(ax):
    evidence_column(ax, 2.5, 'Evaluation 1\nPublic-data benchmarking',
        ('Thermal and network baselines', [
            'AUROC · Hit@K · Recall@K']),
        ('Published workflow comparison', [
            'TIDPC vs Cell Painting–PISA']))
    evidence_column(ax, 47.4, 'Evaluation 2\nDisease-context contribution',
        ('Disease-layer ablation', [
            'Thermal + PPI vs Thermal + PPI + disease']),
        ('Random-disease controls', [
            'Assigned vs random diseases']))
    evidence_column(ax, 92.3, 'Evaluation 3\nIn-house case studies',
        ('Annotated-target prioritisation', [
            '7 tested / 6 evaluable compounds']),
        ('Candidate off-target nomination', [
            'Bireociclib: GSK3A, CAMK2D']))
    evidence_column(ax, 137.2, 'Application\nPristimerin target nomination',
        ('Thermal-proteome prioritisation', [
            '98 candidates → top 10']),
        ('AKR1C3 follow-up', [
            'CETSA validation · Docking and MD support']))


def build_figure():
    set_theme()
    fig = plt.figure(figsize=(WIDTH_MM / MM_PER_INCH, HEIGHT_MM / MM_PER_INCH))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, WIDTH_MM)
    ax.set_ylim(-5.2, 89)
    ax.axis("off")

    ax.text(WIDTH_MM / 2, 85.5,
            "TIDPC workflow for disease-aware prioritisation of thermal proteomics hits",
            fontsize=9.3, fontweight="bold", color=TIDPC_TITLE, ha="center", va="top")

    module_heading(ax, 3.0, 75.0, 34.0, "Inputs", THERMAL)
    module_heading(ax, 42.0, 75.0, 39.0, "Contextual network", LAVENDER, LAVENDER_TITLE)
    module_heading(ax, 86.0, 75.0, 41.0, "Evidence integration", TIDPC_ACCENT)
    module_heading(ax, 132.0, 75.0, 49.0, "Prioritised output", TIDPC_ACCENT)

    draw_thermal_input(ax)
    draw_disease_input(ax)
    draw_contextual_network(ax)
    draw_evidence_integration(ax)
    draw_ranked_output(ax)
    draw_evaluation_band(ax)

    # Main workflow arrows. The two inputs independently enter the same graph.
    flow_arrow(ax, (37.4, 58.5), (41.4, 55.5), color=THERMAL)
    flow_arrow(ax, (37.4, 37.5), (41.4, 43.0), color=NETWORK)
    flow_arrow(ax, (81.4, 52.0), (85.4, 52.0), color=TIDPC)
    flow_arrow(ax, (122.5, 34.75), (131.4, 34.75), color=TIDPC)

    return fig


def save_outputs(fig, output_dir: Path, stem: str) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    base = output_dir / stem
    fig.savefig(base.with_suffix(".svg"))
    fig.savefig(base.with_suffix(".png"), dpi=DPI)
    fig.savefig(base.with_suffix(".pdf"))
    for suffix in (".svg", ".png"):
        print(f"[Info] wrote {base.with_suffix(suffix)}")
    root = ET.parse(base.with_suffix(".svg")).getroot()
    ns = {"s": "http://www.w3.org/2000/svg"}
    images = root.findall(".//s:image", ns)
    assert not images, "The SVG must contain only vector objects."
    qa = {
        "editable_text_objects": len(root.findall(".//s:text", ns)),
        "embedded_images": len(images),
        "dimensions_mm": [WIDTH_MM, HEIGHT_MM],
        "source": "Style and structure adapted from the original framework figure",
        "data_role": "Conceptual curves, network and bars; no experimental data generated",
        "changes": ["Macaron backgrounds with darker title colours", "Lavender network panel",
                    "Two-task evaluation cards with explicit comparisons and target examples", "Disease node legend",
                    "OptimusKG source attribution",
                    "Candidate-only protein network", "Accurate log transforms",
                    "Fusion-to-output arrow", "CETSA and evaluable-compound updates"],
        "export_contract": "User requested editable SVG; PNG supplied for inspection. PDF and TIFF checks in the generic validator are outside this delivery scope."
    }
    base.with_suffix(".qa.json").write_text(json.dumps(qa, indent=2), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output_dir", type=Path, default=Path("results/figures/fig1"),
        help="output directory (default: results/figures/fig1)",
    )
    parser.add_argument(
        "--stem", default="Fig1_TIDPC_framework_compact",
        help="output filename stem",
    )
    args = parser.parse_args()

    fig = build_figure()
    save_outputs(fig, args.output_dir, args.stem)
    plt.close(fig)


if __name__ == "__main__":
    main()
