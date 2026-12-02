#!/usr/bin/env python3
"""Figure 6: Public TIDPC web platform workflow demonstrated with pristimerin.

Composes four unedited, cleanly cropped interface screenshots captured from the
live TIDPC web platform analysing the pristimerin HepG2 lysate iTSA profile
(20 uM) under the hepatocellular carcinoma (EFO_0000182) disease context.

Outputs:
  - results/figures/fig6/Fig6_web_platform.{svg,png,tiff}
  - artifacts/fig6_web_platform_qa/Fig6_web_platform.{pdf,alignment.json,alignment.svg}
"""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Rectangle
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
FIG6_DIR = ROOT / "results/figures/fig6"
QA_DIR = ROOT / "artifacts/fig6_web_platform_qa"
SRC_DIR = QA_DIR / "sources"

sys.path.insert(0, str(Path(__file__).resolve().parent))
import figure_palette as colors  # noqa: E402

SKILL_SCRIPTS = Path.home() / ".gemini/config/plugins/nature-skills/skills/nature-figure/scripts"
if SKILL_SCRIPTS.is_dir():
    sys.path.insert(0, str(SKILL_SCRIPTS))
from audit_panel_alignment import require_matplotlib_panel_alignment  # noqa: E402


def load_crop(filename: str, box: tuple[int, int, int, int]) -> tuple[np.ndarray, tuple[float, float, float]]:
    """Load screenshot, apply pixel-exact crop, and sample seamless edge backdrop colour."""
    path = SRC_DIR / filename
    if not path.is_file():
        raise FileNotFoundError(f"Missing screenshot source: {path}")
    with Image.open(path) as im:
        cropped = im.convert("RGB").crop(box)
        arr = np.asarray(cropped)
    # Sample top-left / bottom-left border pixels to obtain seamless viewport fill
    border = np.vstack([arr[0, :20], arr[-1, :20], arr[:20, 0], arr[:20, -1]])
    med_rgb = np.median(border, axis=0) / 255.0
    return arr, (float(med_rgb[0]), float(med_rgb[1]), float(med_rgb[2]))


def draw_panel_image(
    ax: plt.Axes,
    arr: np.ndarray,
    bg_rgb: tuple[float, float, float],
    letter: str,
    title: str,
    highlight_box_px: tuple[int, int, int, int] | None = None,
    pad_px: int = 0,
) -> None:
    """Render cropped UI screenshot inside a framed, distortion-free axes viewport."""
    h, w, _ = arr.shape
    ax.set_facecolor(bg_rgb)
    ax.imshow(arr, interpolation="lanczos", aspect="equal", origin="upper", zorder=2)

    # Preserve 1:1 image aspect ratio while keeping GridSpec axes box exact for alignment
    ax.set_adjustable("datalim")
    ax.set_xlim(-pad_px, w + pad_px)
    ax.set_ylim(h + pad_px, -pad_px)
    ax.set_anchor("C")
    ax.set_xticks([])
    ax.set_yticks([])

    if highlight_box_px is not None:
        x0, y0, x1, y1 = highlight_box_px
        ax.add_patch(
            Rectangle(
                (x0, y0),
                x1 - x0,
                y1 - y0,
                facecolor="none",
                edgecolor=colors.TARGET,
                linewidth=1.15,
                zorder=6,
            )
        )

    for spine in ax.spines.values():
        spine.set_visible(True)
        spine.set_edgecolor("#C5D2D9")
        spine.set_linewidth(0.8)

    # Panel letter attached directly to Axes for render-time panel alignment auditing
    ax.text(
        0.0,
        1.032,
        letter,
        transform=ax.transAxes,
        fontsize=9.0,
        fontweight="bold",
        ha="left",
        va="bottom",
        color=colors.INK,
    )
    ax.text(
        0.052,
        1.034,
        title,
        transform=ax.transAxes,
        fontsize=6.9,
        fontweight="bold",
        ha="left",
        va="bottom",
        color=colors.INK,
    )


def draw_workflow_ribbon(fig: plt.Figure) -> None:
    """Draw a sleek four-step vector workflow banner across the top of the figure."""
    ax = fig.add_axes([0.025, 0.912, 0.950, 0.078])
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    steps = [
        ("1", "Upload table & disease"),
        ("2", "Map columns & cutoffs"),
        ("3", "Prioritised shortlist"),
        ("4", "Evidence network"),
    ]
    n_steps = len(steps)
    margin = 0.012
    pill_w = 0.214
    gap = (1.0 - 2.0 * margin - n_steps * pill_w) / (n_steps - 1)
    y_bot, pill_h = 0.44, 0.46
    y_mid = y_bot + 0.5 * pill_h

    for i, (num, label) in enumerate(steps):
        x0 = margin + i * (pill_w + gap)
        ax.add_patch(
            FancyBboxPatch(
                (x0, y_bot),
                pill_w,
                pill_h,
                boxstyle="round,pad=0.008,rounding_size=0.018",
                facecolor=colors.TIDPC_LIGHT,
                edgecolor=colors.TIDPC,
                linewidth=0.75,
                zorder=2,
            )
        )
        cx = x0 + 0.024
        ax.plot(cx, y_mid, marker="o", ms=10.5, color=colors.TIDPC, zorder=3)
        ax.text(
            cx,
            y_mid - 0.015,
            num,
            fontsize=6.0,
            fontweight="bold",
            color="white",
            ha="center",
            va="center",
            zorder=4,
        )
        ax.text(
            x0 + 0.048,
            y_mid - 0.008,
            label,
            fontsize=6.2,
            fontweight="bold",
            color=colors.INK,
            ha="left",
            va="center",
            zorder=4,
        )

        if i < n_steps - 1:
            ax.annotate(
                "",
                xy=(x0 + pill_w + gap - 0.006, y_mid),
                xytext=(x0 + pill_w + 0.006, y_mid),
                arrowprops=dict(arrowstyle="-|>", color=colors.TIDPC, lw=1.0, mutation_scale=8.5),
                zorder=4,
            )

    # Concise subtitle documenting the live pristimerin case study
    ax.text(
        0.5,
        0.08,
        "Live case demonstration: pristimerin HepG2 lysate iTSA profile (20 μM) analysed under hepatocellular carcinoma (EFO_0000182)",
        fontsize=6.1,
        color="#4B5963",
        ha="center",
        va="bottom",
    )


def main() -> None:
    FIG6_DIR.mkdir(parents=True, exist_ok=True)
    QA_DIR.mkdir(parents=True, exist_ok=True)

    # Pixel-exact, continuous unedited crops (omitting empty sidebar, admin link & temp filename)
    img_a, bg_a = load_crop("step1_table_disease.jpg", (228, 228, 974, 1020))     # 746 x 792
    img_b, bg_b = load_crop("step2_map_columns.jpg", (4, 4, 1020, 922))           # 1016 x 918
    img_c, bg_c = load_crop("step3_ranking_table.jpg", (14, 284, 866, 1022))      # 852 x 738
    img_d, bg_d = load_crop("step4_network_akr1c3.jpg", (6, 90, 837, 1022))       # 831 x 932

    # In img_c (cropped at x=14, y=284), Row 9 (AKR1C3) spans original y=938..978, x=42..824
    akr1c3_row_box = (42 - 14, 938 - 284, 824 - 14, 978 - 284)

    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "Liberation Sans", "DejaVu Sans", "sans-serif"],
            "font.size": 6.5,
            "text.color": colors.INK,
            "svg.fonttype": "none",
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "savefig.facecolor": "white",
        }
    )

    fig = plt.figure(figsize=(183 / 25.4, 184 / 25.4), dpi=300)
    gs = fig.add_gridspec(
        2,
        2,
        left=0.025,
        right=0.975,
        bottom=0.018,
        top=0.872,
        wspace=0.075,
        hspace=0.135,
        height_ratios=[1.0, 1.06],
    )

    ax_a = fig.add_subplot(gs[0, 0])
    ax_b = fig.add_subplot(gs[0, 1])
    ax_c = fig.add_subplot(gs[1, 0])
    ax_d = fig.add_subplot(gs[1, 1])

    draw_panel_image(ax_a, img_a, bg_a, "a", "Input preview and disease ontology search", pad_px=8)
    draw_panel_image(ax_b, img_b, bg_b, "b", "Automatic column mapping and cutoffs", pad_px=16)
    draw_panel_image(
        ax_c,
        img_c,
        bg_c,
        "c",
        "Summary metrics and ranked top-ten shortlist",
        highlight_box_px=akr1c3_row_box,
        pad_px=6,
    )
    draw_panel_image(ax_d, img_d, bg_d, "d", "Interactive evidence network (AKR1C3 focused)", pad_px=16)

    draw_workflow_ribbon(fig)
    fig.canvas.draw()

    # Subtle directional connectors in the horizontal centre gutter (a -> b, c -> d)
    for left_ax, right_ax in [(ax_a, ax_b), (ax_c, ax_d)]:
        pl = left_ax.get_position()
        pr = right_ax.get_position()
        ym = 0.5 * (pl.y0 + pl.y1)
        fig.add_artist(
            plt.Annotation(
                "",
                xy=(pr.x0 - 0.004, ym),
                xytext=(pl.x1 + 0.004, ym),
                xycoords="figure fraction",
                textcoords="figure fraction",
                arrowprops=dict(arrowstyle="-|>", color=colors.TIDPC, lw=1.1, mutation_scale=9.0),
            )
        )

    # Mandatory render-time panel alignment gate (exclude decorative top workflow bar)
    workflow_ax = [ax for ax in fig.axes if ax not in (ax_a, ax_b, ax_c, ax_d)]
    require_matplotlib_panel_alignment(
        fig,
        axes=[ax_a, ax_b, ax_c, ax_d],
        panel_ids=["a", "b", "c", "d"],
        exclude_axes=workflow_ax,
        json_out=str(QA_DIR / "Fig6_web_platform.alignment.json"),
        overlay_svg=str(QA_DIR / "Fig6_web_platform.alignment.svg"),
        tolerance_pt=1.5,
        gutter_tolerance_pt=1.5,
        require_panel_labels=True,
        strict=True,
    )

    out_stem = FIG6_DIR / "Fig6_web_platform"
    svg_path = out_stem.with_suffix(".svg")
    png_path = out_stem.with_suffix(".png")
    tiff_path = out_stem.with_suffix(".tiff")
    qa_pdf_path = QA_DIR / "Fig6_web_platform.pdf"

    fig.savefig(svg_path, facecolor="white")
    fig.savefig(png_path, dpi=600, facecolor="white")
    fig.savefig(qa_pdf_path, facecolor="white")
    plt.close(fig)

    with Image.open(png_path) as im:
        im.convert("RGB").save(tiff_path, format="TIFF", compression="tiff_lzw", dpi=(600, 600))

    print(f"[Info] Saved {svg_path.name}, {png_path.name}, {tiff_path.name}")


if __name__ == "__main__":
    main()
