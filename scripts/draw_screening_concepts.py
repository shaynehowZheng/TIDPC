#!/usr/bin/env python3
# -*- coding: utf-8 -*-

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib.patches as patches
import numpy as np

FONT_FAMILY = ["Arial", "Liberation Sans", "DejaVu Sans"]
BASE_FONT = 19
LABEL_FONT = 21
TICK_FONT = 18
SVG_DPI = 300

SCRIPT_VERSION = "1.1-blue-palette"

# Blue scientific palette
DEFAULT_PRIMARY = "#2F75B5"
DEFAULT_SOFT = "#DCEAF7"
DEFAULT_MID = "#6FA8DC"
DEFAULT_DARK = "#1F4E79"
DEFAULT_NEUTRAL = "#EEF3F8"
DEFAULT_INACTIVE_EDGE = "#B8C9D9"


def _apply_style():
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": FONT_FAMILY,
            "font.size": BASE_FONT,
            "axes.labelsize": LABEL_FONT,
            "xtick.labelsize": TICK_FONT,
            "ytick.labelsize": TICK_FONT,
            "svg.fonttype": "none",
            "savefig.dpi": SVG_DPI,
        }
    )


def melting_curve(temperature, tm, slope, upper=1.0, lower=0.0):
    return lower + (upper - lower) / (
        1.0 + np.exp((temperature - tm) / slope)
    )


def draw_thermal_shift_concept(
    output="thermal_shift_concept.svg",
    control_color=DEFAULT_PRIMARY,
    treated_color=DEFAULT_PRIMARY,
    control_tm=50.0,
    treated_tm=58.0,
    control_slope=2.7,
    treated_slope=2.7,
    control_linestyle="--",
    treated_linestyle="-",
    linewidth=2.8,
    width=3.8,
    height=3.0,
    transparent=True,
):
    _apply_style()
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)

    temperature = np.linspace(30, 75, 500)
    control = melting_curve(temperature, control_tm, control_slope)
    treated = melting_curve(temperature, treated_tm, treated_slope)

    fig, ax = plt.subplots(figsize=(width, height))
    ax.plot(
        temperature,
        control,
        color=control_color,
        linestyle=control_linestyle,
        linewidth=linewidth,
        solid_capstyle="round",
        dash_capstyle="round",
    )
    ax.plot(
        temperature,
        treated,
        color=treated_color,
        linestyle=treated_linestyle,
        linewidth=linewidth,
        solid_capstyle="round",
        dash_capstyle="round",
    )

    ax.set_xlim(30, 75)
    ax.set_ylim(-0.03, 1.05)
    ax.set_xlabel("T (°C)", fontweight="bold", labelpad=8)
    ax.set_ylabel("Soluble\nfraction", fontweight="bold", labelpad=8)
    ax.set_xticks([])
    ax.set_yticks([0, 1])
    ax.set_yticklabels(["0", "1"])

    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_linewidth(1.8)
    ax.spines["bottom"].set_linewidth(1.8)

    ax.tick_params(axis="y", width=1.5, length=4, pad=2)
    ax.tick_params(axis="x", width=1.5, length=0)

    fig.tight_layout(pad=0.7)
    fig.savefig(
        output,
        format="svg",
        bbox_inches="tight",
        transparent=transparent,
    )
    plt.close(fig)
    return output


def draw_phenotypic_screening_plate(
    output="phenotypic_screening_plate.svg",
    base_color=DEFAULT_SOFT,
    hit_color=DEFAULT_PRIMARY,
    accent_color=DEFAULT_MID,
    neutral_color=DEFAULT_NEUTRAL,
    outline_color=DEFAULT_DARK,
    width=8.8,
    height=5.8,
    transparent=True,
):
    _apply_style()
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)

    rows = list("ABCDEFGH")
    cols = list(range(1, 13))
    strong_hits = {(1, 3), (2, 7), (4, 9), (6, 1), (7, 10)}
    medium_hits = {(0, 5), (3, 2), (5, 6), (6, 8)}

    fig, ax = plt.subplots(figsize=(width, height))
    ax.set_aspect("equal")
    ax.axis("off")

    left = 1.6
    bottom = 1.1
    dx = 1.0
    dy = 1.0
    radius = 0.32

    plate_width = dx * (len(cols) - 1) + 1.0
    plate_height = dy * (len(rows) - 1) + 1.0

    body = patches.FancyBboxPatch(
        (left - 0.65, bottom - 0.65),
        plate_width + 1.3,
        plate_height + 1.3,
        boxstyle="round,pad=0.05,rounding_size=0.22",
        facecolor="white",
        edgecolor=outline_color,
        linewidth=2.0,
    )
    ax.add_patch(body)

    top_band = patches.FancyBboxPatch(
        (left - 0.65, bottom + plate_height + 0.15),
        plate_width + 1.3,
        0.42,
        boxstyle="round,pad=0.02,rounding_size=0.12",
        facecolor=base_color,
        edgecolor=base_color,
        linewidth=0,
        alpha=0.9,
    )
    ax.add_patch(top_band)

    for r, row_label in enumerate(rows):
        for c, col_label in enumerate(cols):
            x = left + c * dx
            y = bottom + (len(rows) - 1 - r) * dy

            if (r, c) in strong_hits:
                fill = hit_color
                edge = outline_color
                alpha = 0.98
                lw = 1.2
            elif (r, c) in medium_hits:
                fill = accent_color
                edge = outline_color
                alpha = 0.95
                lw = 1.0
            else:
                fill = (
                    base_color
                    if (r + c) % 3 != 0
                    else neutral_color
                )
                edge = DEFAULT_INACTIVE_EDGE
                alpha = 1.0
                lw = 0.8

            circ = patches.Circle(
                (x, y),
                radius=radius,
                facecolor=fill,
                edgecolor=edge,
                linewidth=lw,
                alpha=alpha,
            )
            ax.add_patch(circ)

    for r, row_label in enumerate(rows):
        y = bottom + (len(rows) - 1 - r) * dy
        ax.text(
            left - 0.85,
            y,
            row_label,
            ha="center",
            va="center",
            fontweight="bold",
            color=outline_color,
        )

    for c, col_label in enumerate(cols):
        x = left + c * dx
        ax.text(
            x,
            bottom + plate_height + 0.9,
            str(col_label),
            ha="center",
            va="center",
            fontweight="bold",
            color=outline_color,
        )

    ax.text(
        left - 0.65,
        bottom - 1.05,
        "Phenotypic screening",
        ha="left",
        va="center",
        fontweight="bold",
        color=outline_color,
        fontsize=LABEL_FONT,
    )
    ax.text(
        left + 7.7,
        bottom - 1.05,
        "Active phenotypic hits",
        ha="center",
        va="center",
        color=outline_color,
        fontsize=BASE_FONT,
    )

    legend_y = bottom - 1.85
    legend_x0 = left + 4.2
    for i, (color, label) in enumerate(
        [
            (hit_color, "strong hit"),
            (accent_color, "moderate hit"),
            (base_color, "inactive / background"),
        ]
    ):
        x = legend_x0 + i * 3.25
        ax.add_patch(
            patches.Circle(
                (x, legend_y),
                radius=0.18,
                facecolor=color,
                edgecolor=outline_color,
                linewidth=0.8,
            )
        )
        ax.text(
            x + 0.35,
            legend_y,
            label,
            ha="left",
            va="center",
            fontsize=BASE_FONT,
            color=outline_color,
        )

    ax.set_xlim(0.0, left + plate_width + 1.0)
    ax.set_ylim(-1.7, bottom + plate_height + 1.8)

    fig.tight_layout(pad=0.35)
    fig.savefig(
        output,
        format="svg",
        bbox_inches="tight",
        transparent=transparent,
    )
    plt.close(fig)
    return output


def build_parser():
    parser = argparse.ArgumentParser(
        description=(
            "Draw conceptual figures for thermal proteomics "
            "and phenotypic screening."
        )
    )
    parser.add_argument(
        "--figure",
        choices=["thermal", "plate", "both"],
        default="both",
    )
    parser.add_argument("--output", default=None)
    parser.add_argument("--output-prefix", default="concept")

    parser.add_argument(
        "--control-color",
        default=DEFAULT_PRIMARY,
    )
    parser.add_argument(
        "--treated-color",
        default=DEFAULT_PRIMARY,
    )
    parser.add_argument(
        "--control-tm",
        type=float,
        default=50.0,
    )
    parser.add_argument(
        "--treated-tm",
        type=float,
        default=58.0,
    )
    parser.add_argument(
        "--control-slope",
        type=float,
        default=2.7,
    )
    parser.add_argument(
        "--treated-slope",
        type=float,
        default=2.7,
    )
    parser.add_argument(
        "--control-linestyle",
        default="--",
    )
    parser.add_argument(
        "--treated-linestyle",
        default="-",
    )
    parser.add_argument(
        "--linewidth",
        type=float,
        default=2.8,
    )

    parser.add_argument(
        "--plate-base-color",
        default=DEFAULT_SOFT,
    )
    parser.add_argument(
        "--plate-hit-color",
        default=DEFAULT_PRIMARY,
    )
    parser.add_argument(
        "--plate-accent-color",
        default=DEFAULT_MID,
    )
    parser.add_argument(
        "--plate-neutral-color",
        default=DEFAULT_NEUTRAL,
    )
    parser.add_argument(
        "--plate-outline-color",
        default=DEFAULT_DARK,
    )

    parser.add_argument(
        "--white-background",
        action="store_true",
    )
    return parser


def main():
    args = build_parser().parse_args()
    transparent = not args.white_background

    print(
        f"[draw_screening_concepts] "
        f"version: {SCRIPT_VERSION}"
    )

    if args.figure == "thermal":
        out = args.output or "thermal_shift_concept.svg"
        path = draw_thermal_shift_concept(
            output=out,
            control_color=args.control_color,
            treated_color=args.treated_color,
            control_tm=args.control_tm,
            treated_tm=args.treated_tm,
            control_slope=args.control_slope,
            treated_slope=args.treated_slope,
            control_linestyle=args.control_linestyle,
            treated_linestyle=args.treated_linestyle,
            linewidth=args.linewidth,
            transparent=transparent,
        )
        print(f"Saved: {path}")

    elif args.figure == "plate":
        out = args.output or "phenotypic_screening_plate.svg"
        path = draw_phenotypic_screening_plate(
            output=out,
            base_color=args.plate_base_color,
            hit_color=args.plate_hit_color,
            accent_color=args.plate_accent_color,
            neutral_color=args.plate_neutral_color,
            outline_color=args.plate_outline_color,
            transparent=transparent,
        )
        print(f"Saved: {path}")

    else:
        prefix = Path(args.output_prefix)
        thermal_path = prefix.with_name(
            prefix.name + "_thermal_shift"
        ).with_suffix(".svg")
        plate_path = prefix.with_name(
            prefix.name + "_phenotypic_screening_plate"
        ).with_suffix(".svg")

        draw_thermal_shift_concept(
            output=thermal_path,
            control_color=args.control_color,
            treated_color=args.treated_color,
            control_tm=args.control_tm,
            treated_tm=args.treated_tm,
            control_slope=args.control_slope,
            treated_slope=args.treated_slope,
            control_linestyle=args.control_linestyle,
            treated_linestyle=args.treated_linestyle,
            linewidth=args.linewidth,
            transparent=transparent,
        )
        draw_phenotypic_screening_plate(
            output=plate_path,
            base_color=args.plate_base_color,
            hit_color=args.plate_hit_color,
            accent_color=args.plate_accent_color,
            neutral_color=args.plate_neutral_color,
            outline_color=args.plate_outline_color,
            transparent=transparent,
        )
        print(f"Saved: {thermal_path}")
        print(f"Saved: {plate_path}")


if __name__ == "__main__":
    main()
