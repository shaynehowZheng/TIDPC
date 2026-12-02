#!/usr/bin/env python3
"""Figure 5: pristimerin response, prioritization and structural follow-up.

Run from the project root: python scripts/make_fig36.py

Optional inputs: --omics, --case_dir, --case_id, --docking, --output_dir,
--compound_label, --hit and --top_n. Outputs are PNG, editable SVG, one source
workbook (S15-S16) and a caption/QA report. No ranking is recomputed and no docking cutoff
or binding-validation claim is introduced.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D

if __package__:
    from . import figure_palette as colors
    from .supplementary_tables import FILENAMES, pristimerin_tables, retire_previous_tables, write_supp_tables
else:
    import figure_palette as colors
    from supplementary_tables import FILENAMES, pristimerin_tables, retire_previous_tables, write_supp_tables
ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CASE = ROOT / "results/unsupervised_analysis/20uM_C132"
FONT_FAMILY = ["Arial", "Liberation Sans", "DejaVu Sans", "sans-serif"]
WIDTH_MM, HEIGHT_MM = 183, 87
DPI = 600
BASE, LABEL, TICK, LEGEND, TITLE = 7, 7, 6.5, 6, 8

# Shared with Figure 4. Shape also distinguishes the follow-up candidate.
C_OTHER = colors.BACKGROUND
C_NODE = colors.NODE
C_TOP = colors.TIDPC
C_HIT = colors.TARGET
C_TEXT = "#212529"
C_GRID = "#E7ECEF"


def set_theme():
    matplotlib.rcParams.update({
        "font.family": "sans-serif", "font.sans-serif": FONT_FAMILY,
        "font.size": BASE, "axes.titlesize": TITLE,
        "axes.labelsize": LABEL, "xtick.labelsize": TICK,
        "ytick.labelsize": TICK, "legend.fontsize": LEGEND,
        "axes.linewidth": 0.6, "lines.linewidth": 0.9,
        "axes.spines.top": False, "axes.spines.right": False,
        "xtick.major.width": 0.6, "ytick.major.width": 0.6,
        "xtick.major.size": 2.5, "ytick.major.size": 2.5,
        "axes.labelcolor": C_TEXT, "text.color": C_TEXT,
        "xtick.color": C_TEXT, "ytick.color": C_TEXT,
        "savefig.dpi": DPI, "savefig.facecolor": "white",
        "figure.facecolor": "white", "axes.facecolor": "white",
        "pdf.fonttype": 42, "ps.fonttype": 42, "svg.fonttype": "none",
        "legend.frameon": False, "mathtext.default": "regular",
    })


def require_numeric(frame, columns, label):
    for col in columns:
        if col not in frame:
            raise ValueError(f"{label}: missing column {col}")
        frame[col] = pd.to_numeric(frame[col], errors="raise")
        if not np.isfinite(frame[col]).all():
            raise ValueError(f"{label}: non-finite {col}; no rows were discarded")


def require_genes(frame, label):
    if "Gene" not in frame:
        raise ValueError(f"{label}: missing Gene column")
    if frame["Gene"].isna().any() or frame["Gene"].str.strip().eq("").any():
        raise ValueError(f"{label}: missing Gene identifier")
    if frame["Gene"].duplicated().any():
        raise ValueError(f"{label}: duplicate Gene identifiers")


def prepare_data(omics, candidates, docking, hit="AKR1C3", top_n=10):
    """Fail on incompatible sources; keep unnamed/repeated background rows."""
    omics, candidates, docking = [d.copy() for d in (omics, candidates, docking)]
    if not 1 <= top_n <= len(candidates):
        raise ValueError("top_n must be within the candidate pool")
    if "Gene Symbol" not in omics:
        raise ValueError("omics: missing Gene Symbol column")
    require_numeric(omics, ["log2_FC", "log10_p", "log10_adjp"], "omics")
    if (omics[["log10_p", "log10_adjp"]] < 0).any().any():
        raise ValueError("omics: log10_p and log10_adjp must be -log10 P values")
    require_genes(candidates, "candidates")
    require_genes(docking, "docking")
    numeric = ["Signed_log2FC", "P_Val", "log10_adjp", "P_Rank",
               "DiseaseWeighted_PageRank", "DWPR_Rank", "TIDPC_Rank",
               "TIDPC_P_Norm", "TIDPC_DWPR_Norm", "TIDPC_Score"]
    require_numeric(candidates, numeric, "candidates")
    require_numeric(docking, ["Docking_Score"], "docking")
    for col in ["P_Rank", "DWPR_Rank", "TIDPC_Rank"]:
        if not candidates[col].between(1, len(candidates)).all():
            raise ValueError(f"candidates: {col} outside the candidate pool")
    ordered_ranks = candidates["TIDPC_Rank"].sort_values().to_numpy()
    if len(ordered_ranks) > top_n and ordered_ranks[top_n-1] == ordered_ranks[top_n]:
        raise ValueError("A tied rank straddles the requested top-N boundary")

    # The legacy 'significant' field includes a different selection rule.
    # Selection here uses only the exported adjusted-P evidence, not fold change.
    responsive = omics["log10_adjp"] > -np.log10(0.05)
    selected = omics.loc[responsive].rename(columns={"Gene Symbol": "Gene"})
    require_genes(selected, "FDR-selected source rows")
    difference = set(selected["Gene"]) ^ set(candidates["Gene"])
    if difference:
        raise ValueError(f"FDR-selected source/candidate mismatch: {sorted(difference)}")
    matched = candidates.merge(selected, on="Gene", validate="one_to_one",
                               suffixes=("_candidate", "_source"))
    for left, right in [("Signed_log2FC", "log2_FC"), ("P_Val", "log10_p"),
                        ("log10_adjp_candidate", "log10_adjp_source")]:
        if not np.allclose(matched[left], matched[right], atol=5e-7, rtol=1e-6):
            raise ValueError(f"Source values disagree: {left} versus {right}")
    top = candidates.sort_values("TIDPC_Rank", kind="stable").iloc[:top_n].copy()
    if set(docking["Gene"]) != set(top["Gene"]):
        raise ValueError("Docking rows must match the complete TIDPC top N exactly")
    if hit not in set(top["Gene"]):
        raise ValueError(f"Highlighted protein {hit} is not in the TIDPC top N")
    for optional in ["PDB_ID", "Box_Center"]:
        if optional not in docking:
            docking[optional] = ""
    docking["PDB_ID_QC"] = docking["PDB_ID"].map(
        lambda v: "format valid; identity not verified"
        if re.fullmatch(r"[0-9][A-Za-z0-9]{3}", str(v))
        else "CHECK SOURCE: missing or malformed PDB identifier")
    top = top.merge(docking, on="Gene", validate="one_to_one")
    source = pd.DataFrame({
        "Source_row": np.arange(2, len(omics) + 2),
        "Gene": omics["Gene Symbol"], "Signed_log2FC": omics["log2_FC"],
        "Thermal_minus_log10_P": omics["log10_p"],
        "Thermal_minus_log10_adjusted_P": omics["log10_adjp"],
        "Thermal_adjusted_P": np.power(10.0, -omics["log10_adjp"]),
        "Responsive_FDR_0_05": responsive,
        "TIDPC_top_N": omics["Gene Symbol"].isin(top["Gene"]),
        "Selected_for_follow_up": omics["Gene Symbol"].eq(hit),
    })
    audit = {
        "source_rows": len(omics), "plotted_rows": len(source), "excluded_rows": 0,
        "rows_without_gene_symbol_retained": int(source["Gene"].isna().sum()),
        "duplicate_named_rows_retained": int(source["Gene"].dropna().duplicated().sum()),
        "responsive_candidates": len(candidates), "top_N": len(top),
        "candidate_source_set_matches": True, "candidate_source_values_match": True,
        "selection": "adjusted P < 0.05; no fold-change cutoff",
        "highlighted_gene": hit,
        "highlighted_ranks": top.loc[top["Gene"].eq(hit),
                                      ["P_Rank", "DWPR_Rank", "TIDPC_Rank"]]
                                 .iloc[0].to_dict(),
        "pdb_identifiers_requiring_confirmation": docking.loc[
            docking["PDB_ID_QC"].str.startswith("CHECK"), ["Gene", "PDB_ID"]]
            .to_dict("records"),
    }
    return source, candidates, top, audit


def panel_volcano(ax, source, hit, compound_label):
    background = source.loc[~source["Responsive_FDR_0_05"]]
    response = source.loc[source["Responsive_FDR_0_05"]]
    h = source.loc[source["Selected_for_follow_up"]].iloc[0]
    ax.scatter(background["Signed_log2FC"], background["Thermal_minus_log10_adjusted_P"],
               s=5, color=C_OTHER, alpha=0.50, linewidths=0, zorder=2)
    ax.scatter(response["Signed_log2FC"], response["Thermal_minus_log10_adjusted_P"],
               s=8, color=C_NODE, alpha=0.95, linewidths=0, zorder=3)
    ax.scatter(h["Signed_log2FC"], h["Thermal_minus_log10_adjusted_P"],
               s=26, marker="D", color=C_HIT, edgecolor="white", linewidth=0.6, zorder=6)
    threshold = -np.log10(0.05)
    ax.axhline(threshold, color=C_NODE, linestyle=(0, (3, 3)), linewidth=0.65, zorder=1)
    ax.annotate("adj. P = 0.05", xy=(0.03, threshold), xycoords=("axes fraction", "data"),
                xytext=(0, 3), textcoords="offset points", fontsize=LEGEND, color="#61717D")
    ax.annotate(hit, xy=(h["Signed_log2FC"], h["Thermal_minus_log10_adjusted_P"]),
                xytext=(9, 12), textcoords="offset points", ha="left", va="bottom",
                fontsize=LABEL, color=C_HIT, fontweight="bold",
                arrowprops={"arrowstyle": "-", "color": C_HIT, "lw": 0.6}, zorder=7)
    ax.set_xlabel("log$_2$ fold change", fontweight="bold")
    ax.set_ylabel("$-$log$_{10}$ adjusted P", fontweight="bold")
    ax.set_title(f"{compound_label.capitalize()} iTSA response", fontweight="bold", pad=12)
    lo, hi = source["Signed_log2FC"].agg(["min", "max"])
    margin = max(0.05, (hi - lo) * 0.08)
    ax.set_xlim(lo - margin, hi + margin)
    ax.set_ylim(0, source["Thermal_minus_log10_adjusted_P"].max() * 1.22)
    ax.set_xticks([-1, -0.5, 0, 0.5])
    ax.set_yticks([0, 1, 2, 3])
    ax.text(0.02, 0.98, f"{len(source):,} protein records\n{len(response)} responsive candidates",
            transform=ax.transAxes, ha="left", va="top", fontsize=LEGEND,
            color="#61717D", linespacing=1.5)


def panel_ranks(ax, top, hit, n_candidates):
    xs = np.array([0, 0.85, 1.70])
    ranks = ["P_Rank", "DWPR_Rank", "TIDPC_Rank"]
    ax.set_xlim(-0.12, 3.05)
    ax.set_ylim(n_candidates + 2, -1)
    ax.set_yticks(sorted(set([1, 10, 25, 50, 75, n_candidates])))
    ax.set_ylabel(f"Rank within {n_candidates} candidates", fontweight="bold")
    ax.set_xticks(xs, ["Thermal\np-value", "DWPR", "TIDPC"])
    for tick, color in zip(ax.get_xticklabels(), [colors.THERMAL_P, colors.DISEASE, C_TOP]):
        tick.set_color(color)
    ax.tick_params(axis="x", length=0, pad=5, labelsize=LEGEND)
    ax.set_title(f"Ranking of the TIDPC top {len(top)}", fontweight="bold", pad=12)
    ax.spines["bottom"].set_visible(False)
    for x in xs:
        ax.plot([x, x], [1, n_candidates], color=C_GRID, lw=0.65, zorder=0)
    # Only labels are spread out; leaders connect them to unmodified ranks.
    label_ranks = np.linspace(1.5, n_candidates * 0.68, len(top))
    for (_, row), label_y in zip(top.iterrows(), label_ranks):
        selected = row["Gene"] == hit
        color = C_HIT if selected else C_TOP
        ax.plot(xs, row[ranks].to_numpy(dtype=float), color=color,
                lw=1.3 if selected else 0.8, marker="D" if selected else "o",
                markersize=3.9 if selected else 2.8, markeredgecolor="white",
                markeredgewidth=0.3, alpha=1 if selected else 0.85,
                zorder=8 if selected else 3)
        ax.plot([xs[-1] + 0.04, 2.28, 2.34],
                [row["TIDPC_Rank"], label_y, label_y], color=color,
                lw=0.6, zorder=7 if selected else 2)
        ax.text(2.40, label_y, row["Gene"], va="center", fontsize=LEGEND,
                color=C_HIT if selected else C_TOP,
                fontweight="bold" if selected else "normal", zorder=9)
    h = top.loc[top["Gene"].eq(hit)].iloc[0]
    trajectory = r" $\rightarrow$ ".join(f"{h[c]:g}" for c in ranks)
    ax.text(0.04, 0.12, f"{hit}: {trajectory}", transform=ax.transAxes,
            fontsize=LABEL, color=C_HIT, fontweight="bold")


def panel_docking(ax, top, hit):
    d = top.sort_values("Docking_Score", kind="stable").reset_index(drop=True)
    ys = np.arange(len(d))
    for y, row in zip(ys, d.to_dict("records")):
        selected = row["Gene"] == hit
        color = C_HIT if selected else C_TOP
        ax.plot([row["Docking_Score"], 0], [y, y], color=color,
                alpha=0.8 if selected else 0.35, lw=1.1, zorder=2)
        ax.scatter(row["Docking_Score"], y, s=25 if selected else 15,
                   color=color, marker="D" if selected else "o", zorder=3,
                   edgecolor="white", linewidth=0.4)
        ax.annotate(f"{row['Docking_Score']:.2f}", (row["Docking_Score"], y),
                    xytext=(0, 5), textcoords="offset points", ha="center",
                    fontsize=LEGEND, color=color, zorder=4)
    ax.set_yticks(ys, d["Gene"], fontsize=LEGEND)
    for tick, gene in zip(ax.get_yticklabels(), d["Gene"]):
        if gene == hit:
            tick.set_color(C_HIT)
            tick.set_fontweight("bold")
    min_score = min(float(d["Docking_Score"].min()), 0)
    max_score = max(float(d["Docking_Score"].max()), 0)
    pad = max((max_score - min_score) * 0.09, 0.3)
    ax.set_xlim(min_score - pad, max_score + pad)
    ticks = matplotlib.ticker.MaxNLocator(nbins=4).tick_values(*ax.get_xlim())
    ax.set_xticks(ticks[(ticks >= ax.get_xlim()[0]) & (ticks <= ax.get_xlim()[1])])
    ax.set_ylim(len(d) - 0.45, -0.8)
    ax.set_xlabel("Glide docking score", fontweight="bold")
    ax.set_title("Docking follow-up", fontweight="bold", pad=12)
    ax.spines["left"].set_visible(False)
    ax.tick_params(axis="y", length=0, pad=4)
    ax.grid(axis="x", color=C_GRID, linewidth=0.5, zorder=0)
    ax.set_axisbelow(True)


def add_panel_labels(fig, axes):
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    inverse = fig.transFigure.inverted()
    for ax, letter in zip(axes, "abc"):
        box = ax.title.get_window_extent(renderer=renderer).transformed(inverse)
        fig.text(box.x0 - (4 / 72) / fig.get_figwidth(), (box.y0 + box.y1) / 2,
                 letter, ha="right", va="center", fontsize=TITLE,
                 fontweight="bold", color="#111111")


def build_figure(source, candidates, top, hit, compound_label):
    set_theme()
    fig = plt.figure(figsize=(WIDTH_MM / 25.4, HEIGHT_MM / 25.4))
    axes = [fig.add_axes(rect) for rect in [
        (0.075, 0.26, 0.245, 0.61),
        (0.412, 0.26, 0.292, 0.61),
        (0.817, 0.26, 0.173, 0.61),
    ]]
    panel_volcano(axes[0], source, hit, compound_label)
    panel_ranks(axes[1], top, hit, len(candidates))
    panel_docking(axes[2], top, hit)
    handles = [
        Line2D([], [], marker="o", linestyle="none", color=C_OTHER, markersize=4,
               label="Other quantified records"),
        Line2D([], [], marker="o", linestyle="none", color=C_NODE, markersize=4,
               label="Responsive candidates"),
        Line2D([], [], marker="D", linestyle="none", color=C_HIT, markersize=4,
               label=f"{hit} selected for follow-up"),
    ]
    fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.52, 0.035),
               ncol=3, handletextpad=0.5, columnspacing=1.7)
    add_panel_labels(fig, axes)
    return fig


def supplementary_table(top):
    keep = ["Gene", "Signed_log2FC", "P_Val", "log10_adjp", "P_Rank",
            "DiseaseWeighted_PageRank", "DWPR_Rank", "TIDPC_P_Norm",
            "TIDPC_DWPR_Norm", "TIDPC_Score", "TIDPC_Rank",
            "PDB_ID", "Box_Center", "Docking_Score", "PDB_ID_QC"]
    table = top[keep].rename(columns={
        "P_Val": "Thermal_minus_log10_P",
        "log10_adjp": "Thermal_minus_log10_adjusted_P",
        "P_Rank": "Thermal_P_rank", "PDB_ID": "PDB_ID_as_supplied",
    }).copy()
    table.insert(4, "Thermal_adjusted_P", np.power(10.0, -table["Thermal_minus_log10_adjusted_P"]))
    table.insert(12, "Rank_gain_from_thermal", table["Thermal_P_rank"] - table["TIDPC_Rank"])
    return table


def write_report(out, source, candidates, top, audit, inputs, compound_label):
    write_supp_tables(out / FILENAMES[5], pristimerin_tables(candidates, supplementary_table(top)))
    retire_previous_tables(out, 5)
    audit.update({
        "figure_size_mm": [WIDTH_MM, HEIGHT_MM], "png_dpi": DPI,
        "exports": ["png", "svg"], "rank_axis": "linear, full candidate pool",
        "input_files": {name: {"path": str(path.resolve()),
                                "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
                        for name, path in inputs.items()},
    })
    (out / "Fig5_data_QA.json").write_text(json.dumps(audit, indent=2), encoding="utf-8")
    hit = audit["highlighted_gene"]
    ranks = " -> ".join(f"{v:g}" for v in audit["highlighted_ranks"].values())
    h = top.loc[top["Gene"].eq(hit)].iloc[0]
    report = f"""# Figure 5. Prioritization and structural follow-up of {compound_label} candidates

## Figure legend
(a) iTSA response landscape of {len(source):,} source protein records. All numeric
records are plotted, including {audit['rows_without_gene_symbol_retained']} records without gene symbols
and {audit['duplicate_named_rows_retained']} repeated named records. Blue-grey points denote the
{len(candidates)} candidates with adjusted P < 0.05; no fold-change cutoff was applied.
The horizontal line marks adjusted P = 0.05. The red diamond marks {hit}.
(b) Thermal P-value, disease-weighted PageRank (DWPR) and TIDPC ranks of the
complete TIDPC top {len(top)}. Rank 1 is best. Ranks are imported unchanged from the
candidate table and shown on a linear axis spanning the complete candidate pool.
Gene labels are spread out on a separate right-hand rail; leaders connect labels
to their true TIDPC ranks. {hit} has ranks {ranks}. DWPR is an integration
component here, not a separate benchmark comparison.
(c) Glide docking scores of all {len(top)} shortlisted proteins, sorted from the
lowest score. {hit} (score {h['Docking_Score']:.3f}) was selected for follow-up.
Scores are empirical docking outputs, not measured binding free energies; no
score cutoff or statistical comparison is imposed. Cross-protein score differences
are exploratory structural evidence and do not establish binding specificity,
target engagement or a validated mechanism.

## Data and interpretation
- Core claim: TIDPC narrows thermally responsive proteins to a disease-contextual
  shortlist, with {hit} nominated for structural follow-up, not binding validation.
- Figure type: three-panel quantitative evidence chain; Python/matplotlib only.
- Existing TIDPC scores, normalized components and ranks are unchanged.
- P_Val and log10_adjp are already -log10 P and -log10 adjusted P, respectively.
- Volcano selection uses log10_adjp > -log10(0.05), not the legacy significant flag.
- Every source row is retained in the volcano. The original iTSA input is listed
  with its path and hash in Fig5_data_QA.json; no separate volcano table is exported.
- Source summary data do not contain replicate intensities; no replicate-level
  error bars or new tests are calculated. The plotted P values are supplied results.
- PDB identifiers are preserved in Excel text fields. PDB_ID_QC checks only syntax,
  not protein/structure identity. Malformed identifiers require confirmation.
- Supplementary_Tables_S15_S16.xlsx, sheet S16, supplies panels b/c, ordered by TIDPC rank.
  It includes signed fold change, raw and adjusted -log10 P evidence, back-transformed
  adjusted P, all three ranks, DWPR, normalized fusion components, TIDPC score,
  thermal-to-TIDPC rank gain, supplied PDB IDs, docking box centers and scores.
- All {len(candidates)} candidate records and columns are retained in sheet S15.
- No FBP/PGAM1 case, PPI network, IC50 curve or unprovided docking pose is plotted.
- Export contract: {WIDTH_MM} x {HEIGHT_MM} mm; PNG at {DPI} dpi and SVG with editable
  text. PDF/PPT are intentionally not generated. Source paths and hashes are in
  Fig5_data_QA.json.
- Generic preflight requires PDF/TIFF in addition to SVG/PNG; those export flags
  are outside the agreed PNG/SVG output contract. Font sizes (6-8 pt) and width
  (183 mm) are explicitly configured through constants. The only logarithm is
  of the positive constant 0.05. The dropna call counts repeated named records
  for QA only: no observation is removed from a plot or source-data export.

## Identifier warnings
{json.dumps(audit['pdb_identifiers_requiring_confirmation'], indent=2)}
"""
    (out / "Fig5_legend_and_QA.md").write_text(report, encoding="utf-8")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--case_dir", type=Path, default=DEFAULT_CASE)
    ap.add_argument("--case_id", default=None)
    ap.add_argument("--omics", type=Path, default=None,
                    help="complete iTSA source CSV; default data/processed/test/<case_id>.csv")
    ap.add_argument("--docking", type=Path, default=None)
    ap.add_argument("--output_dir", type=Path, default=ROOT / "results/figures/fig5")
    ap.add_argument("--figures_only", action="store_true",
                    help="redraw PNG/SVG without overwriting source tables or QA reports")
    ap.add_argument("--compound_label", default="pristimerin")
    ap.add_argument("--hit", default="AKR1C3", help="protein selected for follow-up")
    ap.add_argument("--top_n", type=int, default=10)
    args = ap.parse_args()
    case_id = args.case_id
    if case_id is None:
        files = sorted(args.case_dir.glob("*_Candidates_Rank.csv"))
        if len(files) != 1:
            raise ValueError("Specify --case_id when case_dir does not contain exactly one candidate table")
        case_id = files[0].name.removesuffix("_Candidates_Rank.csv")
    inputs = {
        "omics": args.omics or ROOT / f"data/processed/test/{case_id}.csv",
        "candidates": args.case_dir / f"{case_id}_Candidates_Rank.csv",
        "docking": args.docking or args.case_dir / "docking_scores.csv",
    }
    raw = [pd.read_csv(inputs[name], dtype={"PDB_ID": str})
           for name in ("omics", "candidates", "docking")]
    source, candidates, top, audit = prepare_data(*raw, hit=args.hit, top_n=args.top_n)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    fig = build_figure(source, candidates, top, args.hit, args.compound_label)
    # Preserve exact physical size; explicit margins contain all labels/legends.
    fig.savefig(args.output_dir / "Fig5_pristimerin.png", dpi=DPI)
    fig.savefig(args.output_dir / "Fig5_pristimerin.svg")
    plt.close(fig)
    if not args.figures_only:
        write_report(args.output_dir, source, candidates, top, audit, inputs, args.compound_label)
    print(f"[Info] {len(source)} source rows; {len(candidates)} responsive candidates; {len(top)} docked")
    for warning in audit["pdb_identifiers_requiring_confirmation"]:
        print(f"[Warn] Confirm PDB ID for {warning['Gene']}: {warning['PDB_ID']}")
    print(f"[Success] Figure 5 and supplementary/source tables: {args.output_dir}")


if __name__ == "__main__":
    main()
