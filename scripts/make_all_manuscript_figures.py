"""Redraw the current Figure 1-5/S1-S4 PNG/SVG files, leaving tables unchanged.

Run: python scripts/make_all_manuscript_figures.py
Colors are defined in figure_palette.py. Archived figure versions are untouched.
"""

from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]


def main():
    analysis = ROOT / "results/unsupervised_analysis"
    output = ROOT / "results/figures"
    clinical_drugs = ["Abemaciclib", "Bireociclib", "Olaparib", "Rapamycin",
                      "Refametinib", "Sapanisertib"]
    jobs = [
        ("make_fig1_framework.py", []),
        ("make_fig31.py", [
            "--benchmark_dir", analysis / "Benchmark_Public_PISA_lysate",
            "--benchmark_dir", analysis / "Benchmark_Public_PISA_cell",
            "--comparison_dir", analysis / "CellPainting_AUC_Comparison",
            "--output_dir", output / "fig2", "--figures_only",
        ]),
        ("make_fig3.py", ["--figures_only"]),
        ("make_fig35.py", [
            "--analysis_root", analysis,
            *[value for drug in clinical_drugs for value in ("--drug", drug)],
            "--case_drug", "Abemaciclib", "--output_dir", output / "fig4",
            "--figures_only",
        ]),
        ("make_fig36.py", ["--figures_only"]),
    ]
    for script, arguments in jobs:
        print(f"[Render] {script}", flush=True)
        subprocess.run([sys.executable, str(ROOT / "scripts" / script),
                        *map(str, arguments)], cwd=ROOT, check=True)
    print("[Success] Updated 5 main and 4 supplementary figures; tables unchanged.")


if __name__ == "__main__":
    main()
