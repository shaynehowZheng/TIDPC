# TIDPC: Thermal–Interactome–Disease Prior Consensus

[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![Web Platform](https://img.shields.io/badge/Web%20Platform-Live-287F83)](http://121.41.176.252:9527/)
[![License: MIT](https://img.shields.io/badge/Code%20License-MIT-green.svg)](LICENSE)
[![Zenodo](https://img.shields.io/badge/Archive-Zenodo%20DOI%20TBD-blue.svg)](#citation)

**Integrating thermal proteomics with disease knowledge to prioritise candidate drug targets.**

TIDPC (*Thermal–Interactome–Disease Prior Consensus*) is a label-free computational framework and public web platform that combines protein-level thermal proteomics responses (TPP, PISA or iTSA) with protein–protein interactions (PPIs) and disease–protein associations from a biomedical knowledge graph (**OptimusKG**) to prioritise candidate drug targets for experimental validation—without requiring additional experimental profiling or fitting to known target labels.

<p align="center">
  <img src="docs/images/Fig1_TIDPC_framework_compact.png" alt="TIDPC framework overview" width="100%">
</p>

---

## Key Features

- **Zero additional experimental profiling**: Uses existing interactome and disease–protein priors from OptimusKG (322,164 PPIs and 9,707,435 positive disease–gene associations covering 30,144 genes and 21,922 diseases) rather than requiring paired multi-omics or morphological screens.
- **Label-free, interpretable scoring**: Excludes known drug–target relationships from the knowledge graph and combines normalised thermal and disease-network evidence with fixed equal weights ($0.5\,s_{\mathrm{t}} + 0.5\,s_{\mathrm{d}}$), avoiding overfitting to public benchmarks and enabling prospective target discovery.
- **Assay-agnostic compatibility**: Works directly on protein-level summary tables from **TPP**, **PISA** and **iTSA** (`.csv`, `.txt`/`.tsv`, or `.xlsx`).
- **Validated across public and in-house cohorts**:
  - Public PISA benchmarks (*eLife* 2024): median AUROC **0.995** (lysates, *n* = 50) and **0.983** (intact cells, *n* = 66); Hit@10 **82.0%** and **68.2%**; Recall@10 **70.7%** and **59.2%**.
  - Head-to-head comparison with a published Cell Painting–PISA workflow (*Mol. Syst. Biol.* 2026): higher AUROC on **22 of 24** shared compounds (median AUROC 0.994 vs 0.730; exact one-sided paired Wilcoxon *P* = 6.56 × 10⁻⁶).
  - Independent in-house iTSA validation (7 clinical drugs; 13/18 responsive annotated targets recovered in the top 10) and prospective nomination of **AKR1C3** as a candidate hepatocellular carcinoma target of **pristimerin** (supported by docking, molecular dynamics and CETSA).
- **Account-free public web platform**: Supports flexible column mapping, ontology-backed disease search, downloadable ranked shortlists and interactive evidence-network inspection with SVG/PNG export.

---

## Public Web Platform

The live TIDPC web platform is publicly available without account registration:

- **URL**: http://121.41.176.252:9527/
- **Try immediately**: Download the bundled example table (`platform/example/example.csv`) directly from the homepage, select a disease context (e.g., `myeloid leukemia` for the default example), confirm auto-detected column mappings and run prioritisation.
- **Data retention**: Uploaded inputs and generated results are retained privately for 30 days after task completion.

<p align="center">
  <img src="docs/images/Fig6_web_platform.png" alt="TIDPC public web platform workflow" width="100%">
</p>

---

## Method Summary

For each compound and researcher-specified disease context:

1. **Candidate selection**: Retain thermally responsive proteins meeting the significance cutoff (default: Benjamini–Hochberg adjusted *P* < 0.05; $|\log_2\mathrm{FC}| > 0$; up to 500 candidates) that map to gene/protein entities in OptimusKG.
2. **Disease-contextualised network**: Construct an undirected graph containing the candidate proteins, all PPI edges among them, and one node representing the assigned disease linked to candidate proteins via native positive disease–gene association scores from OptimusKG (known drug–target edges excluded).
3. **Disease-weighted PageRank (DWPR)**: Compute stationary probabilities $\pi_i$ using weighted PageRank ($\alpha = 0.85$, convergence tolerance $10^{-12}$, maximum 1,000 iterations, uniform teleportation).
4. **Equal-weight consensus scoring**:
   - Thermal evidence: $s_{\mathrm{t},i} = \mathrm{minmax}\!\left(-\log_{10} P_{i,\mathrm{adj}}\right)$
   - Disease-network evidence: $s_{\mathrm{d},i} = \mathrm{minmax}\!\left(\ln(1 + 1000\,\pi_i)\right)$
   - Final score (constant components assigned $0.5$):
     $$\mathrm{TIDPC}_i = 0.5\,s_{\mathrm{t},i} + 0.5\,s_{\mathrm{d},i}$$

---

## Repository Structure

```text
TIDPC/
├── src/tidpc/                  # Shared core library (CLI, KG streaming, DWPR, ranking, benchmark)
├── platform/                   # Django web platform (UI, worker, interactive network viewer)
│   └── example/example.csv     # Bundled single-compound example dataset
├── configs/paper/
│   └── public.json             # Public PISA benchmark configuration
├── deploy/                     # Production Docker/Nginx/Gunicorn deployment files & guide
├── compose.yaml                # Docker Compose stack (web, worker, maintenance, db, nginx)
├── scripts/                    # Paper benchmarking, ablation, sensitivity & figure scripts
├── docs/images/                # Figures displayed in this README
└── pyproject.toml              # Package metadata and optional dependency groups
```

> **Note on excluded directories**: Large third-party knowledge-graph files (`datasets/`), raw/processed benchmark datasets (`data/`), generated outputs (`results/`), runtime storage (`runtime/`) and manuscript files (`paper/`) are excluded via `.gitignore`. See [External Data & Knowledge Graph Preparation](#external-data--knowledge-graph-preparation) below.

---

## Installation

TIDPC requires **Python 3.10 or later** (manuscript benchmarks were validated on Python 3.10 with `scipy >= 1.13` for exact tie-aware small-sample paired Wilcoxon permutation tests). The shared core does not require PyTorch, PyG or Streamlit.

### Linux / macOS (Bash)

```bash
git clone https://github.com/<your-org>/TIDPC.git
cd TIDPC

conda create -n tidpc python=3.10 pip -y
conda activate tidpc
python -m pip install --upgrade pip

# Install core + benchmark dependencies
python -m pip install -e ".[benchmark]"

# Optional extras: figures and/or web platform
# python -m pip install -e ".[benchmark,figures,web]"

python -m tidpc.cli --help
```

### Windows (PowerShell)

```powershell
git clone https://github.com/<your-org>/TIDPC.git
cd TIDPC

python -m venv .venv-tidpc
.\.venv-tidpc\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -e ".[benchmark,figures,web]"

python -m tidpc.cli --help
```

*(If running directly from source without editable installation, set `PYTHONPATH=src` before invoking `python -m tidpc.cli`.)*

---

## External Data & Knowledge Graph Preparation

### 1. OptimusKG Knowledge Graph (Required for local runs)

To comply with the **OptimusKG** data licence (**CC BY-NC-SA 4.0**) and upstream primary-source redistribution terms, OptimusKG Parquet files are **not redistributed** in this repository.

1. Download the official OptimusKG node and edge Parquet release from **https://optimuskg.ai/** (Vittor et al., 2026).
2. Place the files under `datasets/`:
   ```text
   datasets/nodes.parquet
   datasets/edges.parquet
   ```
3. *(Optional, recommended for clean disease search)* Remove isolated disease nodes that have no direct gene edges (backups and SHA-256 audit reports are created automatically):
   ```bash
   python scripts/remove_isolated_diseases.py          # dry-run inspection
   python scripts/remove_isolated_diseases.py --apply  # apply cleaning
   ```

### 2. Public PISA Benchmark Data (Optional, for reproducing Figs. 2–3 & S1–S3)

Download the processed PISA measurement tables and compound–target annotations from **Van Vranken et al. (*eLife* 2024; doi:10.7554/eLife.95595)** and place them under `data/processed/` as specified in [`configs/paper/public.json`](configs/paper/public.json):

- `data/processed/elife-95595-fig1-data2-v1.xlsx`
- `data/processed/elife-95595-fig1-data3-v1.xlsx`
- `data/processed/elife-95595-fig1-data4-v1.xlsx`
- `data/processed/elife-95595-supp1-v1.xlsx`

### 3. In-House iTSA Proteomics Data

- Raw LC–MS/MS data accession: **[ProteomeXchange / PRIDE / iProX accession TBD]**
- Processed candidate tables and target annotations are provided in Supplementary Tables S14–S17.

---

## Quick Start

### Option A: Single-Compound CLI Analysis

Create a column-mapping JSON file (e.g. `mapping.json`) describing your input table:

```json
{
  "gene": "Gene",
  "log2fc": "log2FC",
  "pvalue": "p",
  "fdr": "log10_adjp",
  "fc_scale": "log2",
  "p_scale": "auto",
  "fdr_scale": "auto"
}
```

Run TIDPC from the repository root:

```bash
python -m tidpc.cli analyze \
  --input platform/example/example.csv \
  --mapping mapping.json \
  --nodes datasets/nodes.parquet \
  --edges datasets/edges.parquet \
  --disease "myeloid leukemia" \
  --fdr 0.05 \
  --log2fc 0 \
  --output results/example_run
```

### Option B: Python API (Exact BH-adjusted *P* Formulation)

```python
from tidpc.core import AnalysisConfig, analyze_compound
from tidpc.inputs import ColumnMapping, ParseOptions, normalize_upload, parse_table
from tidpc.resources import load_resources
from tidpc.artifacts import export_result

raw, _ = parse_table("platform/example/example.csv", ParseOptions())
frame = normalize_upload(
    raw,
    ColumnMapping(
        gene="Gene",
        log2fc="log2FC",
        pvalue="p",
        fdr="log10_adjp",
        fc_scale="log2",
        p_scale="auto",
        fdr_scale="auto",
    ),
)
resources = load_resources(
    "datasets/nodes.parquet",
    "datasets/edges.parquet",
    disease="myeloid leukemia",
)
result = analyze_compound(
    frame,
    disease="myeloid leukemia",
    resources=resources,
    config=AnalysisConfig(
        abs_log2fc_cutoff=0.0,
        fdr_cutoff=0.05,
        max_candidates=500,
        consensus="normalized_mean",
        thermal_basis="adjusted",
    ),
)
export_result(result, "results/example_run")
```

### Option C: Local Web Platform & Docker Deployment

**Local development** (SQLite + local worker; requires `.[web]` extra and `datasets/{nodes,edges}.parquet`):

```bash
# Terminal 1: initialize database, build disease catalogue and launch web server
export TIDPC_DEBUG=1
python platform/manage.py migrate
python platform/manage.py prepare_catalog
python platform/manage.py createsuperuser
python platform/manage.py runserver 127.0.0.1:8000

# Terminal 2: launch serial analysis worker
export TIDPC_DEBUG=1
python platform/manage.py work
```

Open `http://127.0.0.1:8000/` in your browser.

**Production deployment (Docker Compose)**: See [`deploy/README.md`](deploy/README.md) and [`compose.yaml`](compose.yaml) for the Nginx + Gunicorn + PostgreSQL + worker + maintenance stack. Streaming graph loading keeps per-job peak memory around ~773 MiB, allowing deployment on an 8 GB RAM host.

---

## Input Format & Column Detection

TIDPC accepts `.csv`, delimited `.txt` (comma, tab or semicolon) and `.xlsx` files up to **50 MB** and **100,000 rows**.

| Field | Accepted Content | Auto-Detection Rule (Overridable) |
| :--- | :--- | :--- |
| **Gene symbol** | HGNC gene symbols | Rows with empty gene symbols are excluded by default; duplicate genes can be aggregated by `Max` (default), `Median` or `Mean` |
| **Fold change** | `log2FC` or raw FC ratio | Treated as `log2FC` if any value is negative; otherwise treated as raw ratio (must be positive for $\log_2$ transform) |
| ***P* value** | Probability or $-\log_{10}(P)$ | Treated as probability if all values $\le 1$; otherwise treated as $-\log_{10}(P)$ |
| **FDR / adj. *P*** | BH-adjusted *P* or $-\log_{10}(\mathrm{FDR})$ | Treated as probability if all values $\le 1$; otherwise treated as $-\log_{10}(\mathrm{FDR})$ |

**Primary output files** include `candidates.csv` (ranked proteins with `TIDPC_Score`, `DiseaseWeighted_PageRank`, `TIDPC_Rank` and rank change relative to adjusted *P*), `nodes.csv`, `edges.csv` (excluding self-loops) and a run manifest recording parameters, versions and input/output SHA-256 digests.

---

## Reproducing Manuscript Results & Figures

### 1. Run Full Public PISA Benchmark

```bash
# Full benchmark including 50 random disease controls per eligible compound
python -m tidpc.cli benchmark \
  --config configs/paper/public.json \
  --output results/tidpc_public_full

# Optional: numerical verification against a reference baseline directory
python -m tidpc.cli compare-baseline \
  --actual results/tidpc_public_full \
  --baseline results/unsupervised_analysis \
  --report results/tidpc_public_full/baseline_report.json
```

### 2. Manuscript Figure & Supplementary Table Script Index

| Manuscript Section | Figures & Tables | Primary Script(s) |
| :--- | :--- | :--- |
| Public PISA benchmark & Cell Painting–PISA comparison | Fig. 2, Supplementary Fig. S1, Tables S1–S6, S8–S10 | `scripts/make_fig31.py`, `scripts/fig2_revision.py`, `scripts/update_fig23_supplements.py` |
| Fusion-weight sensitivity ($w \in [0.0, 1.0]$) | Supplementary Fig. S2, Table S7 | `scripts/make_figS2_weight_sensitivity.py` |
| Disease-layer ablation & random-disease controls (AUROC, Hit@10, Recall@10) | Fig. 3, Supplementary Fig. S3, Tables S11–S13 | `scripts/plot_fig3_disease_ablation.py`, `scripts/recompute_fig3_adjusted_random.py`, `scripts/make_figS3_disease_context_retrieval.py` |
| In-house iTSA clinical compound panel | Fig. 4, Supplementary Fig. S4, Tables S14–S15 | `scripts/plot_fig4_cases.py` |
| Pristimerin HCC prioritisation & CETSA curves | Fig. 5, Tables S16–S17 | `scripts/quantify_cetsa_october.py`, `scripts/plot_cetsa_october_combined.py` |
| Public web platform overview | Fig. 6 | `scripts/make_fig6_web_platform.py` |

---

## License & Third-Party Data Notice

- **Source code**: Released under the **MIT License** (see [`LICENSE`](LICENSE)).
- **OptimusKG knowledge graph**: Not redistributed in this repository. OptimusKG data are distributed by their authors under **CC BY-NC-SA 4.0** (non-commercial academic use), and underlying primary databases retain their own licences and redistribution terms. Users running TIDPC locally or deploying the web platform are responsible for obtaining OptimusKG from official sources and complying with its licence and attribution requirements.
- **Public PISA benchmark data**: Van Vranken et al. (*eLife* 2024) data are distributed under **CC BY 4.0**.

---

## Citation

If you use TIDPC or the web platform in your research, please cite:

```bibtex
@article{tidpc2026,
  title   = {Integrating thermal proteomics with disease knowledge prioritises candidate drug targets},
  author  = {[Author List TBD]},
  journal = {[Journal TBD]},
  year    = {2026},
  doi     = {[DOI TBD]}
}
```

Please also cite the underlying knowledge graph and public benchmark datasets when applicable:

- **OptimusKG**: Vittor, L. et al. *Unifying biomedical knowledge in a modern multimodal graph*. arXiv (2026). https://doi.org/10.48550/arXiv.2604.27269
- **Public PISA benchmark**: Van Vranken, J. G. et al. *Large-scale characterization of drug mechanism of action using proteome-wide thermal shift assays*. eLife 13, RP95595 (2024). https://doi.org/10.7554/eLife.95595

---

## Contact

- **Corresponding Author**: `[Corresponding Author Name]`
- **Email**: `[Corresponding Author Email]`
- **Issues & Bug Reports**: Please open an issue on this GitHub repository.
