# Disease-contextualised core network

Run from the repository root:

```powershell
python scripts/plot_disease_core_network.py --compound Abemaciclib
python scripts/plot_disease_core_network.py --compound Bireociclib --highlight GSK3A CAMK2D CAMK2G
```

Inputs: `results/unsupervised_analysis/{compound}/{compound}_Candidates_Rank.csv`, `Unified_Compound_Metadata.csv` (assigned disease), and the scoring knowledge graph `datasets/nodes.parquet` / `datasets/edges.parquet`. Use `--disease` to explicitly override the context. Such an override changes this display only, not the saved ranking.

Selection: all proteins whose TIDPC rank is at most `--top-k` (default 10; includes ties). Add candidate-pool connectors using a deterministic greedy shortest-path forest; default `--max-hops 2` and `--max-connectors 6`. This is a display heuristic, not an exact minimum Steiner tree. All PPI edges induced by selected proteins are displayed. Retain every positive disease–protein association between the assigned disease and displayed proteins, using the scoring pipeline's evidence-score lookup. Exclude self-loops. Disconnected shortlisted proteins remain visible. The drawing is a local view of the full scoring network and does not recompute rankings.

Output prefix: `{compound}_Disease_Context_Core_Subnetwork` in the compound directory. Formats: editable-text SVG, PNG, LZW TIFF, node and edge CSV, coordinate CSV, QA JSON. Existing `{compound}_Core_Subnetwork` outputs are preserved. Annotations and `--highlight` affect styling only; highlights do not establish binding.
