# Migrated from the publication runner; numerical behavior is regression-tested.
import numpy as np
import pandas as pd

def prepare_weighted_kg_edges(df_kg, ppi_default_weight=1.0, min_edge_weight=0.01):
    """Prepare weighted protein-protein and disease-protein KG edges.

    Weight policy:
      - protein_protein: keep an existing finite positive ``score`` when present;
        otherwise use ``ppi_default_weight``.
      - disease_protein: retain only rows with a finite positive
        ``edges.properties.evidence_score``. Invalid/non-positive rows are
        dropped and never receive an artificial fallback weight.

    The resulting PPI ``score`` is consumed by Hit-PPI PageRank and by the
    protein-protein portion of DWPR. Positive disease-protein ``score`` values
    are inserted as weighted edges between the retained disease node and the
    current protein subnetwork during DWPR calculation. ``distance = 1 / score``
    is retained for audit and graph-distance utilities."""
    if df_kg is None or df_kg.empty:
        return pd.DataFrame(columns=['x_name', 'y_name', 'relation', 'score', 'weight', 'distance'])

    try:
        ppi_default_weight = float(ppi_default_weight)
    except Exception as exc:
        raise ValueError(f"Invalid --ppi_default_weight: {ppi_default_weight}") from exc
    if not np.isfinite(ppi_default_weight) or ppi_default_weight <= 0:
        raise ValueError("--ppi_default_weight must be a finite positive number.")

    try:
        min_edge_weight = float(min_edge_weight)
    except Exception:
        min_edge_weight = 0.01
    if not np.isfinite(min_edge_weight) or min_edge_weight <= 0:
        min_edge_weight = 0.01

    df_filtered = df_kg[df_kg['relation'].isin(['protein_protein', 'disease_protein'])].copy()
    if df_filtered.empty:
        return df_filtered

    if 'score' in df_filtered.columns:
        raw_score = pd.to_numeric(df_filtered['score'], errors='coerce')
    else:
        raw_score = pd.Series(np.nan, index=df_filtered.index, dtype=float)

    valid_positive = raw_score.notna() & np.isfinite(raw_score) & (raw_score > 0)
    is_ppi = df_filtered['relation'].astype(str).eq('protein_protein')

    final_score = raw_score.astype(float).copy()
    # Use the explicit default weight for PPI edges lacking a valid score.
    final_score.loc[is_ppi & ~valid_positive] = ppi_default_weight
    # Disease priors require positive evidence_score; drop invalid or missing rows without fabricating weights.
    invalid_disease = (~is_ppi) & (~valid_positive)
    df_filtered = df_filtered.loc[~invalid_disease].copy()
    final_score = final_score.loc[df_filtered.index]

    df_filtered['score'] = final_score.astype(float)
    df_filtered['weight'] = df_filtered['score']
    df_filtered['distance'] = 1.0 / df_filtered['score']

    n_ppi = int(is_ppi.sum())
    n_ppi_defaulted = int((is_ppi & ~valid_positive).sum())
    n_dg = int((~is_ppi).sum())
    n_dg_dropped = int(invalid_disease.sum())
    print(
        f"[Info] KG edge weighting: PPI edges={n_ppi}, "
        f"PPI defaulted={n_ppi_defaulted} at weight={ppi_default_weight:g}; "
        f"disease-protein edges={n_dg}, invalid disease priors dropped={n_dg_dropped}."
    )
    return df_filtered
