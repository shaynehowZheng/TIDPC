from __future__ import annotations

import re
import sys
from pathlib import Path
from typing import Iterable

import pandas as pd
import streamlit as st


CHUNK_SIZE = 200_000
DISEASE_TYPE = "disease"
DISEASE_PROTEIN_RELATION = "disease_protein"
PROTEIN_SOURCES = {
    "ensembl",
    "entrez",
    "gene",
    "gene/protein",
    "hgnc",
    "ncbi",
    "protein",
    "uniprot",
}
UNIPROT_ACCESSION_RE = re.compile(
    r"^(?:[OPQ][0-9][A-Z0-9]{3}[0-9]|[A-NR-Z][0-9][A-Z][A-Z0-9]{2}[0-9])(?:-\d+)?$",
    flags=re.IGNORECASE,
)
GENE_SYMBOL_RE = re.compile(r"^[A-Z0-9][A-Z0-9_.-]{1,14}$")


def _clean_name(value: object) -> str:
    if pd.isna(value):
        return ""
    return str(value).strip()


def _normalise(value: object) -> str:
    return _clean_name(value).lower()


def _sorted_nodes(nodes: Iterable[str]) -> list[str]:
    return sorted({node for node in nodes if node}, key=str.casefold)


def _read_columns(kg_path: Path) -> set[str]:
    return set(pd.read_csv(kg_path, nrows=0).columns)


def _read_chunks(kg_path: Path, usecols: list[str]):
    return pd.read_csv(
        kg_path,
        usecols=usecols,
        dtype=str,
        chunksize=CHUNK_SIZE,
        low_memory=False,
    )


def _collect_typed_diseases(kg_path: Path) -> list[str]:
    nodes: set[str] = set()
    for chunk in _read_chunks(kg_path, ["x_type", "x_name", "y_type", "y_name"]):
        x_mask = chunk["x_type"].map(_normalise).eq(DISEASE_TYPE)
        y_mask = chunk["y_type"].map(_normalise).eq(DISEASE_TYPE)

        nodes.update(chunk.loc[x_mask, "x_name"].map(_clean_name))
        nodes.update(chunk.loc[y_mask, "y_name"].map(_clean_name))

    return _sorted_nodes(nodes)


def _looks_like_gene_or_protein(name: object) -> bool:
    value = _clean_name(name)
    if not value:
        return True
    if UNIPROT_ACCESSION_RE.fullmatch(value):
        return True
    if value.isdigit():
        return True
    return bool(value == value.upper() and GENE_SYMBOL_RE.fullmatch(value))


def _source_is_gene_or_protein(source: object) -> bool:
    value = _normalise(source)
    return value in PROTEIN_SOURCES or any(marker in value for marker in PROTEIN_SOURCES)


def _add_filtered_names(names: pd.Series, nodes: set[str]) -> None:
    for name in names.map(_clean_name):
        if name and not _looks_like_gene_or_protein(name):
            nodes.add(name)


def _collect_fallback_diseases(kg_path: Path, columns: set[str]) -> list[str]:
    nodes: set[str] = set()
    usecols = ["relation", "x_name", "y_name"]
    has_sources = {"x_source", "y_source"}.issubset(columns)
    if has_sources:
        usecols.extend(["x_source", "y_source"])

    for chunk in _read_chunks(kg_path, usecols):
        relation_mask = chunk["relation"].map(_normalise).eq(DISEASE_PROTEIN_RELATION)
        relation_chunk = chunk.loc[relation_mask].copy()
        if relation_chunk.empty:
            continue

        unresolved = relation_chunk
        if has_sources:
            x_is_protein = relation_chunk["x_source"].map(_source_is_gene_or_protein)
            y_is_protein = relation_chunk["y_source"].map(_source_is_gene_or_protein)

            y_disease_mask = x_is_protein & ~y_is_protein
            x_disease_mask = y_is_protein & ~x_is_protein
            nodes.update(relation_chunk.loc[y_disease_mask, "y_name"].map(_clean_name))
            nodes.update(relation_chunk.loc[x_disease_mask, "x_name"].map(_clean_name))
            unresolved = relation_chunk.loc[~(y_disease_mask | x_disease_mask)]

        _add_filtered_names(unresolved["x_name"], nodes)
        _add_filtered_names(unresolved["y_name"], nodes)

    return _sorted_nodes(nodes)


@st.cache_data(show_spinner=False)
def load_disease_nodes(kg_path: str | Path) -> list[str]:
    """Load disease node names from a PrimeKG-style kg.csv file."""
    path = Path(kg_path)
    if not path.exists():
        raise FileNotFoundError(f"kg.csv not found: {path}")

    columns = _read_columns(path)
    typed_columns = {"x_type", "x_name", "y_type", "y_name"}
    if typed_columns.issubset(columns):
        return _collect_typed_diseases(path)

    fallback_columns = {"relation", "x_name", "y_name"}
    if fallback_columns.issubset(columns):
        return _collect_fallback_diseases(path, columns)

    raise ValueError(
        "kg.csv must contain either x_type/x_name/y_type/y_name columns "
        "or relation/x_name/y_name columns."
    )


def main() -> None:
    kg_path = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("datasets") / "kg.csv"
    nodes = load_disease_nodes(kg_path)
    print(f"Loaded {len(nodes)} disease nodes from {kg_path}")
    for node in nodes[:20]:
        print(node)


if __name__ == "__main__":
    main()
