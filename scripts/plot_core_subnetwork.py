#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
绘制 TIDPC Top-N Core subnetwork，并在需要时加入最少数量的组学蛋白，
使可连接的 Top-N 节点形成一个连通整体。

默认输入目录：
    results/unsupervised_analysis/{compound}/

默认连接规则：
1. 从 {compound}_Candidates_Rank.csv 按 TIDPC_Rank 选择 Top-N 蛋白；
2. 禁止疾病节点，只使用 protein_protein 关系；
3. 通过 --protein-pool-mode 在两种连接池中二选一：
   full-omics：读取完整组学表，允许全部实测蛋白作为补充节点；
   candidates-only：不读取完整组学表，仅允许 Candidates_Rank.csv 中的候选蛋白；
4. 在所选蛋白池对应的完整 KG PPI 图中搜索连接路径，优先保留尽可能多的 Top-N，
   再尽量减少新增蛋白节点；
5. 只有在全部实测组学蛋白及其 PPI 关系中仍不存在路径时，才抛弃 Top-N；
6. 所有绘制节点使用相同颜色、形状和大小；
7. 默认使用从中心逐层向外的径向分支布局，避免网络分支回卷；
8. 对具有多条非树 PPI 的外围节点执行邻居感知优化，使其尽量靠近所有相连蛋白，
   近似最小化与邻居的欧氏距离之和；
9. 对仅连接一个邻居但边长明显异常的末端叶节点执行长边压缩，使其边长接近
   相邻区域的典型 PPI 边长，同时保持原有分支方向并避免节点重叠；
10. 在径向结构基础上执行全图边长均衡优化：空间允许时尽量使所有 PPI 边等长；
    仅当节点度数或局部拥挤度要求更大空间时，才自适应增加相关边的目标长度；
11. 标签无白色底框，并尽量避开节点、边和其他标签。

示例：
    python plot_core_subnetwork.py --compound Abemaciclib

直接指定文件：
    python plot_core_subnetwork.py \
        --compound Abemaciclib \
        --rank-file "Abemaciclib_Candidates_Rank.csv" \
        --edges-file "Abemaciclib_Subnetwork_Edges.csv"
"""

from __future__ import annotations

import argparse
import json
import heapq
import itertools
import inspect
import math
import re
import sys
import warnings
from functools import lru_cache
from pathlib import Path
from typing import Iterable

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.font_manager import FontProperties
from matplotlib.transforms import Bbox
import networkx as nx
import numpy as np
import pandas as pd


SCRIPT_VERSION = "5.10-two-protein-pool-modes"


# -----------------------------------------------------------------------------
# NetworkX 兼容工具
# -----------------------------------------------------------------------------

def spring_layout_compat(graph: nx.Graph, **kwargs) -> dict[str, np.ndarray]:
    """兼容不同 NetworkX 版本的 spring_layout。

    NetworkX 较新版本支持 ``method`` 和 ``gravity``，但较旧版本不支持。
    本函数会根据当前环境中 ``spring_layout`` 的真实函数签名自动过滤参数，
    因而无需升级 NetworkX。
    """
    try:
        supported = set(inspect.signature(nx.spring_layout).parameters)
        filtered = {key: value for key, value in kwargs.items() if key in supported}
        return nx.spring_layout(graph, **filtered)
    except (TypeError, ValueError):
        # 某些特殊或封装版本无法正确读取签名时，逐级回退。
        fallback = dict(kwargs)
        fallback.pop("method", None)
        fallback.pop("gravity", None)
        try:
            return nx.spring_layout(graph, **fallback)
        except TypeError:
            # 极旧版本再移除少见参数，仅保留长期稳定参数。
            stable_keys = {
                "k", "pos", "fixed", "iterations", "threshold",
                "weight", "scale", "center", "dim", "seed",
            }
            stable = {key: value for key, value in fallback.items() if key in stable_keys}
            return nx.spring_layout(graph, **stable)


# -----------------------------------------------------------------------------
# 基础工具
# -----------------------------------------------------------------------------

def choose_font() -> str:
    for font_name in ("Arial", "Liberation Sans", "DejaVu Sans"):
        try:
            font_manager.findfont(font_name, fallback_to_default=False)
            return font_name
        except ValueError:
            continue
    return "DejaVu Sans"


def safe_filename(text: str) -> str:
    cleaned = re.sub(r'[<>:"/\\|?*]+', "_", str(text).strip())
    return cleaned or "compound"


def normalize_column_name(name: str) -> str:
    return re.sub(r"[^a-z0-9]+", "", str(name).strip().lower())



def normalize_gene_alias_key(value: object) -> str | None:
    """将基因/蛋白标识规范化为可比较的别名键。

    兼容常见形式：PARP1、gene:PARP1、sp|P09874|PARP1_HUMAN、
    PARP1 (human) 以及大小写差异。该键只用于匹配，不改变最终显示名称。
    """
    if value is None or pd.isna(value):
        return None
    text = str(value).replace("\u00a0", " ").strip().strip('"\'')
    if not text or text.lower() in {"nan", "none", "na", "null"}:
        return None
    text = re.sub(r"^(?:gene|protein|symbol|hgnc|uniprot)\s*:\s*", "", text, flags=re.I)
    text = re.sub(r"\s*\((?:human|homo\s+sapiens)\)\s*$", "", text, flags=re.I)
    text = re.sub(r"_HUMAN$", "", text, flags=re.I)
    text = re.sub(r"\s+", "", text)
    text = text.upper()
    return text or None


def extract_gene_alias_keys(value: object) -> set[str]:
    """从一个单元格中提取可能的基因符号/蛋白别名键。"""
    if value is None or pd.isna(value):
        return set()
    raw = str(value).replace("\u00a0", " ").strip()
    if not raw or raw.lower() in {"nan", "none", "na", "null"}:
        return set()

    pieces = {raw}
    # 常见多值分隔符；斜杠不拆分，避免破坏 gene/protein 之类标签。
    pieces.update(part.strip() for part in re.split(r"[;,]", raw) if part.strip())
    pipe_parts = [part.strip() for part in raw.split("|") if part.strip()]
    pieces.update(pipe_parts)
    # UniProt 常见格式 sp|P09874|PARP1_HUMAN。
    if len(pipe_parts) >= 3:
        pieces.add(pipe_parts[2])

    aliases: set[str] = set()
    for piece in pieces:
        key = normalize_gene_alias_key(piece)
        if key:
            aliases.add(key)
        # 描述字段有时为 "PARP1 poly(ADP-ribose) polymerase 1"。
        first = piece.strip().split()[0] if piece.strip() else ""
        first_key = normalize_gene_alias_key(first)
        if first_key:
            aliases.add(first_key)
    return aliases


def preferred_gene_display(value: object) -> str | None:
    """从组学表单元格中提取用于绘图的首个蛋白/基因名称。"""
    if value is None or pd.isna(value):
        return None
    raw = str(value).strip()
    if not raw or raw.lower() in {"nan", "none", "na", "null"}:
        return None
    first = re.split(r"[;,]", raw)[0].strip()
    pipe_parts = [part.strip() for part in first.split("|") if part.strip()]
    if len(pipe_parts) >= 3:
        first = pipe_parts[2]
    first = re.sub(r"_HUMAN$", "", first, flags=re.I)
    first = re.sub(r"^(?:gene|protein|symbol|hgnc|uniprot)\s*:\s*", "", first, flags=re.I)
    first = first.strip()
    return first or None


def parse_measured_gene_set(series: pd.Series) -> set[str]:
    """读取完整组学表中的全部实测蛋白，允许单元格内包含多个符号。"""
    genes: set[str] = set()
    for value in series.dropna():
        raw = str(value).strip()
        if not raw:
            continue
        for piece in re.split(r"[;,]", raw):
            display = preferred_gene_display(piece)
            if display:
                genes.add(display)
    return genes


def _is_protein_like_type(value: object) -> bool:
    norm = normalize_column_name(value)
    return any(token in norm for token in ("protein", "gene", "polypeptide"))


def _is_ppi_relation_value(value: object) -> bool:
    norm = normalize_column_name(value)
    if not norm:
        return False
    exact = {
        "proteinprotein", "ppi", "proteinproteininteraction",
        "interactswith", "proteininteraction", "physicalinteraction",
        "physicalassociation", "proteinproteinassociation",
        "functionalassociation", "stringinteraction",
    }
    return norm in exact or (
        "protein" in norm and any(token in norm for token in ("interaction", "association", "interacts"))
    )


def resolve_column(
    df: pd.DataFrame,
    aliases: Iterable[str],
    required: bool = True,
) -> str | None:
    mapping = {normalize_column_name(c): c for c in df.columns}
    for alias in aliases:
        key = normalize_column_name(alias)
        if key in mapping:
            return mapping[key]
    if required:
        raise KeyError(
            f"无法找到列 {list(aliases)}。当前表头为：{list(df.columns)}"
        )
    return None


def parse_bool_series(series: pd.Series) -> pd.Series:
    if pd.api.types.is_bool_dtype(series):
        return series.fillna(False)
    numeric = pd.to_numeric(series, errors="coerce")
    text = series.astype(str).str.strip().str.lower()
    return text.isin({"true", "t", "yes", "y", "1"}) | numeric.fillna(0).ne(0)


def parse_bool_value(value: object) -> bool:
    if pd.isna(value):
        return False
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    text = str(value).strip().lower()
    if text in {"true", "t", "yes", "y", "1"}:
        return True
    try:
        return float(value) != 0
    except (TypeError, ValueError):
        return False


def read_csv_clean(path: Path) -> pd.DataFrame:
    """读取 CSV；当扩展名为 .csv 但实际为制表符分隔时自动兼容。"""
    df = pd.read_csv(path, encoding="utf-8-sig")
    if len(df.columns) == 1 and "\t" in str(df.columns[0]):
        df = pd.read_csv(path, sep="\t", encoding="utf-8-sig")
    df.columns = [str(c).replace("\ufeff", "").strip() for c in df.columns]
    return df


def read_table_clean(path: Path) -> pd.DataFrame:
    """读取 CSV/TSV/Excel/Parquet 组学表。"""
    suffix = path.suffix.lower()
    if suffix in {".xlsx", ".xls"}:
        df = pd.read_excel(path)
    elif suffix == ".parquet":
        df = pd.read_parquet(path)
    elif suffix in {".tsv", ".txt"}:
        df = pd.read_csv(path, sep="\t", encoding="utf-8-sig")
    else:
        # 对无扩展名文件和普通 CSV 均按 CSV 读取。
        df = pd.read_csv(path, encoding="utf-8-sig")
    df.columns = [str(c).replace("\ufeff", "").strip() for c in df.columns]
    return df


def resolve_omics_gene_column(df: pd.DataFrame) -> str:
    return str(resolve_column(
        df,
        [
            "Gene Symbol", "Gene_Symbol", "Gene", "Symbol", "Protein",
            "Protein Symbol", "Protein_Symbol", "GeneName", "Gene Name",
        ],
    ))


def score_omics_file(path: Path, compound: str) -> tuple[int, float, str]:
    name = path.name.lower()
    stem = path.stem.lower()
    compound_l = compound.lower()
    score = 0
    if stem == compound_l or name == compound_l:
        score += 1000
    if compound_l in stem or compound_l in name:
        score += 200
    if "processed" in str(path).lower():
        score += 20
    if any(token in name for token in ("subnetwork", "core_subnetwork", "candidate_rank", "summary")):
        score -= 800
    return score, path.stat().st_mtime, path.name


def find_omics_file(omics_root: Path, compound: str) -> Path:
    """自动寻找该化合物的完整组学表，而不是候选蛋白表。"""
    root = omics_root.expanduser()
    exact = root / compound
    if exact.is_file():
        return exact

    extensions = (".csv", ".tsv", ".txt", ".xlsx", ".xls", ".parquet")
    for ext in extensions:
        candidate = root / f"{compound}{ext}"
        if candidate.is_file():
            return candidate

    compound_dir = root / compound
    candidates: list[Path] = []
    if compound_dir.is_dir():
        for ext in extensions:
            candidates.extend(compound_dir.rglob(f"*{ext}"))
    if root.is_dir():
        for path in root.rglob("*"):
            if not path.is_file():
                continue
            if path.suffix.lower() not in extensions and path.suffix != "":
                continue
            if compound.lower() in path.name.lower() or compound.lower() in str(path.parent).lower():
                candidates.append(path)

    candidates = list(dict.fromkeys(candidates))
    candidates = [p for p in candidates if score_omics_file(p, compound)[0] > -200]
    if not candidates:
        raise FileNotFoundError(
            f"未找到 {compound} 的完整组学数据表。已搜索：{root}。\n"
            "请使用 --omics-file 指定包含全部实测蛋白（包括非 candidate）的原始组学表。"
        )
    candidates.sort(key=lambda p: score_omics_file(p, compound), reverse=True)
    return candidates[0]


def normalize_id_key(value: object) -> str | None:
    if value is None or pd.isna(value):
        return None
    text = str(value).strip()
    if not text:
        return None
    # 兼容 parquet 中整数 ID 被读成 1.0 的情况。
    try:
        number = float(text)
        if number.is_integer():
            return str(int(number))
    except (TypeError, ValueError):
        pass
    return text


def resolve_optional_column(df: pd.DataFrame, aliases: Iterable[str]) -> str | None:
    return resolve_column(df, aliases, required=False)


def _properties_as_dict(value: object) -> dict[str, object]:
    """将 Parquet properties 的 struct/map/JSON 字符串稳健转换为字典。"""
    if value is None:
        return {}
    if hasattr(value, "as_py"):
        try:
            value = value.as_py()
        except Exception:
            pass
    if isinstance(value, dict):
        return dict(value)
    if isinstance(value, (bytes, bytearray)):
        try:
            value = value.decode("utf-8")
        except Exception:
            return {}
    if isinstance(value, str):
        value = value.strip()
        if not value:
            return {}
        try:
            parsed = json.loads(value)
            return dict(parsed) if isinstance(parsed, dict) else {}
        except Exception:
            return {}
    if isinstance(value, list):
        try:
            return dict(value)
        except Exception:
            return {}
    return {}


def _iter_property_strings(value: object) -> Iterable[str]:
    """递归展开 properties 中的字符串、列表和简单字典值。"""
    if value is None:
        return
    if hasattr(value, "as_py"):
        try:
            value = value.as_py()
        except Exception:
            pass
    if isinstance(value, str):
        text = value.strip()
        if text:
            yield text
        return
    if isinstance(value, (bytes, bytearray)):
        try:
            text = value.decode("utf-8").strip()
        except Exception:
            return
        if text:
            yield text
        return
    if isinstance(value, dict):
        for child in value.values():
            yield from _iter_property_strings(child)
        return
    if isinstance(value, (list, tuple, set)):
        for child in value:
            yield from _iter_property_strings(child)
        return
    # 数字型 accession/Entrez ID 也允许参与精确别名匹配。
    if isinstance(value, (int, np.integer)):
        yield str(int(value))


def _is_gene_or_protein_node_type(value: object) -> bool:
    norm = normalize_column_name(value)
    return norm in {"gen", "gene", "genes", "protein", "proteins"} or _is_protein_like_type(value)


def _pick_schema_column(
    names: Iterable[str], aliases: Iterable[str], required: bool = True
) -> str | None:
    mapping = {normalize_column_name(name): str(name) for name in names}
    for alias in aliases:
        key = normalize_column_name(alias)
        if key in mapping:
            return mapping[key]
    if required:
        raise KeyError(f"Parquet 中无法找到列 {list(aliases)}；现有列：{list(names)}")
    return None


def _node_alias_values_from_row(
    row: dict[str, object],
    flat_alias_cols: list[str],
    properties_col: str | None,
) -> Iterable[str]:
    """只提取真正的节点别名；不会把结构标签 GEN/DIS 当成蛋白名。"""
    for column in flat_alias_cols:
        yield from _iter_property_strings(row.get(column))

    if properties_col is None:
        return
    props = _properties_as_dict(row.get(properties_col))
    preferred_keys = {
        "symbol", "genesymbol", "hgncsymbol", "gene", "genename",
        "preferredsymbol", "preferredname", "name", "displayname",
        "uniprot", "uniprotid", "uniprotkb", "accession",
        "ensembl", "ensemblid", "entrez", "entrezid", "hgncid",
        "identifier", "externalid", "databaseid", "synonym", "synonyms",
        "alias", "aliases",
    }
    # 优先处理最可靠的字段，尤其是用户 KG 中的 properties.symbol。
    ordered = sorted(
        props.items(),
        key=lambda item: (normalize_column_name(item[0]) != "symbol", str(item[0])),
    )
    for key, value in ordered:
        norm = normalize_column_name(key)
        if norm in preferred_keys or any(
            token in norm
            for token in ("symbol", "gene", "uniprot", "accession", "ensembl", "entrez", "hgnc", "synonym", "alias")
        ):
            yield from _iter_property_strings(value)


def _edge_score_from_row(
    row: dict[str, object],
    score_col: str | None,
    properties_col: str | None,
) -> float:
    values: list[object] = []
    if score_col is not None:
        values.append(row.get(score_col))
    if properties_col is not None:
        props = _properties_as_dict(row.get(properties_col))
        for key in (
            "confidence", "confidence_score", "score", "edge_score",
            "association_score", "evidence_score", "combined_score",
        ):
            if key in props:
                values.append(props.get(key))
    for value in values:
        try:
            score = float(value)
        except (TypeError, ValueError):
            continue
        if math.isfinite(score):
            return score
    return 1.0


def load_kg_ppi_edges(
    edges_path: Path,
    nodes_path: Path,
    allowed_genes: Iterable[str],
    terminal_names: Iterable[str],
) -> tuple[pd.DataFrame, dict[str, object], pd.DataFrame]:
    """从完整 KG 中提取“全部实测蛋白诱导的 PPI 图”。

    该版本针对当前 KG 的嵌套 schema 进行了重构：

    * nodes: ``id, label, properties``，基因符号位于
      ``nodes.properties.symbol``；
    * edges: ``from, to, label, relation, undirected, properties``。

    节点和边均按 batch 扫描，避免一次性把两千多万条边全部载入内存。
    优化目标后续仍为：先最大化保留 Top-N，再最小化新增实测蛋白数。
    """
    if not edges_path.is_file():
        raise FileNotFoundError(f"找不到 KG edges parquet：{edges_path}")
    if not nodes_path.is_file():
        raise FileNotFoundError(f"找不到 KG nodes parquet：{nodes_path}")

    try:
        import pyarrow.dataset as ds  # type: ignore
    except Exception as exc:
        raise ImportError("读取大型 KG 需要 pyarrow：pip install pyarrow") from exc

    node_ds = ds.dataset(str(nodes_path), format="parquet")
    edge_ds = ds.dataset(str(edges_path), format="parquet")
    node_names = list(node_ds.schema.names)
    edge_names = list(edge_ds.schema.names)

    node_id_col = str(_pick_schema_column(
        node_names, ["id", "node_id", "node_index", "index", "node_idx", "idx"]
    ))
    node_type_col = _pick_schema_column(
        node_names, ["label", "node_type", "type", "category", "node_category"], required=False
    )
    node_properties_col = _pick_schema_column(node_names, ["properties", "props", "attributes"], required=False)

    # flat schema 兼容：不把结构列 label 当作名称列。
    flat_alias_cols: list[str] = []
    for column in node_names:
        norm = normalize_column_name(column)
        if column in {node_id_col, node_type_col, node_properties_col}:
            continue
        if norm in {
            "nodename", "name", "displayname", "symbol", "genesymbol",
            "genename", "preferredname", "preferredsymbol", "identifier",
            "externalid", "uniprot", "uniprotid", "accession", "ensemblid",
            "entrezid", "hgncid",
        } or any(token in norm for token in ("symbol", "uniprot", "accession", "genesymbol")):
            flat_alias_cols.append(column)

    source_col = str(_pick_schema_column(
        edge_names, ["from", "source", "source_id", "x_index", "source_index", "x_id", "head", "src"]
    ))
    target_col = str(_pick_schema_column(
        edge_names, ["to", "target", "target_id", "y_index", "target_index", "y_id", "tail", "dst"]
    ))
    relation_col = _pick_schema_column(
        edge_names, ["relation", "display_relation", "edge_type", "relation_type", "predicate", "type"], required=False
    )
    edge_label_col = _pick_schema_column(edge_names, ["label", "edge_label"], required=False)
    score_col = _pick_schema_column(
        edge_names, ["score", "weight", "confidence", "edge_score", "association_score", "evidence_score"], required=False
    )
    edge_properties_col = _pick_schema_column(edge_names, ["properties", "props", "attributes"], required=False)

    terminals = list(dict.fromkeys(str(x).strip() for x in terminal_names if str(x).strip()))
    terminal_set = set(terminals)
    allowed = list(dict.fromkeys(str(x).strip() for x in allowed_genes if str(x).strip()))
    allowed_set = set(allowed) | terminal_set

    # Top-N 优先占用别名，使最终显示仍使用 TIDPC 表中的名称。
    alias_to_allowed: dict[str, str] = {}
    for gene in terminals + sorted(allowed_set - terminal_set):
        for alias in extract_gene_alias_keys(gene):
            alias_to_allowed.setdefault(alias, gene)

    node_columns = list(dict.fromkeys(
        [node_id_col]
        + ([node_type_col] if node_type_col else [])
        + ([node_properties_col] if node_properties_col else [])
        + flat_alias_cols
    ))
    id_to_gene: dict[str, str] = {}
    id_to_type: dict[str, str] = {}
    gene_to_node_count: dict[str, int] = {}
    node_rows = 0

    for batch in node_ds.scanner(columns=node_columns, batch_size=65536).to_batches():
        rows = batch.to_pylist()
        node_rows += len(rows)
        for row in rows:
            node_id = normalize_id_key(row.get(node_id_col))
            if node_id is None:
                continue
            node_type = str(row.get(node_type_col, "")).strip() if node_type_col else ""
            id_to_type[node_id] = node_type

            # 已知为疾病/化合物等节点时，不尝试与组学蛋白匹配。
            if node_type_col and node_type and not _is_gene_or_protein_node_type(node_type):
                continue

            matched_gene: str | None = None
            for raw_alias in _node_alias_values_from_row(
                row, flat_alias_cols, node_properties_col
            ):
                for alias in extract_gene_alias_keys(raw_alias):
                    if alias in alias_to_allowed:
                        matched_gene = alias_to_allowed[alias]
                        break
                if matched_gene is not None:
                    break

            # 少数 KG 直接把 symbol 写在节点 ID 中，作为最后回退。
            if matched_gene is None:
                for alias in extract_gene_alias_keys(node_id):
                    if alias in alias_to_allowed:
                        matched_gene = alias_to_allowed[alias]
                        break

            if matched_gene is not None:
                id_to_gene[node_id] = matched_gene
                gene_to_node_count[matched_gene] = gene_to_node_count.get(matched_gene, 0) + 1

    def endpoint_name_fallback(value: object) -> str | None:
        for alias in extract_gene_alias_keys(value):
            if alias in alias_to_allowed:
                return alias_to_allowed[alias]
        return None

    edge_columns = list(dict.fromkeys(
        [source_col, target_col]
        + ([relation_col] if relation_col else [])
        + ([edge_label_col] if edge_label_col else [])
        + ([score_col] if score_col else [])
        + ([edge_properties_col] if edge_properties_col else [])
    ))

    pair_to_score: dict[tuple[str, str], float] = {}
    ppi_rows_before_mapping = 0
    edge_rows = 0

    def scan_edges(use_node_type_fallback: bool = False) -> int:
        nonlocal edge_rows, ppi_rows_before_mapping
        recognized = 0
        scanner = edge_ds.scanner(columns=edge_columns, batch_size=250000)
        for batch in scanner.to_batches():
            frame = batch.to_pandas()
            if not use_node_type_fallback:
                edge_rows += len(frame)

            source_keys = frame[source_col].map(normalize_id_key)
            target_keys = frame[target_col].map(normalize_id_key)

            if use_node_type_fallback:
                mask = (
                    source_keys.map(id_to_type).map(_is_gene_or_protein_node_type)
                    & target_keys.map(id_to_type).map(_is_gene_or_protein_node_type)
                )
            else:
                mask = pd.Series(False, index=frame.index)
                if relation_col is not None:
                    mask |= frame[str(relation_col)].map(_is_ppi_relation_value)
                if edge_label_col is not None:
                    label_norm = frame[str(edge_label_col)].astype(str).map(normalize_column_name)
                    mask |= label_norm.isin({"gengen", "proteinprotein", "ppi"})

            count = int(mask.sum())
            recognized += count
            if not use_node_type_fallback:
                ppi_rows_before_mapping += count
            if count == 0:
                continue

            selected = frame.loc[mask].copy()
            selected_source_keys = source_keys.loc[mask]
            selected_target_keys = target_keys.loc[mask]
            source_gene = selected_source_keys.map(id_to_gene)
            target_gene = selected_target_keys.map(id_to_gene)

            if source_gene.isna().any():
                source_gene = source_gene.fillna(selected[source_col].map(endpoint_name_fallback))
            if target_gene.isna().any():
                target_gene = target_gene.fillna(selected[target_col].map(endpoint_name_fallback))

            mapped = source_gene.notna() & target_gene.notna() & source_gene.ne(target_gene)
            if not mapped.any():
                continue

            mapped_positions = np.flatnonzero(mapped.to_numpy())
            source_values = source_gene.loc[mapped].astype(str).to_numpy()
            target_values = target_gene.loc[mapped].astype(str).to_numpy()
            selected_rows = selected.iloc[mapped_positions].to_dict("records")

            for source, target, row in zip(source_values, target_values, selected_rows):
                if source not in allowed_set or target not in allowed_set:
                    continue
                pair = tuple(sorted((source, target)))
                score = _edge_score_from_row(row, score_col, edge_properties_col)
                old = pair_to_score.get(pair)
                if old is None or score > old:
                    pair_to_score[pair] = score
        return recognized

    recognized = scan_edges(use_node_type_fallback=False)
    relation_fallback = False
    if recognized == 0 and node_type_col is not None:
        # 仅在 relation/label 完全无法识别 PPI 时才做第二遍扫描。
        relation_fallback = True
        pair_to_score.clear()
        scan_edges(use_node_type_fallback=True)

    out = pd.DataFrame(
        [
            {"Source": pair[0], "Target": pair[1], "Relation": "protein_protein", "Score": score}
            for pair, score in sorted(pair_to_score.items())
        ],
        columns=["Source", "Target", "Relation", "Score"],
    )

    degree: dict[str, int] = {gene: 0 for gene in allowed_set}
    for source, target in pair_to_score:
        degree[source] = degree.get(source, 0) + 1
        degree[target] = degree.get(target, 0) + 1

    report = pd.DataFrame([
        {
            "Protein": gene,
            "Is_TopN": gene in terminal_set,
            "Matched_KG_Node_Count": int(gene_to_node_count.get(gene, 0)),
            "PPI_Degree_Within_Measured_Proteins": int(degree.get(gene, 0)),
            "Mapping_Status": (
                "matched_with_measured_ppi"
                if degree.get(gene, 0) > 0
                else "matched_but_no_measured_ppi"
                if gene_to_node_count.get(gene, 0) > 0
                else "not_matched_to_kg_node"
            ),
        }
        for gene in terminals + sorted(allowed_set - terminal_set)
    ])

    diagnostics: dict[str, object] = {
        "KG_Node_Rows": int(node_rows),
        "KG_Edge_Rows": int(edge_rows if edge_rows else edge_ds.count_rows()),
        "Node_Schema": ",".join(node_names),
        "Node_Gene_Symbol_Source": (
            f"{node_properties_col}.symbol/aliases" if node_properties_col else "flat alias columns"
        ),
        "PPI_Rows_Before_Gene_Mapping": int(ppi_rows_before_mapping),
        "Relation_Filter_Fell_Back_To_Node_Types": bool(relation_fallback),
        "Allowed_Measured_Proteins": int(len(allowed_set)),
        "Allowed_Proteins_Matched_To_KG_Nodes": int(sum(gene_to_node_count.get(g, 0) > 0 for g in allowed_set)),
        "Allowed_Proteins_With_Measured_PPI": int(sum(degree.get(g, 0) > 0 for g in allowed_set)),
        "Mapped_Measured_PPI_Edges": int(len(pair_to_score)),
        "TopN_Matched_To_KG_Nodes": int(sum(gene_to_node_count.get(g, 0) > 0 for g in terminal_set)),
        "TopN_With_Measured_PPI": int(sum(degree.get(g, 0) > 0 for g in terminal_set)),
    }
    return out, diagnostics, report


# -----------------------------------------------------------------------------
# 文件发现
# -----------------------------------------------------------------------------

def _csv_header_columns(path: Path) -> list[str]:
    """只读取 CSV 表头；兼容 UTF-8 BOM 与常见制表符文件。"""
    errors: list[str] = []
    for sep in (None, ",", "\t"):
        try:
            kwargs = {"encoding": "utf-8-sig", "nrows": 0}
            if sep is None:
                kwargs.update({"sep": None, "engine": "python"})
            else:
                kwargs["sep"] = sep
            df = pd.read_csv(path, **kwargs)
            cols = [str(c).replace("\ufeff", "").strip() for c in df.columns]
            if len(cols) > 1 or sep == "\t":
                return cols
        except Exception as exc:
            errors.append(str(exc))
    raise ValueError(f"无法读取 CSV 表头：{path}；{'; '.join(errors[:2])}")


def _has_alias(columns: Iterable[str], aliases: Iterable[str]) -> bool:
    normalized = {normalize_column_name(c) for c in columns}
    return any(normalize_column_name(alias) in normalized for alias in aliases)


def is_valid_rank_file(path: Path) -> bool:
    """Candidates_Rank 文件必须同时包含蛋白列与 TIDPC_Rank。"""
    try:
        columns = _csv_header_columns(path)
    except Exception:
        return False
    has_gene = _has_alias(
        columns,
        ["Gene", "Gene Symbol", "Gene_Symbol", "Symbol", "Node_Name", "Protein"],
    )
    has_rank = _has_alias(columns, ["TIDPC_Rank", "TIDPC Rank", "TIDPCRank"])
    return has_gene and has_rank


def score_rank_file(path: Path, compound: str) -> tuple[int, float, str]:
    name = path.name.lower()
    stem = path.stem.lower()
    compound_l = compound.lower()
    score = 0
    exact_stems = {
        f"{compound_l}_candidates_rank",
        f"{compound_l}-candidates-rank",
        f"{compound_l} candidates rank",
        f"{compound_l}_candidate_rank",
    }
    if stem in exact_stems:
        score += 2000
    if compound_l in name:
        score += 300
    if "candidates_rank" in stem or "candidates-rank" in stem:
        score += 800
    elif "candidate" in stem and "rank" in stem:
        score += 500
    if "tidpc" in stem:
        score += 100
    if "core_subnetwork" in stem or "mapping_diagnostics" in stem:
        score -= 1000
    if is_valid_rank_file(path):
        score += 1500
    else:
        score -= 5000
    return score, path.stat().st_mtime, path.name


def find_rank_file(compound_dir: Path, compound: str) -> Path:
    """查找真正包含 TIDPC_Rank 的候选排序文件，避免误选社区节点表。"""
    if not compound_dir.is_dir():
        raise FileNotFoundError(f"找不到化合物目录：{compound_dir}")

    preferred = [
        compound_dir / f"{compound}_Candidates_Rank.csv",
        compound_dir / f"{compound}_Candidate_Rank.csv",
    ]
    for path in preferred:
        if path.is_file() and is_valid_rank_file(path):
            return path

    candidates = [
        path for path in compound_dir.rglob("*.csv")
        if is_valid_rank_file(path)
    ]
    if not candidates:
        csv_preview: list[str] = []
        for path in list(compound_dir.rglob("*.csv"))[:20]:
            try:
                csv_preview.append(f"{path.name}: {_csv_header_columns(path)}")
            except Exception:
                csv_preview.append(f"{path.name}: <无法读取表头>")
        raise FileNotFoundError(
            f"在 {compound_dir} 中未找到同时包含 Gene 和 TIDPC_Rank 的候选排序文件。\n"
            f"期望文件名类似：{compound}_Candidates_Rank.csv\n"
            "已发现文件示例：\n  - " + "\n  - ".join(csv_preview)
        )

    candidates.sort(key=lambda path: score_rank_file(path, compound), reverse=True)
    return candidates[0]

def score_candidate_file(path: Path, compound: str, kind: str) -> tuple[int, float, str]:
    name = path.name.lower()
    stem = path.stem.lower()
    compound_l = compound.lower()
    kind_l = kind.lower()
    score = 0

    exact_stems = {
        f"{compound_l}_subnetwork_{kind_l}",
        f"{compound_l}-subnetwork-{kind_l}",
        f"{compound_l} subnetwork {kind_l}",
    }
    if stem in exact_stems:
        score += 1000
    if compound_l in name:
        score += 100
    if "subnetwork" in name:
        score += 80
    if kind_l in name:
        score += 80
    if "core_subnetwork" in name or "coresubnetwork" in name:
        score -= 500
    if re.search(r"\(\d+\)", stem):
        score -= 2
    return score, path.stat().st_mtime, path.name


def find_network_file(compound_dir: Path, compound: str, kind: str) -> Path:
    if not compound_dir.is_dir():
        raise FileNotFoundError(f"找不到化合物目录：{compound_dir}")

    candidates = [
        p for p in compound_dir.rglob("*.csv")
        if kind.lower() in p.name.lower()
        and "subnetwork" in p.name.lower()
        and "core_subnetwork" not in p.name.lower()
        and "coresubnetwork" not in p.name.lower()
    ]
    if not candidates:
        candidates = [
            p for p in compound_dir.rglob("*.csv")
            if kind.lower() in p.name.lower()
            and "core_subnetwork" not in p.name.lower()
            and "coresubnetwork" not in p.name.lower()
        ]
    if not candidates:
        raise FileNotFoundError(
            f"在 {compound_dir} 中未找到 {kind} CSV 文件。"
        )

    candidates.sort(
        key=lambda p: score_candidate_file(p, compound, kind),
        reverse=True,
    )
    selected = candidates[0]
    if len(candidates) > 1:
        top_score = score_candidate_file(selected, compound, kind)[0]
        if sum(
            score_candidate_file(p, compound, kind)[0] == top_score
            for p in candidates
        ) > 1:
            warnings.warn(
                f"发现多个可能的 {kind} 文件，自动选择：{selected.name}",
                stacklevel=2,
            )
    return selected


# -----------------------------------------------------------------------------
# 节点和边预处理
# -----------------------------------------------------------------------------

def resolve_node_columns(nodes_df: pd.DataFrame) -> dict[str, str | None]:
    return {
        "name": resolve_column(
            nodes_df,
            ["Node_Name", "Node Name", "Gene Symbol", "Gene", "Symbol"],
        ),
        "rank": resolve_column(
            nodes_df,
            ["TIDPC_Rank", "TIDPC Rank", "TIDPCRank"],
        ),
        "candidate": resolve_column(
            nodes_df,
            ["Is_Candidate", "Is Candidate", "Candidate"],
            required=False,
        ),
        "score": resolve_column(
            nodes_df,
            ["TIDPC_Score", "TIDPC Score", "TIDPC_NormalizedMean"],
            required=False,
        ),
        "disease": resolve_column(
            nodes_df,
            ["Is_Disease", "Is Disease", "Disease"],
            required=False,
        ),
        "role": resolve_column(
            nodes_df,
            ["Node_Role", "Node Role", "Role", "Type"],
            required=False,
        ),
    }


def resolve_edge_columns(edges_df: pd.DataFrame) -> dict[str, str | None]:
    return {
        "source": resolve_column(
            edges_df,
            ["Source", "Source_Name", "From", "Node1", "Protein1"],
        ),
        "target": resolve_column(
            edges_df,
            ["Target", "Target_Name", "To", "Node2", "Protein2"],
        ),
        "relation": resolve_column(
            edges_df,
            ["Relation", "Edge_Type", "Type"],
            required=False,
        ),
        "score": resolve_column(
            edges_df,
            ["Score", "Weight", "Edge_Weight"],
            required=False,
        ),
    }


def prepare_nodes(
    nodes_df: pd.DataFrame,
    cols: dict[str, str | None],
) -> pd.DataFrame:
    work = nodes_df.copy()
    name_col = str(cols["name"])
    rank_col = str(cols["rank"])

    work[name_col] = work[name_col].astype(str).str.strip()
    work[rank_col] = pd.to_numeric(work[rank_col], errors="coerce")
    if cols["score"] is not None:
        work[str(cols["score"])] = pd.to_numeric(
            work[str(cols["score"])], errors="coerce"
        )

    work = work.loc[
        work[name_col].ne("")
        & work[name_col].str.lower().ne("nan")
    ].copy()

    sort_cols = [rank_col]
    ascending = [True]
    if cols["score"] is not None:
        sort_cols.append(str(cols["score"]))
        ascending.append(False)
    sort_cols.append(name_col)
    ascending.append(True)

    work = work.sort_values(
        sort_cols,
        ascending=ascending,
        na_position="last",
        kind="mergesort",
    )
    return work.drop_duplicates(name_col, keep="first")


def prepare_edges(
    edges_df: pd.DataFrame,
    cols: dict[str, str | None],
) -> pd.DataFrame:
    source_col = str(cols["source"])
    target_col = str(cols["target"])
    work = edges_df.copy()

    work[source_col] = work[source_col].astype(str).str.strip()
    work[target_col] = work[target_col].astype(str).str.strip()
    work = work.loc[
        work[source_col].ne("")
        & work[target_col].ne("")
        & work[source_col].str.lower().ne("nan")
        & work[target_col].str.lower().ne("nan")
        & work[source_col].ne(work[target_col])
    ].copy()

    endpoints = work[[source_col, target_col]].to_numpy(dtype=str)
    canonical = np.sort(endpoints, axis=1)
    work["_U"] = canonical[:, 0]
    work["_V"] = canonical[:, 1]

    if cols["score"] is not None:
        score_col = str(cols["score"])
        work[score_col] = pd.to_numeric(work[score_col], errors="coerce")
        work = work.sort_values(score_col, ascending=False, na_position="last")

    work = work.drop_duplicates(["_U", "_V"], keep="first")
    work[source_col] = work["_U"]
    work[target_col] = work["_V"]
    return work.drop(columns=["_U", "_V"])


def node_is_disease(
    row: pd.Series | None,
    cols: dict[str, str | None],
) -> bool:
    if row is None:
        return False
    if cols["disease"] is not None:
        if parse_bool_value(row.get(str(cols["disease"]))):
            return True
    if cols["role"] is not None:
        role = str(row.get(str(cols["role"]), "")).strip().lower()
        if "disease" in role:
            return True
    return False


def node_is_candidate_protein(
    row: pd.Series,
    cols: dict[str, str | None],
) -> bool:
    """判断节点是否为通过筛选的 candidate 蛋白。"""
    if node_is_disease(row, cols):
        return False
    if cols["candidate"] is not None:
        return parse_bool_value(row.get(str(cols["candidate"])))
    if cols["role"] is not None:
        role = str(row.get(str(cols["role"]), "")).strip().lower()
        return "candidate" in role and "protein" in role
    return False


# 向后兼容旧函数名；在 v5.3 中 omics 不再等同于 candidate。
def node_is_omics_protein(
    row: pd.Series,
    cols: dict[str, str | None],
) -> bool:
    return node_is_candidate_protein(row, cols)


def select_top_nodes(
    nodes_df: pd.DataFrame,
    cols: dict[str, str | None],
    top_n: int,
    include_ties: bool,
) -> pd.DataFrame:
    if top_n < 1:
        raise ValueError("--top-n 必须大于或等于 1。")

    name_col = str(cols["name"])
    rank_col = str(cols["rank"])
    work = nodes_df.copy()

    if cols["candidate"] is not None:
        work = work.loc[
            parse_bool_series(work[str(cols["candidate"])])
        ].copy()
    else:
        work = work.loc[
            work.apply(lambda row: node_is_omics_protein(row, cols), axis=1)
        ].copy()

    work = work.loc[work[rank_col].notna()].copy()
    work = work.loc[
        ~work.apply(lambda row: node_is_disease(row, cols), axis=1)
    ].copy()
    if work.empty:
        raise ValueError("节点文件中没有可用的候选蛋白及 TIDPC_Rank。")

    if include_ties and len(work) > top_n:
        cutoff = float(work.iloc[top_n - 1][rank_col])
        selected = work.loc[work[rank_col] <= cutoff].copy()
    else:
        selected = work.head(top_n).copy()

    selected.insert(0, "Core_Order", np.arange(1, len(selected) + 1))
    selected.insert(1, "Selection_Type", "TIDPC_TopN")
    return selected


def build_connector_graph(
    all_nodes: pd.DataFrame,
    node_cols: dict[str, str | None],
    ppi_edges: pd.DataFrame,
    edge_cols: dict[str, str | None],
    connector_pool: str,
    measured_genes: set[str] | None = None,
    terminal_names: Iterable[str] | None = None,
) -> nx.Graph:
    """构建连接图。

    connector_pool="measured-omics"：允许完整组学表中的全部实测蛋白，
    无论 Is_Candidate 是否为 True；
    connector_pool="candidate-only"：仅允许 Candidates_Rank.csv 中的候选蛋白。
    """
    name_col = str(node_cols["name"])
    source_col = str(edge_cols["source"])
    target_col = str(edge_cols["target"])
    terminal_set = set(map(str, terminal_names or []))

    node_lookup: dict[str, dict] = {
        str(row[name_col]): row.to_dict()
        for _, row in all_nodes.iterrows()
        if not node_is_disease(row, node_cols)
    }

    if connector_pool == "measured-omics":
        if measured_genes is None:
            raise ValueError("measured-omics 模式需要完整组学蛋白集合。")
        allowed_set = {str(g).strip() for g in measured_genes if str(g).strip()}
        # Top-N 理论上均来自组学表；为避免命名或缺失导致意外删除，强制加入终端。
        allowed_set |= terminal_set
    elif connector_pool in {"candidate-only", "candidates-only"}:
        allowed_set = {
            str(row[name_col])
            for _, row in all_nodes.iterrows()
            if node_is_candidate_protein(row, node_cols)
        }
        allowed_set |= terminal_set
    elif connector_pool == "subnetwork-proteins":
        allowed_set = set(node_lookup) | terminal_set
    else:
        raise ValueError(f"未知 connector_pool：{connector_pool}")

    work = ppi_edges.copy()
    if edge_cols["relation"] is not None:
        relation_col = str(edge_cols["relation"])
        relation_norm = work[relation_col].astype(str).map(normalize_column_name)
        work = work.loc[relation_norm.eq("proteinprotein")].copy()

    work = work.loc[
        work[source_col].astype(str).isin(allowed_set)
        & work[target_col].astype(str).isin(allowed_set)
    ].copy()

    graph = nx.Graph()
    # 将全部实测蛋白加入允许图。没有 PPI 的蛋白会作为孤立节点保留，
    # 这样日志中的“允许连接图节点数”真实反映组学连接池，而不是只显示 Top-N。
    graph.add_nodes_from(sorted(allowed_set | terminal_set))
    for node in graph.nodes:
        graph.nodes[node].update(node_lookup.get(node, {}))

    sort_cols = [source_col, target_col]
    if edge_cols["score"] is not None:
        sort_cols.append(str(edge_cols["score"]))
    work = work.sort_values(sort_cols, kind="mergesort")
    for _, row in work.iterrows():
        source = str(row[source_col])
        target = str(row[target_col])
        score = 1.0
        if edge_cols["score"] is not None:
            value = pd.to_numeric(
                pd.Series([row[str(edge_cols["score"])]], dtype="object"),
                errors="coerce",
            ).iloc[0]
            if pd.notna(value):
                score = float(value)
        graph.add_edge(source, target, evidence_score=score, weight=1.0)

    return graph


# -----------------------------------------------------------------------------
# 可连接 Top-N 分组与最少连接节点
# -----------------------------------------------------------------------------

def select_largest_connectable_top_group(
    graph: nx.Graph,
    terminals: list[str],
) -> tuple[list[str], list[str], list[list[str]]]:
    """
    在完整连接图中寻找包含 Top-N 数量最多的连通分量。

    正常情况下，通过加入组学蛋白后所有 Top-N 都会落入同一分量；只有当
    某个节点在该蛋白图中完全不可达时才会被抛弃。
    """
    component_id: dict[str, int] = {}
    for cid, component in enumerate(nx.connected_components(graph)):
        for node in component:
            component_id[node] = cid

    groups_by_id: dict[object, list[str]] = {}
    for index, terminal in enumerate(terminals):
        key: object
        if terminal in component_id:
            key = component_id[terminal]
        else:
            key = ("missing", index)
        groups_by_id.setdefault(key, []).append(terminal)

    groups = list(groups_by_id.values())
    if not groups:
        raise RuntimeError("没有可用于构建 Core subnetwork 的 Top-N 节点。")

    rank_order = {name: i for i, name in enumerate(terminals)}
    groups.sort(
        key=lambda group: (
            -len(group),
            sum(rank_order[name] for name in group),
            tuple(rank_order[name] for name in group),
        )
    )
    retained = groups[0]
    retained_set = set(retained)
    dropped = [name for name in terminals if name not in retained_set]
    return retained, dropped, groups


def _ordered_graph_nodes(
    graph: nx.Graph,
    terminals: list[str],
    node_cols: dict[str, str | None],
) -> list[str]:
    """稳定排序，使最少节点解在并列时优先选择 TIDPC 排名更靠前的蛋白。"""
    terminal_order = {name: i for i, name in enumerate(terminals)}
    rank_col = str(node_cols["rank"])
    score_col = str(node_cols["score"]) if node_cols["score"] is not None else None

    def key(name: str) -> tuple:
        attrs = graph.nodes[name]
        if name in terminal_order:
            return (0, terminal_order[name], 0.0, name)
        rank = attrs.get(rank_col, np.inf)
        try:
            rank_value = float(rank) if pd.notna(rank) else float("inf")
        except (TypeError, ValueError):
            rank_value = float("inf")
        score_value = 0.0
        if score_col is not None:
            score = attrs.get(score_col, 0.0)
            try:
                score_value = float(score) if pd.notna(score) else 0.0
            except (TypeError, ValueError):
                score_value = 0.0
        return (1, rank_value, -score_value, name)

    return sorted(graph.nodes(), key=key)


def steiner_min_connectors_exact(
    graph: nx.Graph,
    terminals: list[str],
    node_cols: dict[str, str | None],
) -> tuple[set[str], list[tuple[str, str]], int]:
    """
    精确求解最少新增蛋白节点的 Steiner 子图。

    Top-N 终端节点成本为 0，其它蛋白节点成本为 1，因此优化目标严格为
    “新增蛋白节点数量最少”。Top-N 默认仅 10 个，动态规划规模可控。
    """
    terminals = list(dict.fromkeys(terminals))
    if len(terminals) == 1:
        return {terminals[0]}, [], 0
    if len(terminals) > 15:
        warnings.warn(
            "Top-N（含并列）超过 15 个，精确 Steiner 动态规划可能较慢。",
            stacklevel=2,
        )

    nodes = _ordered_graph_nodes(graph, terminals, node_cols)
    node_index = {name: i for i, name in enumerate(nodes)}
    costs = {name: (0 if name in terminals else 1) for name in nodes}

    terminal_count = len(terminals)
    full_mask = (1 << terminal_count) - 1
    infinity = 10**9
    n_nodes = len(nodes)

    dp = [[infinity] * n_nodes for _ in range(full_mask + 1)]
    parent_move: list[list[int | None]] = [
        [None] * n_nodes for _ in range(full_mask + 1)
    ]
    parent_merge: list[list[tuple[int, int] | None]] = [
        [None] * n_nodes for _ in range(full_mask + 1)
    ]

    ordered_neighbors = {
        node: sorted(graph.neighbors(node), key=lambda x: node_index[x])
        for node in nodes
    }

    def relax(mask: int) -> None:
        queue: list[tuple[int, int]] = []
        for i, distance in enumerate(dp[mask]):
            if distance < infinity:
                heapq.heappush(queue, (distance, i))

        while queue:
            distance, current_i = heapq.heappop(queue)
            if distance != dp[mask][current_i]:
                continue
            current = nodes[current_i]
            for neighbor in ordered_neighbors[current]:
                neighbor_i = node_index[neighbor]
                new_distance = distance + costs[neighbor]
                if new_distance < dp[mask][neighbor_i]:
                    dp[mask][neighbor_i] = new_distance
                    parent_move[mask][neighbor_i] = current_i
                    parent_merge[mask][neighbor_i] = None
                    heapq.heappush(queue, (new_distance, neighbor_i))

    for terminal_i, terminal in enumerate(terminals):
        mask = 1 << terminal_i
        dp[mask][node_index[terminal]] = 0
        relax(mask)

    for mask in range(1, full_mask + 1):
        if mask & (mask - 1) == 0:
            continue

        subset = (mask - 1) & mask
        while subset:
            other = mask ^ subset
            if other and subset < other:
                for i, node in enumerate(nodes):
                    if dp[subset][i] >= infinity or dp[other][i] >= infinity:
                        continue
                    candidate = dp[subset][i] + dp[other][i] - costs[node]
                    if candidate < dp[mask][i]:
                        dp[mask][i] = candidate
                        parent_merge[mask][i] = (subset, other)
                        parent_move[mask][i] = None
            subset = (subset - 1) & mask
        relax(mask)

    end_i = min(range(n_nodes), key=lambda i: (dp[full_mask][i], i))
    best_cost = dp[full_mask][end_i]
    if best_cost >= infinity:
        raise RuntimeError("未找到连接保留 Top-N 节点的组学蛋白子图。")

    sys.setrecursionlimit(max(sys.getrecursionlimit(), 10000))

    @lru_cache(maxsize=None)
    def recover(
        mask: int,
        node_i: int,
    ) -> tuple[frozenset[str], frozenset[tuple[str, str]]]:
        node = nodes[node_i]
        move = parent_move[mask][node_i]
        merge = parent_merge[mask][node_i]

        if move is not None:
            previous_nodes, previous_edges = recover(mask, move)
            previous_node = nodes[move]
            edge = tuple(sorted((previous_node, node)))
            return (
                frozenset(set(previous_nodes) | {node}),
                frozenset(set(previous_edges) | {edge}),
            )

        if merge is not None:
            left_mask, right_mask = merge
            left_nodes, left_edges = recover(left_mask, node_i)
            right_nodes, right_edges = recover(right_mask, node_i)
            return (
                frozenset(set(left_nodes) | set(right_nodes) | {node}),
                frozenset(set(left_edges) | set(right_edges)),
            )

        return frozenset({node}), frozenset()

    selected_nodes, selected_edges = recover(full_mask, end_i)
    selected_node_set = set(selected_nodes)
    edge_list = sorted(selected_edges)
    added_count = sum(name not in terminals for name in selected_node_set)
    return selected_node_set, edge_list, added_count


def _prune_nonterminal_leaves(graph: nx.Graph, terminals: set[str]) -> nx.Graph:
    pruned = graph.copy()
    queue = [node for node in pruned.nodes if node not in terminals and pruned.degree(node) <= 1]
    while queue:
        node = queue.pop()
        if node not in pruned or node in terminals or pruned.degree(node) > 1:
            continue
        neighbors = list(pruned.neighbors(node))
        pruned.remove_node(node)
        for neighbor in neighbors:
            if neighbor in pruned and neighbor not in terminals and pruned.degree(neighbor) <= 1:
                queue.append(neighbor)
    return pruned


def steiner_connectors_metric_closure(
    graph: nx.Graph,
    terminals: list[str],
) -> tuple[set[str], list[tuple[str, str]], int]:
    """适用于大型实测蛋白图的确定性 Steiner 近似。"""
    terminals = list(dict.fromkeys(terminals))
    terminal_set = set(terminals)
    if len(terminals) == 1:
        return terminal_set, [], 0

    metric = nx.Graph()
    paths: dict[tuple[str, str], list[str]] = {}
    for i, source in enumerate(terminals):
        lengths = nx.single_source_shortest_path_length(graph, source)
        for target in terminals[i + 1:]:
            if target not in lengths:
                raise RuntimeError(f"Top-N 节点 {source} 与 {target} 在允许的蛋白图中不可达。")
            path = nx.shortest_path(graph, source, target)
            key = tuple(sorted((source, target)))
            paths[key] = path
            metric.add_edge(source, target, weight=len(path) - 1)

    metric_tree = nx.minimum_spanning_tree(metric, weight="weight")
    selected_edges: set[tuple[str, str]] = set()
    for source, target in metric_tree.edges():
        path = paths[tuple(sorted((source, target)))]
        selected_edges.update(
            tuple(sorted((u, v)))
            for u, v in zip(path[:-1], path[1:])
        )

    subgraph = nx.Graph()
    subgraph.add_edges_from(selected_edges)
    subgraph.add_nodes_from(terminals)
    if subgraph.number_of_edges() > 0:
        subgraph = nx.minimum_spanning_tree(subgraph)
    subgraph = _prune_nonterminal_leaves(subgraph, terminal_set)
    edge_list = sorted(tuple(sorted(edge)) for edge in subgraph.edges())
    selected_nodes = set(subgraph.nodes())
    added_count = len(selected_nodes - terminal_set)
    return selected_nodes, edge_list, added_count


def steiner_connectors_greedy(
    graph: nx.Graph,
    terminals: list[str],
) -> tuple[set[str], list[tuple[str, str]], int]:
    """以每个终端为起点尝试贪心连接，取新增节点最少的结果。"""
    terminals = list(dict.fromkeys(terminals))
    terminal_set = set(terminals)
    best: tuple[int, int, tuple[str, ...], set[str], list[tuple[str, str]]] | None = None

    for seed in terminals:
        tree_nodes = {seed}
        tree_edges: set[tuple[str, str]] = set()
        remaining = set(terminals) - tree_nodes
        while remaining:
            # 多源 BFS 到所有节点；无权 PPI 图中距离即新增路径边数。
            distances = nx.multi_source_dijkstra_path_length(graph, tree_nodes, weight=None)
            reachable = [t for t in remaining if t in distances]
            if not reachable:
                raise RuntimeError("允许的蛋白图中存在无法连接的 Top-N 节点。")
            target = min(reachable, key=lambda t: (distances[t], terminals.index(t), t))
            # 从目标到当前树中距离最近的节点，选择稳定的最短路径。
            anchor = min(
                tree_nodes,
                key=lambda node: (
                    nx.shortest_path_length(graph, target, node),
                    node,
                ),
            )
            path = nx.shortest_path(graph, target, anchor)
            tree_nodes.update(path)
            tree_edges.update(tuple(sorted((u, v))) for u, v in zip(path[:-1], path[1:]))
            remaining.remove(target)

        subgraph = nx.Graph()
        subgraph.add_nodes_from(tree_nodes)
        subgraph.add_edges_from(tree_edges)
        if subgraph.number_of_edges() > 0:
            subgraph = nx.minimum_spanning_tree(subgraph)
        subgraph = _prune_nonterminal_leaves(subgraph, terminal_set)
        selected_nodes = set(subgraph.nodes())
        edges = sorted(tuple(sorted(edge)) for edge in subgraph.edges())
        added = len(selected_nodes - terminal_set)
        key = (added, len(edges), tuple(sorted(selected_nodes)), selected_nodes, edges)
        if best is None or key[:3] < best[:3]:
            best = key

    if best is None:
        raise RuntimeError("未找到连接 Top-N 的蛋白子图。")
    return best[3], best[4], best[0]


def steiner_min_connectors(
    graph: nx.Graph,
    terminals: list[str],
    node_cols: dict[str, str | None],
    mode: str = "auto",
    exact_max_nodes: int = 350,
) -> tuple[set[str], list[tuple[str, str]], int, str]:
    """小图精确求解，大图使用多策略近似并选新增节点最少者。"""
    if mode not in {"auto", "exact", "approx"}:
        raise ValueError(f"未知 Steiner 模式：{mode}")

    if mode == "exact" or (mode == "auto" and graph.number_of_nodes() <= exact_max_nodes):
        nodes, edges, count = steiner_min_connectors_exact(graph, terminals, node_cols)
        return nodes, edges, count, "exact-node-weighted-Steiner-DP"

    candidates = []
    for method_name, solver in (
        ("metric-closure-MST", steiner_connectors_metric_closure),
        ("multi-seed-greedy", steiner_connectors_greedy),
    ):
        try:
            nodes, edges, count = solver(graph, terminals)
            candidates.append((count, len(edges), tuple(sorted(nodes)), nodes, edges, method_name))
        except Exception as exc:
            warnings.warn(f"Steiner 近似方法 {method_name} 失败：{exc}", stacklevel=2)

    if not candidates:
        raise RuntimeError("所有 Steiner 连接方法均失败。")
    best = min(candidates, key=lambda item: item[:3])
    return best[3], best[4], best[0], best[5]


# -----------------------------------------------------------------------------
# 最终节点与边
# -----------------------------------------------------------------------------

def build_final_nodes(
    all_nodes: pd.DataFrame,
    node_cols: dict[str, str | None],
    retained_top_nodes: pd.DataFrame,
    added_nodes: list[str],
    omics_df: pd.DataFrame | None = None,
    omics_gene_col: str | None = None,
) -> pd.DataFrame:
    name_col = str(node_cols["name"])
    top_output = retained_top_nodes.copy()
    top_output["Selection_Type"] = "TIDPC_TopN"
    top_output["Connector_Order"] = np.nan
    top_output["Connector_From_Measured_Omics"] = False

    if not added_nodes:
        return top_output

    lookup = all_nodes.set_index(name_col, drop=False)
    omics_lookup = None
    if omics_df is not None and omics_gene_col is not None and omics_gene_col in omics_df.columns:
        omics_work = omics_df.copy()
        omics_work[omics_gene_col] = omics_work[omics_gene_col].astype(str).str.strip()
        omics_lookup = omics_work.drop_duplicates(omics_gene_col).set_index(omics_gene_col, drop=False)

    connector_rows: list[pd.Series] = []
    for order, name in enumerate(added_nodes, start=1):
        if name in lookup.index:
            row = lookup.loc[name]
            if isinstance(row, pd.DataFrame):
                row = row.iloc[0]
            row = row.copy()
        else:
            row = pd.Series({name_col: name})
            if node_cols["candidate"] is not None:
                row[str(node_cols["candidate"])] = False
            if node_cols["disease"] is not None:
                row[str(node_cols["disease"])] = False
            if node_cols["role"] is not None:
                row[str(node_cols["role"])] = "measured_omics_protein"

        # 对仅存在于原始组学表、未导出到 Subnetwork_Nodes 的蛋白，附加组学字段。
        if omics_lookup is not None and name in omics_lookup.index:
            omics_row = omics_lookup.loc[name]
            if isinstance(omics_row, pd.DataFrame):
                omics_row = omics_row.iloc[0]
            for column, value in omics_row.items():
                output_column = f"Omics_{column}"
                if output_column not in row.index:
                    row[output_column] = value

        row["Core_Order"] = np.nan
        row["Selection_Type"] = "Added_Measured_Omics_Protein"
        row["Connector_Order"] = order
        row["Connector_From_Measured_Omics"] = True
        connector_rows.append(row)

    connector_df = pd.DataFrame(connector_rows)
    columns = list(dict.fromkeys(list(top_output.columns) + list(connector_df.columns)))
    return pd.concat(
        [
            top_output.reindex(columns=columns),
            connector_df.reindex(columns=columns),
        ],
        ignore_index=True,
    )


def build_final_edges(
    all_edges: pd.DataFrame,
    edge_cols: dict[str, str | None],
    tree_edges: list[tuple[str, str]],
    retained_top_names: list[str],
) -> pd.DataFrame:
    """保留全部 TopN-TopN 边，并加入最小 Steiner 连接路径中的边。"""
    source_col = str(edge_cols["source"])
    target_col = str(edge_cols["target"])
    top_set = set(retained_top_names)
    tree_set = {tuple(sorted(edge)) for edge in tree_edges}

    work = all_edges.copy()
    if edge_cols["relation"] is not None:
        relation_col = str(edge_cols["relation"])
        relation_norm = work[relation_col].astype(str).map(normalize_column_name)
        work = work.loc[relation_norm.eq("proteinprotein")].copy()

    pairs = np.sort(
        work[[source_col, target_col]].astype(str).to_numpy(),
        axis=1,
    )
    work["_PAIR"] = list(map(tuple, pairs))

    direct_top_pairs = {
        pair
        for pair in work["_PAIR"]
        if pair[0] in top_set and pair[1] in top_set
    }
    selected_pairs = direct_top_pairs | tree_set
    if not selected_pairs:
        return pd.DataFrame(
            columns=list(all_edges.columns) + ["Core_Edge_Type"]
        )

    result = work.loc[work["_PAIR"].isin(selected_pairs)].copy()
    result["Core_Edge_Type"] = [
        "TopN_TopN"
        if source in top_set and target in top_set
        else "Minimum_Connector_Path"
        for source, target in result["_PAIR"]
    ]
    result = result.drop_duplicates("_PAIR", keep="first")
    return result.drop(columns=["_PAIR"])


# -----------------------------------------------------------------------------
# 均匀布局
# -----------------------------------------------------------------------------

def _normalize_positions(
    graph: nx.Graph,
    raw: dict[str, np.ndarray],
) -> dict[str, np.ndarray]:
    nodes = list(graph.nodes())
    coords = np.vstack([raw[node] for node in nodes]).astype(float)
    coords -= coords.mean(axis=0)
    span = np.ptp(coords, axis=0)
    scale = max(float(span.max()), 1e-9)
    coords /= scale
    return {node: coords[i] for i, node in enumerate(nodes)}


def _refine_node_separation(
    graph: nx.Graph,
    initial: dict[str, np.ndarray],
    min_distance: float,
    iterations: int = 700,
) -> dict[str, np.ndarray]:
    """通过节点间排斥和边长约束消除节点碰撞。"""
    nodes = list(graph.nodes())
    index = {node: i for i, node in enumerate(nodes)}
    coords = np.vstack([initial[node] for node in nodes]).astype(float)
    n = len(nodes)
    if n <= 1:
        return {nodes[0]: coords[0]} if n == 1 else {}

    edges = [(index[u], index[v]) for u, v in graph.edges()]
    target_edge_length = max(1.30 * min_distance, min_distance + 0.25)

    for iteration in range(iterations):
        displacement = np.zeros_like(coords)

        # 所有节点间排斥；距离低于阈值时施加强排斥。
        for i in range(n):
            for j in range(i + 1, n):
                delta = coords[i] - coords[j]
                distance = float(np.linalg.norm(delta))
                if distance < 1e-10:
                    angle = 2 * math.pi * (i + 1) / (n + 1) + j * 0.173
                    direction = np.array([math.cos(angle), math.sin(angle)])
                    distance = 1e-6
                else:
                    direction = delta / distance

                if distance < min_distance:
                    force = 0.55 * (min_distance - distance)
                else:
                    force = 0.0035 / max(distance * distance, 0.04)
                displacement[i] += direction * force
                displacement[j] -= direction * force

        # 边作为弹簧，使相邻节点距离保持相对均匀。
        for i, j in edges:
            delta = coords[j] - coords[i]
            distance = float(np.linalg.norm(delta))
            if distance < 1e-10:
                continue
            direction = delta / distance
            force = 0.035 * (distance - target_edge_length)
            displacement[i] += direction * force
            displacement[j] -= direction * force

        # 轻微向中心收缩，避免无限扩散。
        displacement -= coords * 0.0025
        step = 0.23 * (1.0 - iteration / iterations) + 0.025
        coords += np.clip(displacement, -0.30, 0.30) * step
        coords -= coords.mean(axis=0)

    # 最终硬性消除仍然过近的节点。
    for _ in range(120):
        moved = False
        for i in range(n):
            for j in range(i + 1, n):
                delta = coords[i] - coords[j]
                distance = float(np.linalg.norm(delta))
                if distance >= min_distance or distance < 1e-12:
                    continue
                direction = delta / distance
                shift = 0.51 * (min_distance - distance)
                coords[i] += direction * shift
                coords[j] -= direction * shift
                moved = True
        coords -= coords.mean(axis=0)
        if not moved:
            break

    return {node: coords[i] for i, node in enumerate(nodes)}


def _segments_cross(a: np.ndarray, b: np.ndarray, c: np.ndarray, d: np.ndarray) -> bool:
    def orientation(p: np.ndarray, q: np.ndarray, r: np.ndarray) -> float:
        qp = q - p
        rp = r - p
        return float(qp[0] * rp[1] - qp[1] * rp[0])

    o1 = orientation(a, b, c)
    o2 = orientation(a, b, d)
    o3 = orientation(c, d, a)
    o4 = orientation(c, d, b)
    return (o1 > 0) != (o2 > 0) and (o3 > 0) != (o4 > 0)


def _layout_score(
    graph: nx.Graph,
    pos: dict[str, np.ndarray],
) -> float:
    nodes = list(graph.nodes())
    if len(nodes) <= 1:
        return 0.0

    nearest = []
    all_distances = []
    for i, u in enumerate(nodes):
        distances = []
        for j, v in enumerate(nodes):
            if i == j:
                continue
            distance = float(np.linalg.norm(pos[u] - pos[v]))
            distances.append(distance)
            if j > i:
                all_distances.append(distance)
        nearest.append(min(distances))

    nearest_array = np.asarray(nearest)
    nearest_cv = float(nearest_array.std() / max(nearest_array.mean(), 1e-9))
    minimum_distance = float(nearest_array.min())

    edge_lengths = [
        float(np.linalg.norm(pos[u] - pos[v]))
        for u, v in graph.edges()
    ]
    edge_cv = 0.0
    if len(edge_lengths) > 1:
        edge_array = np.asarray(edge_lengths)
        edge_cv = float(edge_array.std() / max(edge_array.mean(), 1e-9))

    edge_list = list(graph.edges())
    crossings = 0
    for i, (u1, v1) in enumerate(edge_list):
        for u2, v2 in edge_list[i + 1:]:
            if len({u1, v1, u2, v2}) < 4:
                continue
            if _segments_cross(pos[u1], pos[v1], pos[u2], pos[v2]):
                crossings += 1

    coords = np.vstack([pos[node] for node in nodes])
    width, height = np.ptp(coords, axis=0)
    aspect = max(width, height) / max(min(width, height), 1e-9)
    aspect_penalty = max(0.0, aspect - 2.0)

    return (
        5.0 * minimum_distance
        - 4.0 * nearest_cv
        - 2.0 * edge_cv
        - 7.0 * crossings
        - 1.5 * aspect_penalty
    )



def _choose_radial_root(
    graph: nx.Graph,
    preferred_roots: Iterable[str] | None = None,
    explicit_root: str | None = None,
) -> str:
    """为发散式布局选择中心节点。

    优先级：
    1. ``--radial-root`` 显式指定的节点；
    2. 新增的组学连接蛋白；
    3. 全图节点。

    在候选节点中优先选择介数中心性高、度数高且接近图中心的节点，
    这样连接蛋白通常会自然位于中央，分支从中心向外展开。
    """
    if graph.number_of_nodes() == 0:
        raise ValueError("空图无法选择径向布局中心。")

    if explicit_root is not None:
        explicit_root = str(explicit_root).strip()
        if explicit_root not in graph:
            raise ValueError(
                f"--radial-root 指定的节点 {explicit_root!r} 不在最终网络中；"
                f"可用节点：{sorted(graph.nodes())}"
            )
        return explicit_root

    preferred = [
        str(node)
        for node in (preferred_roots or [])
        if str(node) in graph
    ]
    candidates = preferred if preferred else list(graph.nodes())

    betweenness = nx.betweenness_centrality(graph, normalized=True)
    closeness = nx.closeness_centrality(graph)
    try:
        eccentricity = nx.eccentricity(graph)
    except nx.NetworkXError:
        eccentricity = {node: float("inf") for node in graph.nodes()}

    return max(
        candidates,
        key=lambda node: (
            float(betweenness.get(node, 0.0)),
            int(graph.degree(node)),
            float(closeness.get(node, 0.0)),
            -float(eccentricity.get(node, float("inf"))),
            str(node),
        ),
    )


def _build_radial_bfs_tree(
    graph: nx.Graph,
    root: str,
) -> tuple[dict[str, str | None], dict[str, list[str]], dict[str, int]]:
    """构建确定性的 BFS 展开树，非树边仍保留用于最终绘图。"""
    distance = dict(nx.single_source_shortest_path_length(graph, root))
    betweenness = nx.betweenness_centrality(graph, normalized=True)

    parent: dict[str, str | None] = {root: None}
    children: dict[str, list[str]] = {node: [] for node in graph.nodes()}

    ordered = sorted(
        (node for node in graph.nodes() if node != root),
        key=lambda node: (distance[node], str(node)),
    )
    for node in ordered:
        previous_layer = [
            neighbor
            for neighbor in graph.neighbors(node)
            if distance.get(neighbor, 10**9) == distance[node] - 1
        ]
        if not previous_layer:
            raise RuntimeError(f"节点 {node} 无法加入径向 BFS 展开树。")
        chosen = max(
            previous_layer,
            key=lambda candidate: (
                float(betweenness.get(candidate, 0.0)),
                int(graph.degree(candidate)),
                -len(children[candidate]),
                str(candidate),
            ),
        )
        parent[node] = chosen
        children[chosen].append(node)

    for node in children:
        children[node].sort(
            key=lambda child: (
                -int(graph.degree(child)),
                -float(betweenness.get(child, 0.0)),
                str(child),
            )
        )
    return parent, children, distance


def _radial_subtree_weights(
    root: str,
    children: dict[str, list[str]],
) -> dict[str, float]:
    """计算分支权重，用于为较大的子树分配更宽的角度扇区。"""
    weights: dict[str, float] = {}

    def visit(node: str) -> float:
        if not children[node]:
            weights[node] = 1.0
            return 1.0
        value = max(1.0, sum(visit(child) for child in children[node]))
        weights[node] = value
        return value

    visit(root)
    return weights



def _order_radial_root_branches(
    graph: nx.Graph,
    root: str,
    children: dict[str, list[str]],
    weights: dict[str, float],
) -> list[str]:
    """排列一级分支，使存在额外 PPI 的分支尽量相邻。

    径向树只决定节点层级，而原图可能还包含跨分支的非树边。这里用一个
    小规模环形排序优化，将相互连接较多的一级分支放在相邻扇区，减少长距离
    跨图连线和视觉交叉。常见 Core subnetwork 的一级分支数很少，因此可对
    9 个以内的分支做确定性的精确枚举。
    """
    root_children = list(children[root])
    if len(root_children) <= 2:
        return root_children

    branch_of: dict[str, str] = {}
    for branch in root_children:
        stack = [branch]
        while stack:
            node = stack.pop()
            branch_of[node] = branch
            stack.extend(children[node])

    interaction: dict[tuple[str, str], float] = {}
    for source, target in graph.edges():
        left = branch_of.get(source)
        right = branch_of.get(target)
        if left is None or right is None or left == right:
            continue
        key = tuple(sorted((left, right)))
        interaction[key] = interaction.get(key, 0.0) + 1.0

    base = sorted(
        root_children,
        key=lambda node: (
            -sum(value for pair, value in interaction.items() if node in pair),
            -weights.get(node, 1.0),
            -int(graph.degree(node)),
            str(node),
        ),
    )
    if not interaction:
        return base

    def circular_cost(order: tuple[str, ...] | list[str]) -> float:
        position = {node: idx for idx, node in enumerate(order)}
        count = len(order)
        cost = 0.0
        for (left, right), value in interaction.items():
            delta = abs(position[left] - position[right])
            circular_distance = min(delta, count - delta)
            cost += value * circular_distance
        return cost

    if len(base) <= 9:
        anchor = base[0]
        best_order: tuple[str, ...] | None = None
        best_key: tuple[float, tuple[str, ...]] | None = None
        for suffix in itertools.permutations(base[1:]):
            order = (anchor,) + suffix
            key = (circular_cost(order), tuple(str(node) for node in order))
            if best_key is None or key < best_key:
                best_key = key
                best_order = order
        return list(best_order) if best_order is not None else base

    # 分支很多时使用确定性贪心：每次接上与当前末端联系最强的分支。
    remaining = set(base[1:])
    order = [base[0]]
    while remaining:
        current = order[-1]
        chosen = max(
            remaining,
            key=lambda node: (
                interaction.get(tuple(sorted((current, node))), 0.0),
                weights.get(node, 1.0),
                int(graph.degree(node)),
                str(node),
            ),
        )
        order.append(chosen)
        remaining.remove(chosen)
    return order



def _weighted_geometric_median(
    points: list[np.ndarray],
    weights: list[float] | None = None,
    max_iter: int = 200,
    tolerance: float = 1e-7,
) -> np.ndarray:
    """使用 Weiszfeld 算法求加权几何中位点。

    几何中位点近似最小化 ``sum_i w_i * ||x - p_i||``，因此比算术平均点
    更符合“让一个蛋白到所有相连蛋白的距离之和尽可能小”的目标。
    """
    if not points:
        return np.zeros(2, dtype=float)
    coords = np.vstack([np.asarray(point, dtype=float) for point in points])
    if len(coords) == 1:
        return coords[0].copy()

    if weights is None:
        weight_array = np.ones(len(coords), dtype=float)
    else:
        weight_array = np.asarray(weights, dtype=float)
        if len(weight_array) != len(coords):
            raise ValueError("几何中位点的 points 与 weights 长度不一致。")
        weight_array = np.maximum(weight_array, 1e-12)

    current = np.average(coords, axis=0, weights=weight_array)
    for _ in range(max(1, int(max_iter))):
        distances = np.linalg.norm(coords - current, axis=1)
        nearest = int(np.argmin(distances))
        if distances[nearest] < tolerance:
            # 当迭代点落在某个输入点上时，直接返回该点可避免数值除零。
            return coords[nearest].copy()
        inverse = weight_array / np.maximum(distances, tolerance)
        updated = np.sum(coords * inverse[:, None], axis=0) / np.sum(inverse)
        if float(np.linalg.norm(updated - current)) <= tolerance:
            return updated
        current = updated
    return current


def _count_local_edge_crossings(
    graph: nx.Graph,
    node: str,
    candidate: np.ndarray,
    positions: dict[str, np.ndarray],
) -> int:
    """统计将 node 放到 candidate 后，其关联边与其它边的交叉数。"""
    count = 0
    incident = [(node, neighbor) for neighbor in graph.neighbors(node)]
    other_edges = [
        (source, target)
        for source, target in graph.edges()
        if node not in {source, target}
    ]
    for _, neighbor in incident:
        neighbor_xy = positions[neighbor]
        for source, target in other_edges:
            if neighbor in {source, target}:
                continue
            if _segments_cross(candidate, neighbor_xy, positions[source], positions[target]):
                count += 1
    return count


def _neighbor_aware_radial_refinement(
    graph: nx.Graph,
    positions: dict[str, np.ndarray],
    root: str,
    parent: dict[str, str | None],
    children: dict[str, list[str]],
    min_node_distance: float,
    enabled: bool = True,
    strength: float = 0.95,
    anchor_weight: float = 0.04,
    crossing_weight: float = 0.35,
    max_passes: int = 10,
) -> tuple[dict[str, np.ndarray], list[dict[str, object]]]:
    """优化具有多条跨树连接的外围节点位置。

    纯径向树能保证分支不回卷，但对于 GSK3A 这类在 BFS 树中是叶节点、
    在原始 PPI 图中却连接多个不同分支的节点，固定扇区会产生很长的跨图边。
    本步骤只释放这类“cross-linked terminal”节点，并将它们移向所有邻居的
    几何中位点；同时用最小节点间距、轻量原始位置锚定和交叉惩罚维持可读性。
    """
    refined = {node: np.asarray(coords, dtype=float).copy() for node, coords in positions.items()}
    if not enabled or graph.number_of_nodes() <= 2:
        return refined, []

    strength = float(np.clip(strength, 0.0, 1.0))
    anchor_weight = max(0.0, float(anchor_weight))
    crossing_weight = max(0.0, float(crossing_weight))
    original = {node: coords.copy() for node, coords in refined.items()}

    candidates: list[str] = []
    diagnostics: list[dict[str, object]] = []
    for node in graph.nodes():
        if node == root:
            continue
        tree_degree = len(children.get(node, [])) + (1 if parent.get(node) is not None else 0)
        extra_degree = int(graph.degree(node)) - tree_degree
        is_tree_leaf = len(children.get(node, [])) == 0
        # 重点释放：树中为叶节点，但真实 PPI 度至少为 2；或至少有两条非树边。
        if (is_tree_leaf and graph.degree(node) >= 2 and extra_degree >= 1) or extra_degree >= 2:
            candidates.append(str(node))

    # 高度跨分支、连接数多的节点优先更新。
    candidates.sort(
        key=lambda node: (
            -(int(graph.degree(node)) - (len(children.get(node, [])) + 1)),
            -int(graph.degree(node)),
            str(node),
        )
    )

    def incident_length_in(
        node: str,
        xy: np.ndarray,
        position_map: dict[str, np.ndarray],
    ) -> float:
        return float(
            sum(np.linalg.norm(xy - position_map[neighbor]) for neighbor in graph.neighbors(node))
        )

    initial_lengths = {
        node: incident_length_in(node, original[node], original)
        for node in candidates
    }
    initial_crossings = {
        node: _count_local_edge_crossings(graph, node, original[node], original)
        for node in candidates
    }

    def incident_length(node: str, xy: np.ndarray) -> float:
        return incident_length_in(node, xy, refined)

    def collision_penalty(node: str, xy: np.ndarray) -> float:
        penalty = 0.0
        hard_distance = max(1e-9, float(min_node_distance))
        for other, other_xy in refined.items():
            if other == node:
                continue
            distance = float(np.linalg.norm(xy - other_xy))
            if distance < hard_distance:
                gap = (hard_distance - distance) / hard_distance
                penalty += 60.0 * gap * gap
        return penalty

    for _ in range(max(1, int(max_passes))):
        changed = False
        for node in candidates:
            neighbors = list(graph.neighbors(node))
            if len(neighbors) < 2:
                continue

            before_xy = refined[node].copy()
            before_length = incident_length(node, before_xy)
            before_crossings = _count_local_edge_crossings(graph, node, before_xy, refined)

            neighbor_points = [refined[neighbor] for neighbor in neighbors]
            median = _weighted_geometric_median(neighbor_points)
            target = (1.0 - strength) * before_xy + strength * median

            # 在线段及几何中位点附近做确定性搜索。附近小环可在避免节点重叠时
            # 仍保持接近真正的距离和最小点。
            candidate_points: list[np.ndarray] = [before_xy]
            for alpha in (1.0, 0.90, 0.78, 0.66, 0.54, 0.42, 0.30):
                candidate_points.append(before_xy + alpha * (target - before_xy))
            base_distance = max(float(min_node_distance), 1e-6)
            # 若几何中位点恰好靠近某个邻居（3 个点的夹角较大时很常见），
            # 只在很小半径上搜索会因节点碰撞而无法移动。这里同时搜索多个
            # 半径，寻找满足最小节点间距的约束几何中位点近似解。
            for ring_radius in (
                0.25 * base_distance,
                0.70 * base_distance,
                1.02 * base_distance,
                1.25 * base_distance,
                1.50 * base_distance,
            ):
                for angle_deg in range(0, 360, 15):
                    angle = math.radians(angle_deg)
                    candidate_points.append(
                        median + ring_radius * np.array([math.cos(angle), math.sin(angle)])
                    )

            def objective(xy: np.ndarray) -> tuple[float, float, float, float]:
                length = incident_length(node, xy)
                anchor = anchor_weight * float(np.linalg.norm(xy - original[node]))
                crossings = _count_local_edge_crossings(graph, node, xy, refined)
                collision = collision_penalty(node, xy)
                # 首项严格对应用户目标；其余仅用于避免重叠、过多交叉与失去整体结构。
                score = length + anchor + crossing_weight * crossings + collision
                return score, length, collision, float(crossings)

            best_xy = before_xy
            best_metrics = objective(before_xy)
            for xy in candidate_points[1:]:
                metrics = objective(xy)
                if metrics < best_metrics:
                    best_xy = xy
                    best_metrics = metrics

            # 只有关联边长度确实下降，且没有严重碰撞时才接受。
            improvement = before_length - best_metrics[1]
            if (
                improvement > max(1e-6, 0.005 * before_length)
                and best_metrics[2] < 1e-6
                and float(np.linalg.norm(best_xy - before_xy)) > 1e-6
            ):
                refined[node] = best_xy
                changed = True
                # 汇总报告在所有迭代结束后按“初始布局 -> 最终布局”统一计算，
                # 避免只显示最后一小步而低估整体改善。
        if not changed:
            break

    diagnostics = []
    for node in candidates:
        moved = float(np.linalg.norm(refined[node] - original[node]))
        if moved <= 1e-6:
            continue
        final_length = incident_length_in(node, refined[node], refined)
        diagnostics.append(
            {
                "Node": node,
                "Degree": int(graph.degree(node)),
                "Incident_Length_Before": initial_lengths[node],
                "Incident_Length_After": final_length,
                "Incident_Length_Reduction": initial_lengths[node] - final_length,
                "Crossings_Before": initial_crossings[node],
                "Crossings_After": _count_local_edge_crossings(
                    graph, node, refined[node], refined
                ),
            }
        )

    # 根节点仍固定于原点；整体平移不改变距离目标。
    root_xy = refined[root].copy()
    refined = {node: coords - root_xy for node, coords in refined.items()}
    return refined, diagnostics


def _compact_long_pendant_edges(
    graph: nx.Graph,
    positions: dict[str, np.ndarray],
    root: str,
    min_node_distance: float,
    enabled: bool = True,
    target_ratio: float = 1.00,
    long_edge_ratio: float = 1.30,
    crossing_weight: float = 0.25,
    max_passes: int = 3,
) -> tuple[dict[str, np.ndarray], list[dict[str, object]]]:
    """压缩异常长的单邻居末端边。

    严格径向布局会把深层叶节点固定在下一同心层上。当它的父节点后来因邻居感知
    优化向中心移动时，父子之间可能留下不必要的超长边，例如
    ``HSP90AA1--CSNK2A2``。本步骤只处理度为 1 的叶节点：

    1. 用该叶节点唯一邻居周围其它 PPI 边的中位长度估计局部典型边长；
    2. 仅当当前边长明显大于局部典型长度时才压缩；
    3. 优先沿原来的射线方向向邻居靠近；
    4. 在小范围角度内搜索，避免节点重叠和新增边交叉。

    因而不会重新运行 spring layout，也不会破坏整体径向发散结构。
    """
    compacted = {
        node: np.asarray(coords, dtype=float).copy()
        for node, coords in positions.items()
    }
    if not enabled or graph.number_of_edges() == 0:
        return compacted, []

    target_ratio = max(0.50, float(target_ratio))
    long_edge_ratio = max(1.01, float(long_edge_ratio))
    crossing_weight = max(0.0, float(crossing_weight))
    hard_distance = max(float(min_node_distance), 1e-9)

    def edge_length(source: str, target: str) -> float:
        return float(np.linalg.norm(compacted[source] - compacted[target]))

    def collision_penalty(node: str, xy: np.ndarray) -> float:
        penalty = 0.0
        for other, other_xy in compacted.items():
            if other == node:
                continue
            distance = float(np.linalg.norm(xy - other_xy))
            if distance < hard_distance:
                gap = (hard_distance - distance) / hard_distance
                penalty += 1000.0 + 1000.0 * gap * gap
        return penalty

    reports: dict[str, dict[str, object]] = {}
    for _ in range(max(1, int(max_passes))):
        all_lengths = [edge_length(u, v) for u, v in graph.edges()]
        if not all_lengths:
            break
        global_median = float(np.median(all_lengths))

        leaves = [
            str(node)
            for node in graph.nodes()
            if node != root and int(graph.degree(node)) == 1
        ]
        leaves.sort(
            key=lambda node: (
                -edge_length(node, next(iter(graph.neighbors(node)))),
                str(node),
            )
        )

        changed = False
        for node in leaves:
            neighbor = str(next(iter(graph.neighbors(node))))
            before_xy = compacted[node].copy()
            anchor_xy = compacted[neighbor].copy()
            before_vector = before_xy - anchor_xy
            before_length = float(np.linalg.norm(before_vector))
            if before_length <= 1e-12:
                continue

            local_lengths = [
                edge_length(neighbor, other)
                for other in graph.neighbors(neighbor)
                if str(other) != node
            ]
            local_reference = (
                float(np.median(local_lengths))
                if local_lengths
                else global_median
            )
            # 防止局部只有一条极短/极长边时产生过度压缩或过度保守。
            local_reference = float(np.clip(
                min(local_reference, global_median),
                0.75 * global_median,
                1.10 * global_median,
            ))
            target_length = max(
                1.08 * hard_distance,
                target_ratio * local_reference,
            )

            if before_length <= long_edge_ratio * target_length:
                continue

            direction = before_vector / before_length
            original_angle = math.atan2(direction[1], direction[0])
            candidate_points: list[tuple[np.ndarray, float, float]] = []
            for radius_scale in (1.00, 1.06, 1.14, 1.24, 1.36):
                radius = target_length * radius_scale
                for angle_offset_deg in (0, -7.5, 7.5, -15, 15, -25, 25, -35, 35, -50, 50):
                    angle_offset = math.radians(angle_offset_deg)
                    angle = original_angle + angle_offset
                    xy = anchor_xy + radius * np.array([
                        math.cos(angle),
                        math.sin(angle),
                    ])
                    candidate_points.append((xy, radius, abs(angle_offset)))

            def objective(item: tuple[np.ndarray, float, float]) -> tuple[float, float, float, float]:
                xy, radius, angular_change = item
                collision = collision_penalty(node, xy)
                crossings = float(
                    _count_local_edge_crossings(graph, node, xy, compacted)
                )
                radial_error = abs(radius - target_length) / max(target_length, 1e-9)
                displacement = float(np.linalg.norm(xy - before_xy)) / max(before_length, 1e-9)
                score = (
                    8.0 * radial_error
                    + 0.18 * angular_change
                    + 0.03 * displacement
                    + crossing_weight * crossings
                    + collision
                )
                return score, collision, crossings, radius

            best_item = min(candidate_points, key=objective)
            best_metrics = objective(best_item)
            best_xy, _, _ = best_item
            after_length = float(np.linalg.norm(best_xy - anchor_xy))

            if (
                best_metrics[1] < 1e-6
                and after_length < 0.92 * before_length
            ):
                compacted[node] = best_xy
                changed = True
                first_before = float(
                    reports.get(node, {}).get("Edge_Length_Before", before_length)
                )
                reports[node] = {
                    "Node": node,
                    "Neighbor": neighbor,
                    "Edge_Length_Before": first_before,
                    "Edge_Length_After": after_length,
                    "Target_Length": target_length,
                    "Crossings_After": int(best_metrics[2]),
                }

        if not changed:
            break

    root_xy = compacted[root].copy()
    compacted = {
        node: coords - root_xy
        for node, coords in compacted.items()
    }
    return compacted, [reports[key] for key in sorted(reports)]



def _count_layout_crossings(
    graph: nx.Graph,
    positions: dict[str, np.ndarray],
) -> int:
    """统计不共享端点的边交叉数量。"""
    edge_list = list(graph.edges())
    crossings = 0
    for i, (u1, v1) in enumerate(edge_list):
        for u2, v2 in edge_list[i + 1:]:
            if len({u1, v1, u2, v2}) < 4:
                continue
            if _segments_cross(
                positions[u1], positions[v1],
                positions[u2], positions[v2],
            ):
                crossings += 1
    return crossings


def _minimum_pair_distance(
    nodes: list[str],
    coords: np.ndarray,
) -> float:
    if len(nodes) < 2:
        return float("inf")
    best = float("inf")
    for i in range(len(nodes)):
        for j in range(i + 1, len(nodes)):
            best = min(best, float(np.linalg.norm(coords[i] - coords[j])))
    return best


def _adaptive_equal_edge_targets(
    graph: nx.Graph,
    min_node_distance: float,
    target_ratio: float,
    space_factor: float,
) -> tuple[dict[tuple[str, str], float], float, dict[str, float]]:
    """为每条边计算“尽量相等、空间不足时才加长”的目标长度。

    大多数边使用统一的 ``base_target``。对于度数很高的节点，为了让其邻居
    能围绕该节点排开且彼此不低于 ``min_node_distance``，需要的最小半径近似为

        min_node_distance / (2 * sin(pi / degree))

    只有这一空间下界超过统一目标长度时，相关边才会使用更长目标。
    """
    hard_distance = max(float(min_node_distance), 1e-9)
    base_target = max(
        1.08 * hard_distance,
        float(target_ratio) * hard_distance,
    )
    space_factor = max(1.0, float(space_factor))

    node_required: dict[str, float] = {}
    for node in graph.nodes():
        degree = int(graph.degree(node))
        if degree <= 2:
            required = base_target
        else:
            angle = math.pi / max(degree, 3)
            ring_radius = hard_distance / max(2.0 * math.sin(angle), 1e-9)
            required = max(base_target, space_factor * ring_radius)
        node_required[str(node)] = float(required)

    targets: dict[tuple[str, str], float] = {}
    for u, v in graph.edges():
        key = tuple(sorted((str(u), str(v))))
        targets[key] = max(
            base_target,
            node_required[str(u)],
            node_required[str(v)],
        )
    return targets, float(base_target), node_required


def _equalize_edge_lengths_with_space(
    graph: nx.Graph,
    positions: dict[str, np.ndarray],
    root: str,
    min_node_distance: float,
    enabled: bool = True,
    target_ratio: float = 1.28,
    space_factor: float = 1.08,
    iterations: int = 700,
    spring_strength: float = 0.22,
    repulsion_strength: float = 1.10,
    anchor_weight: float = 0.018,
    crossing_weight: float = 1.25,
) -> tuple[dict[str, np.ndarray], dict[str, object]]:
    """在保持径向整体结构的前提下，使 PPI 边长尽量一致。

    优化优先级：
    1. 不允许节点中心距离小于 ``min_node_distance``；
    2. 大多数边趋近同一个统一目标长度；
    3. 仅当高连接度节点周围空间不足时，自适应放大其相关边目标；
    4. 弱锚定到径向初始位置并惩罚新增边交叉，避免重新卷曲。

    这里不是普通 spring layout：每条边都有明确目标长度，并且目标长度只因
    可计算的局部空间需求而增加。
    """
    refined = {
        str(node): np.asarray(coords, dtype=float).copy()
        for node, coords in positions.items()
    }
    if not enabled or graph.number_of_edges() == 0 or graph.number_of_nodes() <= 2:
        return refined, {}

    nodes = [str(node) for node in graph.nodes()]
    index = {node: i for i, node in enumerate(nodes)}
    coords = np.vstack([refined[node] for node in nodes]).astype(float)
    original = coords.copy()
    root_index = index[str(root)]
    root_origin = original[root_index].copy()
    coords -= root_origin
    original -= root_origin

    targets, base_target, node_required = _adaptive_equal_edge_targets(
        graph,
        min_node_distance=min_node_distance,
        target_ratio=target_ratio,
        space_factor=space_factor,
    )
    edges: list[tuple[int, int, float, str, str]] = []
    adaptive_edges = 0
    for u, v in graph.edges():
        su, sv = str(u), str(v)
        target = targets[tuple(sorted((su, sv)))]
        if target > base_target * 1.001:
            adaptive_edges += 1
        edges.append((index[su], index[sv], target, su, sv))

    hard_distance = max(float(min_node_distance), 1e-9)
    soft_distance = 1.06 * hard_distance
    spring_strength = max(0.0, float(spring_strength))
    repulsion_strength = max(0.0, float(repulsion_strength))
    anchor_weight = max(0.0, float(anchor_weight))
    crossing_weight = max(0.0, float(crossing_weight))
    iterations = max(20, int(iterations))

    initial_positions = {node: coords[index[node]].copy() for node in nodes}
    initial_crossings = _count_layout_crossings(graph, initial_positions)

    def edge_lengths(array: np.ndarray) -> np.ndarray:
        return np.asarray([
            float(np.linalg.norm(array[j] - array[i]))
            for i, j, _, _, _ in edges
        ], dtype=float)

    initial_lengths = edge_lengths(coords)

    def objective(array: np.ndarray) -> tuple[float, dict[str, float]]:
        lengths = edge_lengths(array)
        target_array = np.asarray([row[2] for row in edges], dtype=float)
        relative_error = (lengths - target_array) / np.maximum(target_array, 1e-9)
        edge_stress = float(np.mean(relative_error * relative_error))
        edge_cv = float(lengths.std() / max(lengths.mean(), 1e-9)) if len(lengths) > 1 else 0.0

        collision = 0.0
        near_penalty = 0.0
        minimum = float("inf")
        for i in range(len(nodes)):
            for j in range(i + 1, len(nodes)):
                distance = float(np.linalg.norm(array[i] - array[j]))
                minimum = min(minimum, distance)
                if distance < hard_distance:
                    gap = (hard_distance - distance) / hard_distance
                    collision += gap * gap
                elif distance < soft_distance:
                    gap = (soft_distance - distance) / soft_distance
                    near_penalty += gap * gap

        current_pos = {node: array[index[node]] for node in nodes}
        crossings = _count_layout_crossings(graph, current_pos)
        added_crossings = max(0, crossings - initial_crossings)
        anchor = float(np.mean(np.sum((array - original) ** 2, axis=1))) / max(base_target ** 2, 1e-9)
        score = (
            6.0 * edge_stress
            + 1.5 * edge_cv * edge_cv
            + 5000.0 * collision
            + 2.0 * near_penalty
            + crossing_weight * added_crossings
            + anchor_weight * anchor
        )
        return score, {
            "edge_stress": edge_stress,
            "edge_cv": edge_cv,
            "minimum_distance": minimum,
            "crossings": float(crossings),
        }

    best_coords = coords.copy()
    best_score, best_metrics = objective(best_coords)
    velocity = np.zeros_like(coords)

    for iteration in range(iterations):
        displacement = np.zeros_like(coords)

        # 明确目标长度的边弹簧：长边拉近，短边推开。
        for i, j, target, _, _ in edges:
            delta = coords[j] - coords[i]
            distance = float(np.linalg.norm(delta))
            if distance < 1e-12:
                angle = 2.0 * math.pi * (i + j + 1) / max(len(nodes), 2)
                direction = np.array([math.cos(angle), math.sin(angle)])
                distance = 1e-6
            else:
                direction = delta / distance
            relative_error = (distance - target) / max(target, 1e-9)
            force = spring_strength * relative_error
            displacement[i] += direction * force
            displacement[j] -= direction * force

        # 节点占位约束。空间够时不会额外拉长边；只有过近时才向外推。
        for i in range(len(nodes)):
            for j in range(i + 1, len(nodes)):
                delta = coords[i] - coords[j]
                distance = float(np.linalg.norm(delta))
                if distance < 1e-12:
                    angle = 2.0 * math.pi * (i + 1) / (len(nodes) + 1) + j * 0.137
                    direction = np.array([math.cos(angle), math.sin(angle)])
                    distance = 1e-6
                else:
                    direction = delta / distance

                if distance < hard_distance:
                    gap = (hard_distance - distance) / hard_distance
                    force = repulsion_strength * (0.45 + 1.65 * gap)
                elif distance < soft_distance:
                    gap = (soft_distance - distance) / soft_distance
                    force = 0.10 * repulsion_strength * gap
                else:
                    continue
                displacement[i] += direction * force
                displacement[j] -= direction * force

        # 弱锚定保持原来的分支方向；不会压过边长均衡目标。
        displacement += anchor_weight * (original - coords) / max(base_target, 1e-9)
        displacement[root_index] = 0.0

        progress = iteration / max(iterations - 1, 1)
        momentum = 0.78 - 0.38 * progress
        velocity = momentum * velocity + displacement
        max_step = base_target * (0.070 * (1.0 - progress) + 0.010)
        norms = np.linalg.norm(velocity, axis=1)
        scale = np.ones(len(nodes), dtype=float)
        mask = norms > max_step
        scale[mask] = max_step / np.maximum(norms[mask], 1e-12)
        coords += velocity * scale[:, None]
        coords[root_index] = np.array([0.0, 0.0])

        # 在优化后半程逐渐降低动量，便于收敛到等边状态。
        if iteration % 5 == 0 or iteration == iterations - 1:
            score, metrics = objective(coords)
            if score < best_score and metrics["minimum_distance"] >= 0.995 * hard_distance:
                best_score = score
                best_metrics = metrics
                best_coords = coords.copy()

    coords = best_coords

    # 硬性清除极小的数值碰撞；优先移动非根节点。
    for _ in range(120):
        moved = False
        for i in range(len(nodes)):
            for j in range(i + 1, len(nodes)):
                delta = coords[i] - coords[j]
                distance = float(np.linalg.norm(delta))
                if distance >= hard_distance or distance < 1e-12:
                    continue
                direction = delta / distance
                shortage = hard_distance - distance
                if i == root_index:
                    coords[j] -= direction * (1.01 * shortage)
                elif j == root_index:
                    coords[i] += direction * (1.01 * shortage)
                else:
                    shift = 0.505 * shortage
                    coords[i] += direction * shift
                    coords[j] -= direction * shift
                moved = True
        coords[root_index] = np.array([0.0, 0.0])
        if not moved:
            break

    final_lengths = edge_lengths(coords)
    final_positions = {node: coords[index[node]].copy() for node in nodes}
    final_crossings = _count_layout_crossings(graph, final_positions)
    target_array = np.asarray([row[2] for row in edges], dtype=float)
    final_relative_error = np.abs(final_lengths - target_array) / np.maximum(target_array, 1e-9)

    report: dict[str, object] = {
        "Base_Target_Length": float(base_target),
        "Adaptive_Long_Edge_Count": int(adaptive_edges),
        "Initial_Edge_Mean": float(initial_lengths.mean()),
        "Final_Edge_Mean": float(final_lengths.mean()),
        "Initial_Edge_CV": float(initial_lengths.std() / max(initial_lengths.mean(), 1e-9)) if len(initial_lengths) > 1 else 0.0,
        "Final_Edge_CV": float(final_lengths.std() / max(final_lengths.mean(), 1e-9)) if len(final_lengths) > 1 else 0.0,
        "Initial_Edge_Min": float(initial_lengths.min()),
        "Initial_Edge_Max": float(initial_lengths.max()),
        "Final_Edge_Min": float(final_lengths.min()),
        "Final_Edge_Max": float(final_lengths.max()),
        "Final_Median_Relative_Target_Error": float(np.median(final_relative_error)),
        "Initial_Crossings": int(initial_crossings),
        "Final_Crossings": int(final_crossings),
        "Final_Min_Node_Distance": float(_minimum_pair_distance(nodes, coords)),
        "Node_Required_Radius": node_required,
    }
    return final_positions, report

def calculate_radial_branch_layout(
    graph: nx.Graph,
    min_node_distance: float,
    preferred_roots: Iterable[str] | None = None,
    explicit_root: str | None = None,
    radial_step: float = 1.45,
    aspect_x: float = 1.22,
    aspect_y: float = 1.00,
    neighbor_refine: bool = True,
    neighbor_strength: float = 0.95,
    neighbor_anchor_weight: float = 0.04,
    neighbor_crossing_weight: float = 0.35,
    neighbor_max_passes: int = 10,
    pendant_compact: bool = True,
    pendant_target_ratio: float = 1.00,
    pendant_long_ratio: float = 1.30,
    pendant_crossing_weight: float = 0.25,
    edge_equalize: bool = True,
    edge_target_ratio: float = 1.28,
    edge_space_factor: float = 1.08,
    edge_equalize_iterations: int = 700,
    edge_spring_strength: float = 0.22,
    edge_repulsion_strength: float = 1.10,
    edge_anchor_weight: float = 0.018,
    edge_crossing_weight: float = 1.25,
) -> dict[str, np.ndarray]:
    """生成从中心向外均匀发散的分支布局。

    与普通 spring/Kamada–Kawai 布局不同，本布局先选择中心节点，再按照
    BFS 层级把节点放到逐层增大的同心环上。每个一级分支拥有独立角度扇区，
    后代节点只能继续向外展开，因此不会出现分支回卷、折返或缠绕到中心的现象。
    图中的非树 PPI 边仍会正常绘制。
    """
    n = graph.number_of_nodes()
    if n == 0:
        return {}
    if n == 1:
        node = next(iter(graph.nodes()))
        return {node: np.array([0.0, 0.0])}

    root = _choose_radial_root(
        graph,
        preferred_roots=preferred_roots,
        explicit_root=explicit_root,
    )
    parent, children, distance = _build_radial_bfs_tree(graph, root)
    weights = _radial_subtree_weights(root, children)

    positions: dict[str, np.ndarray] = {root: np.array([0.0, 0.0])}
    root_children = _order_radial_root_branches(
        graph,
        root,
        children,
        weights,
    )
    if not root_children:
        return positions

    # 从左上方向开始顺时针排布，使常见横向网络更接近示例图的视觉方向。
    start_angle = math.radians(155.0)
    full_circle = 2.0 * math.pi
    branch_count = len(root_children)
    branch_gap = min(math.radians(14.0), full_circle * 0.10 / max(branch_count, 1))
    total_weight = sum(weights[child] for child in root_children)
    available = max(math.radians(300.0), full_circle - branch_gap * branch_count)

    branch_ranges: list[tuple[str, float, float]] = []
    cursor = start_angle
    for child in root_children:
        width = available * weights[child] / max(total_weight, 1e-12)
        # 小分支也保留足够角度，避免多条叶分支堆在一起。
        width = max(width, math.radians(24.0))
        branch_start = cursor
        branch_end = cursor + width
        branch_ranges.append((child, branch_start, branch_end))
        cursor = branch_end + branch_gap

    # 若最小角度约束导致总宽度略超 2π，则统一压缩到可用范围。
    occupied = cursor - start_angle - branch_gap
    if occupied > full_circle:
        scale = (full_circle - branch_gap * branch_count) / max(
            sum(end - begin for _, begin, end in branch_ranges),
            1e-12,
        )
        rebuilt: list[tuple[str, float, float]] = []
        cursor = start_angle
        for child, begin, end in branch_ranges:
            width = (end - begin) * scale
            rebuilt.append((child, cursor, cursor + width))
            cursor += width + branch_gap
        branch_ranges = rebuilt

    radial_step = max(float(radial_step), float(min_node_distance) * 1.18)

    def place_subtree(node: str, sector_start: float, sector_end: float) -> None:
        angle = (sector_start + sector_end) / 2.0
        depth = int(distance[node])
        radius = radial_step * depth
        positions[node] = np.array([
            aspect_x * radius * math.cos(angle),
            aspect_y * radius * math.sin(angle),
        ])

        node_children = children[node]
        if not node_children:
            return
        if len(node_children) == 1:
            # 单链保持同一射线，形成示例图中的直线型向外分支。
            child = node_children[0]
            child_half_width = max(
                math.radians(7.0),
                0.34 * (sector_end - sector_start),
            )
            place_subtree(
                child,
                angle - child_half_width,
                angle + child_half_width,
            )
            return

        # 多子节点在父节点扇区内继续分叉，但始终保持向外。
        inner_margin = min(
            math.radians(5.0),
            0.08 * (sector_end - sector_start),
        )
        usable_start = sector_start + inner_margin
        usable_end = sector_end - inner_margin
        total = sum(weights[child] for child in node_children)
        local_cursor = usable_start
        local_gap = min(
            math.radians(7.0),
            0.10 * (usable_end - usable_start) / max(len(node_children), 1),
        )
        usable_width = max(
            math.radians(8.0),
            (usable_end - usable_start) - local_gap * (len(node_children) - 1),
        )
        for child in node_children:
            width = usable_width * weights[child] / max(total, 1e-12)
            child_start = local_cursor
            child_end = local_cursor + width
            place_subtree(child, child_start, child_end)
            local_cursor = child_end + local_gap

    for child, sector_start, sector_end in branch_ranges:
        place_subtree(child, sector_start, sector_end)

    # 保险性缩放：确保任意两个节点中心至少达到 min_node_distance。
    nodes = list(graph.nodes())
    minimum = min(
        float(np.linalg.norm(positions[nodes[i]] - positions[nodes[j]]))
        for i in range(len(nodes))
        for j in range(i + 1, len(nodes))
    )
    if minimum > 0 and minimum < min_node_distance:
        scale = min_node_distance / minimum
        positions = {node: coords * scale for node, coords in positions.items()}

    # 先保持树状向外发散，再只对跨分支连接较多的外围节点执行局部优化。
    # 这一步会把 GSK3A 一类节点移向其所有邻居的几何中位点，从而缩短
    # 多条关联边，但不会对整张图做弹簧收缩，因此主干仍保持发散。
    positions, refinement_report = _neighbor_aware_radial_refinement(
        graph,
        positions,
        root=root,
        parent=parent,
        children=children,
        min_node_distance=min_node_distance,
        enabled=neighbor_refine,
        strength=neighbor_strength,
        anchor_weight=neighbor_anchor_weight,
        crossing_weight=neighbor_crossing_weight,
        max_passes=neighbor_max_passes,
    )
    if refinement_report:
        optimized_nodes = sorted({str(row["Node"]) for row in refinement_report})
        print("邻居感知布局优化节点：" + ", ".join(optimized_nodes))
        latest_by_node = {}
        for row in refinement_report:
            latest_by_node[str(row["Node"])] = row
        for node in optimized_nodes:
            row = latest_by_node[node]
            print(
                f"  - {node}: 相邻边距离和 "
                f"{float(row['Incident_Length_Before']):.3f} -> "
                f"{float(row['Incident_Length_After']):.3f}"
            )

    # 邻居感知优化可能移动父节点，却不会移动度为 1 的叶节点，因而留下
    # 不必要的超长末端边。这里只压缩显著长于局部典型边长的叶边。
    positions, pendant_report = _compact_long_pendant_edges(
        graph,
        positions,
        root=root,
        min_node_distance=min_node_distance,
        enabled=pendant_compact,
        target_ratio=pendant_target_ratio,
        long_edge_ratio=pendant_long_ratio,
        crossing_weight=pendant_crossing_weight,
    )
    if pendant_report:
        print("异常长末端边压缩：")
        for row in pendant_report:
            print(
                f"  - {row['Neighbor']}--{row['Node']}: "
                f"{float(row['Edge_Length_Before']):.3f} -> "
                f"{float(row['Edge_Length_After']):.3f}"
            )

    # 最后执行全图边长均衡。绝大多数边使用同一个目标长度；只有在高连接度
    # 节点周围无法同时容纳足够间距时，相关边才自动使用更长目标。
    positions, equalize_report = _equalize_edge_lengths_with_space(
        graph,
        positions,
        root=root,
        min_node_distance=min_node_distance,
        enabled=edge_equalize,
        target_ratio=edge_target_ratio,
        space_factor=edge_space_factor,
        iterations=edge_equalize_iterations,
        spring_strength=edge_spring_strength,
        repulsion_strength=edge_repulsion_strength,
        anchor_weight=edge_anchor_weight,
        crossing_weight=edge_crossing_weight,
    )
    if equalize_report:
        print("全图边长均衡：")
        print(
            f"  - 统一目标边长：{float(equalize_report['Base_Target_Length']):.3f}"
        )
        print(
            "  - 边长 CV："
            f"{float(equalize_report['Initial_Edge_CV']):.3f} -> "
            f"{float(equalize_report['Final_Edge_CV']):.3f}"
        )
        print(
            "  - 边长范围："
            f"[{float(equalize_report['Initial_Edge_Min']):.3f}, "
            f"{float(equalize_report['Initial_Edge_Max']):.3f}] -> "
            f"[{float(equalize_report['Final_Edge_Min']):.3f}, "
            f"{float(equalize_report['Final_Edge_Max']):.3f}]"
        )
        print(
            "  - 因局部空间不足而自适应加长的边数："
            f"{int(equalize_report['Adaptive_Long_Edge_Count'])}"
        )

    # 再次检查最小节点间距；若优化后有轻微接近，仅做统一放大，不改变相对结构。
    nodes = list(graph.nodes())
    minimum = min(
        float(np.linalg.norm(positions[nodes[i]] - positions[nodes[j]]))
        for i in range(len(nodes))
        for j in range(i + 1, len(nodes))
    )
    if minimum > 0 and minimum < min_node_distance:
        scale = min_node_distance / minimum
        positions = {node: coords * scale for node, coords in positions.items()}

    root_xy = positions[root].copy()
    return {node: coords - root_xy for node, coords in positions.items()}


def calculate_even_layout(
    graph: nx.Graph,
    layout: str,
    seed: int,
    attempts: int,
    min_node_distance: float,
    preferred_roots: Iterable[str] | None = None,
    radial_root: str | None = None,
    radial_step: float = 1.45,
    radial_aspect_x: float = 1.22,
    radial_aspect_y: float = 1.00,
    radial_neighbor_refine: bool = True,
    radial_neighbor_strength: float = 0.95,
    radial_neighbor_anchor_weight: float = 0.04,
    radial_neighbor_crossing_weight: float = 0.35,
    radial_neighbor_max_passes: int = 10,
    radial_pendant_compact: bool = True,
    radial_pendant_target_ratio: float = 1.00,
    radial_pendant_long_ratio: float = 1.30,
    radial_pendant_crossing_weight: float = 0.25,
    radial_edge_equalize: bool = True,
    radial_edge_target_ratio: float = 1.28,
    radial_edge_space_factor: float = 1.08,
    radial_edge_equalize_iterations: int = 700,
    radial_edge_spring_strength: float = 0.22,
    radial_edge_repulsion_strength: float = 1.10,
    radial_edge_anchor_weight: float = 0.018,
    radial_edge_crossing_weight: float = 1.25,
) -> dict[str, np.ndarray]:
    """生成网络布局；radial 模式强制分支逐层向外发散。"""
    n = graph.number_of_nodes()
    if n == 0:
        return {}
    if n == 1:
        node = next(iter(graph.nodes()))
        return {node: np.array([0.0, 0.0])}
    if n == 2:
        nodes = list(graph.nodes())
        return {
            nodes[0]: np.array([-min_node_distance / 2, 0.0]),
            nodes[1]: np.array([min_node_distance / 2, 0.0]),
        }

    if layout == "radial":
        return calculate_radial_branch_layout(
            graph,
            min_node_distance=min_node_distance,
            preferred_roots=preferred_roots,
            explicit_root=radial_root,
            radial_step=radial_step,
            aspect_x=radial_aspect_x,
            aspect_y=radial_aspect_y,
            neighbor_refine=radial_neighbor_refine,
            neighbor_strength=radial_neighbor_strength,
            neighbor_anchor_weight=radial_neighbor_anchor_weight,
            neighbor_crossing_weight=radial_neighbor_crossing_weight,
            neighbor_max_passes=radial_neighbor_max_passes,
            pendant_compact=radial_pendant_compact,
            pendant_target_ratio=radial_pendant_target_ratio,
            pendant_long_ratio=radial_pendant_long_ratio,
            pendant_crossing_weight=radial_pendant_crossing_weight,
            edge_equalize=radial_edge_equalize,
            edge_target_ratio=radial_edge_target_ratio,
            edge_space_factor=radial_edge_space_factor,
            edge_equalize_iterations=radial_edge_equalize_iterations,
            edge_spring_strength=radial_edge_spring_strength,
            edge_repulsion_strength=radial_edge_repulsion_strength,
            edge_anchor_weight=radial_edge_anchor_weight,
            edge_crossing_weight=radial_edge_crossing_weight,
        )

    attempts = max(1, attempts)
    candidates: list[dict[str, np.ndarray]] = []

    def add_candidate(raw: dict[str, np.ndarray]) -> None:
        normalized = _normalize_positions(graph, raw)
        refined = _refine_node_separation(
            graph,
            normalized,
            min_distance=min_node_distance,
        )
        candidates.append(refined)

    if layout in {"auto", "kamada_kawai"}:
        for offset in range(max(2, attempts // 3)):
            init = spring_layout_compat(
                graph,
                seed=seed + offset,
                k=max(0.85, 2.4 / math.sqrt(n)),
                iterations=1000,
                method="energy",
                gravity=0.25,
            )
            raw = nx.kamada_kawai_layout(graph, pos=init, scale=1.0)
            add_candidate(raw)

    if layout in {"auto", "spring"}:
        spring_attempts = attempts if layout == "spring" else max(3, attempts)
        for offset in range(spring_attempts):
            raw = spring_layout_compat(
                graph,
                seed=seed + 101 + offset,
                k=max(0.90, 2.6 / math.sqrt(n)),
                iterations=1800,
                threshold=1e-7,
                method="energy",
                gravity=0.18,
                scale=1.0,
            )
            add_candidate(raw)

    if layout in {"auto", "circular"}:
        add_candidate(nx.circular_layout(graph, scale=1.0))

    if not candidates:
        raise RuntimeError("未生成可用的网络布局。")

    best = max(candidates, key=lambda candidate: _layout_score(graph, candidate))

    # 统一缩放，使最小节点间距至少等于参数要求。
    nodes = list(graph.nodes())
    minimum = min(
        float(np.linalg.norm(best[nodes[i]] - best[nodes[j]]))
        for i in range(len(nodes))
        for j in range(i + 1, len(nodes))
    )
    if minimum > 0 and minimum < min_node_distance:
        scale = min_node_distance / minimum
        best = {node: coords * scale for node, coords in best.items()}

    center = np.mean(np.vstack(list(best.values())), axis=0)
    return {node: coords - center for node, coords in best.items()}


# -----------------------------------------------------------------------------
# 标签避让
# -----------------------------------------------------------------------------

def segment_intersects_bbox(
    p1: tuple[float, float] | np.ndarray,
    p2: tuple[float, float] | np.ndarray,
    bbox: Bbox,
) -> bool:
    x1, y1 = p1
    x2, y2 = p2
    x_min, y_min, x_max, y_max = bbox.x0, bbox.y0, bbox.x1, bbox.y1

    if (
        max(x1, x2) < x_min
        or min(x1, x2) > x_max
        or max(y1, y2) < y_min
        or min(y1, y2) > y_max
    ):
        return False
    if bbox.contains(x1, y1) or bbox.contains(x2, y2):
        return True

    def orient(a, b, c):
        return (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])

    def on_segment(a, b, c):
        return (
            min(a[0], b[0]) <= c[0] <= max(a[0], b[0])
            and min(a[1], b[1]) <= c[1] <= max(a[1], b[1])
        )

    def intersects(a, b, c, d):
        o1 = orient(a, b, c)
        o2 = orient(a, b, d)
        o3 = orient(c, d, a)
        o4 = orient(c, d, b)
        if (
            (abs(o1) < 1e-9 and on_segment(a, b, c))
            or (abs(o2) < 1e-9 and on_segment(a, b, d))
            or (abs(o3) < 1e-9 and on_segment(c, d, a))
            or (abs(o4) < 1e-9 and on_segment(c, d, b))
        ):
            return True
        return (o1 > 0) != (o2 > 0) and (o3 > 0) != (o4 > 0)

    corners = [
        (x_min, y_min),
        (x_max, y_min),
        (x_max, y_max),
        (x_min, y_max),
    ]
    return any(
        intersects((x1, y1), (x2, y2), a, b)
        for a, b in zip(corners, corners[1:] + corners[:1])
    )


def circle_intersects_bbox(
    center_xy: tuple[float, float] | np.ndarray,
    radius_px: float,
    bbox: Bbox,
    pad_px: float = 3.0,
) -> bool:
    cx, cy = center_xy
    nearest_x = min(max(cx, bbox.x0), bbox.x1)
    nearest_y = min(max(cy, bbox.y0), bbox.y1)
    return (
        (cx - nearest_x) ** 2 + (cy - nearest_y) ** 2
        <= (radius_px + pad_px) ** 2
    )


def estimate_text_bbox(
    renderer,
    text: str,
    anchor_xy: np.ndarray,
    horizontal_alignment: str,
    vertical_alignment: str,
    fontsize: float,
    font_name: str,
) -> Bbox:
    properties = FontProperties(family=font_name, size=fontsize)
    width, height, _ = renderer.get_text_width_height_descent(
        text,
        properties,
        ismath=False,
    )
    x, y = anchor_xy

    if horizontal_alignment == "left":
        x0 = x
    elif horizontal_alignment == "right":
        x0 = x - width
    else:
        x0 = x - width / 2

    if vertical_alignment == "bottom":
        y0 = y
    elif vertical_alignment == "top":
        y0 = y - height
    else:
        y0 = y - height / 2

    return Bbox.from_extents(x0, y0, x0 + width, y0 + height)


def choose_label_positions(
    fig,
    ax,
    graph: nx.Graph,
    pos: dict[str, np.ndarray],
    node_size: float,
    fontsize: float,
    font_name: str,
) -> dict[str, tuple[tuple[float, float], str, str]]:
    renderer = fig.canvas.get_renderer()
    centers = {node: ax.transData.transform(pos[node]) for node in graph.nodes()}
    node_radius = math.sqrt(node_size / math.pi) * fig.dpi / 72.0
    edge_segments = [(centers[u], centers[v]) for u, v in graph.edges()]
    graph_center = np.mean(np.vstack(list(pos.values())), axis=0)

    # 高度数节点优先放标签，因为它们周围可用空间更少。
    order = sorted(
        graph.nodes(),
        key=lambda node: (
            -graph.degree(node),
            -float(np.linalg.norm(pos[node] - graph_center)),
            node,
        ),
    )

    angles = np.linspace(0, 2 * math.pi, 24, endpoint=False)
    directions = [np.array([math.cos(a), math.sin(a)]) for a in angles]
    placed_boxes: list[Bbox] = []
    result: dict[str, tuple[tuple[float, float], str, str]] = {}

    for node in order:
        outward = pos[node] - graph_center
        if np.linalg.norm(outward) < 1e-9:
            outward = np.array([1.0, 0.0])
        outward /= np.linalg.norm(outward)
        sorted_directions = sorted(
            directions,
            key=lambda direction: -float(np.dot(direction, outward)),
        )

        best = None
        base_distance = node_radius + 7.0
        for multiplier in (1.0, 1.30, 1.65, 2.05, 2.50, 3.00):
            for direction in sorted_directions:
                anchor = centers[node] + direction * base_distance * multiplier
                ha = (
                    "left" if direction[0] > 0.22
                    else "right" if direction[0] < -0.22
                    else "center"
                )
                va = (
                    "bottom" if direction[1] > 0.40
                    else "top" if direction[1] < -0.40
                    else "center"
                )
                bbox = estimate_text_bbox(
                    renderer,
                    node,
                    anchor,
                    ha,
                    va,
                    fontsize,
                    font_name,
                )

                penalty = multiplier * 20.0
                penalty += (1.0 - float(np.dot(direction, outward))) * 8.0

                for other in graph.nodes():
                    if circle_intersects_bbox(
                        centers[other],
                        node_radius,
                        bbox,
                        pad_px=3.0,
                    ):
                        penalty += 1_000_000.0

                for previous_bbox in placed_boxes:
                    intersection = Bbox.intersection(bbox, previous_bbox)
                    if intersection is not None:
                        penalty += 1_000_000.0 + intersection.width * intersection.height

                for p1, p2 in edge_segments:
                    if segment_intersects_bbox(p1, p2, bbox):
                        penalty += 700_000.0

                candidate = (penalty, anchor, ha, va, bbox)
                if best is None or candidate[0] < best[0]:
                    best = candidate
                if penalty < 100_000:
                    break
            if best is not None and best[0] < 100_000:
                break

        if best is None:
            raise RuntimeError(f"无法为节点 {node} 计算标签位置。")
        _, anchor, ha, va, bbox = best
        result[node] = ((float(anchor[0]), float(anchor[1])), ha, va)
        placed_boxes.append(bbox)

    return result


# -----------------------------------------------------------------------------
# 绘图
# -----------------------------------------------------------------------------

def draw_core_subnetwork(
    final_nodes: pd.DataFrame,
    node_cols: dict[str, str | None],
    final_edges: pd.DataFrame,
    edge_cols: dict[str, str | None],
    compound: str,
    output_dir: Path,
    layout: str,
    seed: int,
    layout_attempts: int,
    min_node_distance: float,
    radial_root: str | None,
    radial_step: float,
    radial_aspect_x: float,
    radial_aspect_y: float,
    radial_neighbor_refine: bool,
    radial_neighbor_strength: float,
    radial_neighbor_anchor_weight: float,
    radial_neighbor_crossing_weight: float,
    radial_neighbor_max_passes: int,
    radial_pendant_compact: bool,
    radial_pendant_target_ratio: float,
    radial_pendant_long_ratio: float,
    radial_pendant_crossing_weight: float,
    radial_edge_equalize: bool,
    radial_edge_target_ratio: float,
    radial_edge_space_factor: float,
    radial_edge_equalize_iterations: int,
    radial_edge_spring_strength: float,
    radial_edge_repulsion_strength: float,
    radial_edge_anchor_weight: float,
    radial_edge_crossing_weight: float,
    figure_width: float,
    figure_height: float,
    node_size: float,
    label_fontsize: float,
    dpi: int,
    show_title: bool,
) -> tuple[list[Path], dict[str, np.ndarray]]:
    name_col = str(node_cols["name"])
    source_col = str(edge_cols["source"])
    target_col = str(edge_cols["target"])

    graph = nx.Graph()
    graph.add_nodes_from(final_nodes[name_col].astype(str).tolist())
    if not final_edges.empty:
        graph.add_edges_from(
            final_edges[[source_col, target_col]].itertuples(
                index=False,
                name=None,
            )
        )

    if graph.number_of_nodes() > 1 and not nx.is_connected(graph):
        raise RuntimeError("内部检查失败：最终 Core subnetwork 不是一个连通整体。")

    preferred_roots: list[str] = []
    if "Selection_Type" in final_nodes.columns:
        preferred_roots = final_nodes.loc[
            final_nodes["Selection_Type"].astype(str).eq("Added_Measured_Omics_Protein"),
            name_col,
        ].astype(str).tolist()

    pos = calculate_even_layout(
        graph,
        layout=layout,
        seed=seed,
        attempts=layout_attempts,
        min_node_distance=min_node_distance,
        preferred_roots=preferred_roots,
        radial_root=radial_root,
        radial_step=radial_step,
        radial_aspect_x=radial_aspect_x,
        radial_aspect_y=radial_aspect_y,
        radial_neighbor_refine=radial_neighbor_refine,
        radial_neighbor_strength=radial_neighbor_strength,
        radial_neighbor_anchor_weight=radial_neighbor_anchor_weight,
        radial_neighbor_crossing_weight=radial_neighbor_crossing_weight,
        radial_neighbor_max_passes=radial_neighbor_max_passes,
        radial_pendant_compact=radial_pendant_compact,
        radial_pendant_target_ratio=radial_pendant_target_ratio,
        radial_pendant_long_ratio=radial_pendant_long_ratio,
        radial_pendant_crossing_weight=radial_pendant_crossing_weight,
        radial_edge_equalize=radial_edge_equalize,
        radial_edge_target_ratio=radial_edge_target_ratio,
        radial_edge_space_factor=radial_edge_space_factor,
        radial_edge_equalize_iterations=radial_edge_equalize_iterations,
        radial_edge_spring_strength=radial_edge_spring_strength,
        radial_edge_repulsion_strength=radial_edge_repulsion_strength,
        radial_edge_anchor_weight=radial_edge_anchor_weight,
        radial_edge_crossing_weight=radial_edge_crossing_weight,
    )
    if layout == "radial" and pos:
        center_node = min(
            pos,
            key=lambda node: float(np.linalg.norm(pos[node])),
        )
        print(f"径向布局中心节点：{center_node}")

    font_name = choose_font()
    plt.rcParams.update(
        {
            "font.family": font_name,
            "axes.unicode_minus": False,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "svg.fonttype": "none",
        }
    )

    fig, ax = plt.subplots(
        figsize=(figure_width, figure_height),
        dpi=dpi,
        facecolor="white",
    )
    ax.set_facecolor("white")

    nx.draw_networkx_edges(
        graph,
        pos,
        ax=ax,
        edge_color="#111111",
        width=1.65,
        alpha=0.96,
    )

    # Top-N 和新增组学蛋白完全使用相同的颜色、形状和大小。
    nx.draw_networkx_nodes(
        graph,
        pos,
        ax=ax,
        node_size=node_size,
        node_color="#8EC5E8",
        edgecolors="#111111",
        linewidths=1.65,
        node_shape="o",
    )

    ax.set_aspect("equal", adjustable="datalim")
    ax.margins(x=0.25, y=0.25)
    ax.axis("off")
    if show_title:
        ax.set_title(
            f"{compound} Core subnetwork",
            fontsize=label_fontsize + 1.5,
            pad=8,
        )

    fig.canvas.draw()
    label_positions = choose_label_positions(
        fig,
        ax,
        graph,
        pos,
        node_size=node_size,
        fontsize=label_fontsize,
        font_name=font_name,
    )
    inverse_transform = ax.transData.inverted()

    for node, (anchor_px, ha, va) in label_positions.items():
        x_data, y_data = inverse_transform.transform(anchor_px)
        ax.text(
            x_data,
            y_data,
            node,
            ha=ha,
            va=va,
            fontsize=label_fontsize,
            color="#111111",
            zorder=6,
        )

    output_dir.mkdir(parents=True, exist_ok=True)
    stem = f"{safe_filename(compound)}_Core_Subnetwork"
    paths = [
        output_dir / f"{stem}.png",
        output_dir / f"{stem}.pdf",
        output_dir / f"{stem}.svg",
    ]

    fig.savefig(
        paths[0],
        dpi=dpi,
        bbox_inches="tight",
        pad_inches=0.10,
        facecolor="white",
    )
    fig.savefig(
        paths[1],
        bbox_inches="tight",
        pad_inches=0.10,
        facecolor="white",
    )
    fig.savefig(
        paths[2],
        bbox_inches="tight",
        pad_inches=0.10,
        facecolor="white",
    )
    plt.close(fig)
    return paths, pos


# -----------------------------------------------------------------------------
# 命令行入口
# -----------------------------------------------------------------------------

def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "绘制 TIDPC Top-N Core subnetwork；必要时加入最少数量的组学蛋白，"
            "使可连接的 Top-N 形成一个整体。"
        )
    )
    parser.add_argument("--compound", required=True, help="化合物名称。")
    parser.add_argument(
        "--results-root",
        type=Path,
        default=Path("results") / "unsupervised_analysis",
        help=r"结果根目录，默认：results\unsupervised_analysis",
    )
    parser.add_argument(
        "--rank-file",
        type=Path,
        default=None,
        help=(
            "直接指定候选排序文件。默认优先读取 "
            "results/unsupervised_analysis/{compound}/{compound}_Candidates_Rank.csv；"
            "文件必须包含 Gene 与 TIDPC_Rank。"
        ),
    )
    parser.add_argument(
        "--nodes-file",
        type=Path,
        default=None,
        help=(
            "旧参数兼容项。仅当该文件包含 TIDPC_Rank 时才作为 rank-file 使用；"
            "否则忽略并自动寻找 Candidates_Rank.csv。"
        ),
    )
    parser.add_argument("--edges-file", type=Path, default=None)
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--top-n", type=int, default=10)
    parser.add_argument("--include-ties", action="store_true")
    parser.add_argument(
        "--protein-pool-mode",
        choices=["full-omics", "candidates-only"],
        default="full-omics",
        help=(
            "补充蛋白选择模式。full-omics=读取完整组学表，并允许全部实测蛋白"
            "（包括非 candidate）作为连接节点；candidates-only=完全不读取完整组学表，"
            "只允许 Candidates_Rank.csv 中的 candidate 蛋白作为连接节点。"
        ),
    )
    # 旧参数仅用于兼容历史命令；新分析请使用 --protein-pool-mode。
    parser.add_argument(
        "--connector-pool",
        choices=[
            "measured-omics",
            "candidate-only",
            "subnetwork-proteins",
            "omics",
            "all-proteins",
        ],
        default=None,
        help=argparse.SUPPRESS,
    )
    parser.add_argument(
        "--omics-root",
        type=Path,
        default=Path("data") / "processed" / "test",
        help=r"完整组学数据根目录，默认：data\processed\test",
    )
    parser.add_argument(
        "--omics-file",
        type=Path,
        default=None,
        help=("直接指定该化合物的完整组学表；必须包含全部实测蛋白，而不只是 candidates。"
              "仅 full-omics 模式使用。"),
    )
    parser.add_argument(
        "--kg-edges",
        type=Path,
        default=Path("datasets") / "edges.parquet",
        help=r"完整 KG 的 edges parquet，默认：datasets\edges.parquet",
    )
    parser.add_argument(
        "--kg-nodes",
        type=Path,
        default=Path("datasets") / "nodes.parquet",
        help=r"完整 KG 的 nodes parquet，默认：datasets\nodes.parquet",
    )
    parser.add_argument(
        "--steiner-mode",
        choices=["auto", "exact", "approx"],
        default="auto",
        help="连接算法：auto=小图精确、大图多策略近似；默认 auto。",
    )
    parser.add_argument(
        "--exact-max-nodes",
        type=int,
        default=350,
        help="auto 模式下使用精确 Steiner 动态规划的最大图节点数，默认 350。",
    )
    parser.add_argument(
        "--fail-on-unreachable",
        action="store_true",
        help="若某个 Top-N 即使加入其它蛋白也无法连接，则报错而不是自动抛弃。",
    )
    parser.add_argument(
        "--min-retained-topn",
        type=int,
        default=2,
        help=(
            "安全阈值：当 Top-N>1 时，最大可连接分组少于该数量就停止，"
            "避免生成仅含 1 个节点的误导性网络。默认：2。"
        ),
    )
    parser.add_argument(
        "--layout",
        choices=["radial", "auto", "spring", "kamada_kawai", "circular"],
        default="radial",
        help=(
            "布局算法。radial=从中心逐层向外均匀发散，避免分支卷曲（默认）；"
            "auto=从多种力导向布局中自动选择。"
        ),
    )
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument(
        "--layout-attempts",
        type=int,
        default=8,
        help="多起点布局尝试次数，默认：8。",
    )
    parser.add_argument(
        "--min-node-distance",
        type=float,
        default=1.15,
        help="节点中心之间的最小布局距离，默认：1.15。",
    )
    parser.add_argument(
        "--radial-root",
        type=str,
        default=None,
        help=(
            "径向布局的中心蛋白。默认优先从新增连接蛋白中自动选择介数中心性最高者；"
            "无新增连接蛋白时从全图自动选择。"
        ),
    )
    parser.add_argument(
        "--radial-step",
        type=float,
        default=1.45,
        help="径向布局相邻层之间的距离，默认：1.45。",
    )
    parser.add_argument(
        "--radial-aspect-x",
        type=float,
        default=1.22,
        help="径向布局水平方向拉伸比例，默认：1.22。",
    )
    parser.add_argument(
        "--radial-aspect-y",
        type=float,
        default=1.00,
        help="径向布局垂直方向拉伸比例，默认：1.00。",
    )
    radial_refine_group = parser.add_mutually_exclusive_group()
    radial_refine_group.add_argument(
        "--radial-neighbor-refine",
        dest="radial_neighbor_refine",
        action="store_true",
        help=(
            "启用邻居感知的局部优化：将具有多条跨分支 PPI 的外围节点移向"
            "邻居几何中位点，缩短相连边距离和（默认启用）。"
        ),
    )
    radial_refine_group.add_argument(
        "--no-radial-neighbor-refine",
        dest="radial_neighbor_refine",
        action="store_false",
        help="关闭邻居感知局部优化，仅使用严格径向分支布局。",
    )
    parser.set_defaults(radial_neighbor_refine=True)
    parser.add_argument(
        "--radial-neighbor-strength",
        type=float,
        default=0.95,
        help="外围多连接节点向邻居几何中位点移动的强度，范围 0–1，默认：0.95。",
    )
    parser.add_argument(
        "--radial-neighbor-anchor-weight",
        type=float,
        default=0.04,
        help=(
            "邻居优化中保留原始径向位置的轻量锚定权重。越小越优先缩短相邻边；"
            "默认：0.04。"
        ),
    )
    parser.add_argument(
        "--radial-neighbor-crossing-weight",
        type=float,
        default=0.35,
        help="邻居优化时每个局部边交叉的惩罚权重，默认：0.35。",
    )
    parser.add_argument(
        "--radial-neighbor-max-passes",
        type=int,
        default=10,
        help="邻居感知局部优化的最大迭代轮数，默认：10。",
    )
    pendant_group = parser.add_mutually_exclusive_group()
    pendant_group.add_argument(
        "--radial-pendant-compact",
        dest="radial_pendant_compact",
        action="store_true",
        help=(
            "压缩异常长的度为 1 的末端边，使其接近邻居周围的典型 PPI 边长"
            "（默认启用）。"
        ),
    )
    pendant_group.add_argument(
        "--no-radial-pendant-compact",
        dest="radial_pendant_compact",
        action="store_false",
        help="关闭异常长末端边压缩。",
    )
    parser.set_defaults(radial_pendant_compact=True)
    parser.add_argument(
        "--radial-pendant-target-ratio",
        type=float,
        default=1.00,
        help=(
            "末端边目标长度相对于其邻居周围典型边长的比例。默认：1.00；"
            "数值越小，长末端边压缩得越明显。"
        ),
    )
    parser.add_argument(
        "--radial-pendant-long-ratio",
        type=float,
        default=1.30,
        help=(
            "仅当末端边长度大于目标长度的该倍数时才压缩，默认：1.30。"
        ),
    )
    parser.add_argument(
        "--radial-pendant-crossing-weight",
        type=float,
        default=0.25,
        help="压缩末端边时新增边交叉的惩罚权重，默认：0.25。",
    )
    edge_equalize_group = parser.add_mutually_exclusive_group()
    edge_equalize_group.add_argument(
        "--radial-edge-equalize",
        dest="radial_edge_equalize",
        action="store_true",
        help=(
            "启用全图边长均衡：空间允许时使所有边尽量等长；仅在局部空间"
            "不足时自适应加长相关边（默认启用）。"
        ),
    )
    edge_equalize_group.add_argument(
        "--no-radial-edge-equalize",
        dest="radial_edge_equalize",
        action="store_false",
        help="关闭全图边长均衡。",
    )
    parser.set_defaults(radial_edge_equalize=True)
    parser.add_argument(
        "--radial-edge-target-ratio",
        type=float,
        default=1.28,
        help=(
            "统一目标边长相对于最小节点间距的比例，默认：1.28。"
            "越小网络越紧凑，但不能低于节点占位要求。"
        ),
    )
    parser.add_argument(
        "--radial-edge-space-factor",
        type=float,
        default=1.08,
        help=(
            "高连接度节点局部空间下界的安全系数，默认：1.08。"
            "仅当空间确实不足时才使相关边长于统一目标。"
        ),
    )
    parser.add_argument(
        "--radial-edge-equalize-iterations",
        type=int,
        default=700,
        help="全图边长均衡迭代次数，默认：700。",
    )
    parser.add_argument(
        "--radial-edge-spring-strength",
        type=float,
        default=0.22,
        help="边向目标长度收敛的强度，默认：0.22。",
    )
    parser.add_argument(
        "--radial-edge-repulsion-strength",
        type=float,
        default=1.10,
        help="节点过近时的排斥强度，默认：1.10。",
    )
    parser.add_argument(
        "--radial-edge-anchor-weight",
        type=float,
        default=0.018,
        help=(
            "保持原径向分支方向的弱锚定权重，默认：0.018。"
            "数值越小越优先实现等边。"
        ),
    )
    parser.add_argument(
        "--radial-edge-crossing-weight",
        type=float,
        default=1.25,
        help="边长均衡时新增边交叉的惩罚权重，默认：1.25。",
    )
    parser.add_argument("--figure-width", type=float, default=7.0)
    parser.add_argument("--figure-height", type=float, default=6.0)
    parser.add_argument("--node-size", type=float, default=360)
    parser.add_argument("--label-fontsize", type=float, default=11.0)
    parser.add_argument("--dpi", type=int, default=300)
    parser.add_argument("--show-title", action="store_true")
    return parser


def main() -> int:
    args = build_parser().parse_args()

    try:
        print(f"脚本版本：{SCRIPT_VERSION}")
        compound_dir = args.results_root.expanduser() / args.compound

        # 新版只提供两种明确模式。内部仍映射到旧名称，以复用图构建函数。
        connector_pool = {
            "full-omics": "measured-omics",
            "candidates-only": "candidate-only",
        }[args.protein_pool_mode]

        # 兼容旧命令，但旧值会被规范化为上述两种模式。
        if args.connector_pool is not None:
            legacy_map = {
                "measured-omics": "measured-omics",
                "candidate-only": "candidate-only",
                "omics": "candidate-only",
                "subnetwork-proteins": "candidate-only",
                "all-proteins": "candidate-only",
            }
            connector_pool = legacy_map[args.connector_pool]
            warnings.warn(
                "--connector-pool 已弃用；请改用 --protein-pool-mode "
                "full-omics 或 candidates-only。",
                stacklevel=2,
            )

        protein_pool_mode = (
            "full-omics" if connector_pool == "measured-omics" else "candidates-only"
        )

        # Top-N 必须来自 Candidates_Rank.csv，而不是任意名称中含 Nodes 的文件。
        # 旧版会误选 Topology_Community_Nodes.csv，导致缺少 TIDPC_Rank。
        if args.rank_file is not None:
            rank_path = args.rank_file.expanduser()
        elif args.nodes_file is not None and is_valid_rank_file(args.nodes_file.expanduser()):
            rank_path = args.nodes_file.expanduser()
            warnings.warn(
                "--nodes-file 已作为旧版 --rank-file 使用；建议以后改用 --rank-file。",
                stacklevel=2,
            )
        else:
            if args.nodes_file is not None:
                warnings.warn(
                    f"忽略不含 TIDPC_Rank 的 --nodes-file：{args.nodes_file}；"
                    "改为自动寻找 Candidates_Rank.csv。",
                    stacklevel=2,
                )
            rank_path = find_rank_file(compound_dir, args.compound)

        if not rank_path.is_file():
            raise FileNotFoundError(f"找不到 Candidates Rank 文件：{rank_path}")
        if not is_valid_rank_file(rank_path):
            raise ValueError(
                f"指定的排名文件不是有效 Candidates_Rank 文件：{rank_path}。"
                "文件必须同时包含 Gene（或同义列）和 TIDPC_Rank。"
            )

        raw_nodes = read_csv_clean(rank_path)
        # Candidates_Rank 中的每一行本身就是候选蛋白。若没有显式标记，补充为 True。
        existing_norm = {normalize_column_name(c) for c in raw_nodes.columns}
        if normalize_column_name("Is_Candidate") not in existing_norm:
            raw_nodes["Is_Candidate"] = True
        if normalize_column_name("Is_Disease") not in existing_norm:
            raw_nodes["Is_Disease"] = False

        node_cols = resolve_node_columns(raw_nodes)
        all_nodes = prepare_nodes(raw_nodes, node_cols)

        original_top_nodes = select_top_nodes(
            all_nodes,
            node_cols,
            top_n=args.top_n,
            include_ties=args.include_ties,
        )
        name_col = str(node_cols["name"])
        original_top_names = original_top_nodes[name_col].astype(str).tolist()

        omics_path: Path | None = None
        omics_df: pd.DataFrame | None = None
        omics_gene_col: str | None = None
        measured_genes: set[str] | None = None
        kg_mapping_diagnostics: dict[str, object] = {}
        kg_mapping_report = pd.DataFrame()

        # ------------------------------------------------------------------
        # 构建允许的蛋白池。两种模式都使用完整 KG 的 PPI；区别只在于
        # 允许作为补充节点的蛋白集合，以及是否读取完整组学表。
        # ------------------------------------------------------------------
        if connector_pool == "measured-omics":
            omics_path = (
                args.omics_file.expanduser()
                if args.omics_file is not None
                else find_omics_file(args.omics_root, args.compound)
            )
            if not omics_path.is_file():
                raise FileNotFoundError(f"找不到完整组学表：{omics_path}")
            omics_df = read_table_clean(omics_path)
            omics_gene_col = resolve_omics_gene_column(omics_df)
            measured_genes = parse_measured_gene_set(omics_df[omics_gene_col])
            if not measured_genes:
                raise ValueError(f"完整组学表 {omics_path} 中没有可用蛋白名称。")
            allowed_pool_genes = set(measured_genes)
        else:
            # candidates-only 模式不触碰完整组学表。Candidates_Rank.csv 的全部行
            # 都是候选蛋白，因此 Top-N 之外的候选蛋白可以作为 Steiner 补充节点。
            allowed_pool_genes = {
                str(value).strip()
                for value in all_nodes[name_col].dropna().astype(str)
                if str(value).strip()
            }
            measured_genes = None
            omics_path = None
            omics_df = None
            omics_gene_col = None
            if not allowed_pool_genes:
                raise ValueError("Candidates_Rank.csv 中没有可用于连接的 candidate 蛋白。")

        connector_edges, kg_mapping_diagnostics, kg_mapping_report = load_kg_ppi_edges(
            args.kg_edges.expanduser(),
            args.kg_nodes.expanduser(),
            allowed_genes=allowed_pool_genes,
            terminal_names=original_top_names,
        )
        connector_edge_cols = resolve_edge_columns(connector_edges)
        connector_edges = prepare_edges(connector_edges, connector_edge_cols)

        # 增加通用诊断键，同时保留 loader 中的旧键，便于历史脚本兼容。
        kg_mapping_diagnostics["Protein_Pool_Mode"] = protein_pool_mode
        kg_mapping_diagnostics["Allowed_Protein_Pool_Size"] = len(allowed_pool_genes | set(original_top_names))

        matched_allowed = int(
            kg_mapping_diagnostics.get("Allowed_Proteins_Matched_To_KG_Nodes", 0)
        )
        matched_topn = int(kg_mapping_diagnostics.get("TopN_Matched_To_KG_Nodes", 0))
        if matched_allowed == 0 or matched_topn == 0:
            diagnostic_dir = (
                args.output_dir.expanduser()
                if args.output_dir is not None
                else compound_dir
            )
            diagnostic_dir.mkdir(parents=True, exist_ok=True)
            diagnostic_stem = f"{safe_filename(args.compound)}_Core_Subnetwork"
            early_report = diagnostic_dir / f"{diagnostic_stem}_PPI_Mapping_Diagnostics.csv"
            if not kg_mapping_report.empty:
                kg_mapping_report.to_csv(early_report, index=False, encoding="utf-8-sig")
            raise RuntimeError(
                f"{protein_pool_mode} 模式下，允许蛋白与完整 KG 的节点映射为 0，已停止绘图。"
                "请检查 Candidates_Rank/组学表中的 Gene 与 nodes.properties.symbol 是否一致。\n"
                f"诊断：{kg_mapping_diagnostics}\n"
                f"逐蛋白诊断：{early_report}"
            )

        # 合并已有 Subnetwork_Edges 中的直接 PPI 作为补充，但不能用它掩盖
        # 完整 KG 映射失败。两种模式都仅保留允许蛋白池内部的边。
        try:
            local_edges_path = (
                args.edges_file.expanduser()
                if args.edges_file is not None
                else find_network_file(compound_dir, args.compound, "Edges")
            )
            if local_edges_path.is_file():
                local_edges_raw = read_csv_clean(local_edges_path)
                local_edge_cols = resolve_edge_columns(local_edges_raw)
                local_edges = prepare_edges(local_edges_raw, local_edge_cols)
                if local_edge_cols["relation"] is not None:
                    rel_col = str(local_edge_cols["relation"])
                    local_edges = local_edges.loc[
                        local_edges[rel_col].astype(str).map(_is_ppi_relation_value)
                    ].copy()
                local_std = pd.DataFrame({
                    "Source": local_edges[str(local_edge_cols["source"])].astype(str),
                    "Target": local_edges[str(local_edge_cols["target"])].astype(str),
                    "Relation": "protein_protein",
                    "Score": (
                        pd.to_numeric(
                            local_edges[str(local_edge_cols["score"])], errors="coerce"
                        ).fillna(1.0)
                        if local_edge_cols["score"] is not None
                        else 1.0
                    ),
                })
                allowed_with_topn = allowed_pool_genes | set(original_top_names)
                local_std = local_std.loc[
                    local_std["Source"].isin(allowed_with_topn)
                    & local_std["Target"].isin(allowed_with_topn)
                ].copy()
                connector_edges = pd.concat(
                    [connector_edges, local_std], ignore_index=True
                ).drop_duplicates(["Source", "Target"], keep="first")
                connector_edge_cols = resolve_edge_columns(connector_edges)
                connector_edges = prepare_edges(connector_edges, connector_edge_cols)
        except Exception as merge_exc:
            warnings.warn(
                f"未能合并 Subnetwork_Edges 作为 PPI 补充：{merge_exc}",
                stacklevel=2,
            )

        connector_graph = build_connector_graph(
            all_nodes,
            node_cols,
            connector_edges,
            connector_edge_cols,
            connector_pool=connector_pool,
            measured_genes=measured_genes,
            terminal_names=original_top_names,
        )

        # 先使用全部允许蛋白确定最多可以共同保留多少个 Top-N。
        # 只有在完整实测组学 PPI 图中仍不连通时，才允许抛弃 Top-N。
        retained_names, dropped_names, groups = select_largest_connectable_top_group(
            connector_graph,
            original_top_names,
        )

        # 映射失败或 PPI 过滤错误时，不再静默输出一个“看似连通”的单节点图。
        diagnostic_dir = (
            args.output_dir.expanduser()
            if args.output_dir is not None
            else compound_dir
        )
        diagnostic_dir.mkdir(parents=True, exist_ok=True)
        diagnostic_stem = f"{safe_filename(args.compound)}_Core_Subnetwork"
        mapping_report_path = diagnostic_dir / f"{diagnostic_stem}_PPI_Mapping_Diagnostics.csv"
        if not kg_mapping_report.empty:
            kg_mapping_report.to_csv(mapping_report_path, index=False, encoding="utf-8-sig")

        min_required = 1 if len(original_top_names) <= 1 else max(2, int(args.min_retained_topn))
        if len(retained_names) < min_required:
            details = "; ".join(f"{key}={value}" for key, value in kg_mapping_diagnostics.items())
            raise RuntimeError(
                f"{protein_pool_mode} 模式的全部允许蛋白加入后，仍没有足够大的 Top-N 可连接分组；"
                f"最大分组仅 {len(retained_names)} 个 Top-N。脚本已停止，"
                "不会再生成仅含 1 个节点的误导性网络。\n"
                f"KG/组学映射诊断：{details}\n"
                f"逐蛋白诊断已保存：{mapping_report_path}"
            )

        if dropped_names and args.fail_on_unreachable:
            raise RuntimeError(
                "以下 Top-N 在全部允许蛋白的 PPI 图中仍无法连接到主体网络："
                + ", ".join(dropped_names)
            )

        retained_set = set(retained_names)
        retained_top_nodes = original_top_nodes.loc[
            original_top_nodes[name_col].isin(retained_set)
        ].copy()
        retained_top_names = retained_top_nodes[name_col].astype(str).tolist()
        if not retained_top_names:
            raise RuntimeError("没有可保留的 Top-N 节点。")

        # 仅在包含保留 Top-N 的连通分量中求 Steiner 子图，避免无关分量增加计算量。
        component_nodes = nx.node_connected_component(connector_graph, retained_top_names[0])
        working_graph = connector_graph.subgraph(component_nodes).copy()

        selected_node_set, tree_edges, added_count, steiner_method = steiner_min_connectors(
            working_graph,
            retained_top_names,
            node_cols,
            mode=args.steiner_mode,
            exact_max_nodes=max(1, args.exact_max_nodes),
        )
        added_nodes = [
            name for name in _ordered_graph_nodes(
                working_graph,
                retained_top_names,
                node_cols,
            )
            if name in selected_node_set and name not in retained_set
        ]

        final_nodes = build_final_nodes(
            all_nodes,
            node_cols,
            retained_top_nodes,
            added_nodes,
            omics_df=omics_df,
            omics_gene_col=omics_gene_col,
        )
        final_edges = build_final_edges(
            connector_edges,
            connector_edge_cols,
            tree_edges,
            retained_top_names,
        )

        output_dir = (
            args.output_dir.expanduser()
            if args.output_dir is not None
            else compound_dir
        )
        output_dir.mkdir(parents=True, exist_ok=True)

        figure_paths, positions = draw_core_subnetwork(
            final_nodes,
            node_cols,
            final_edges,
            connector_edge_cols,
            args.compound,
            output_dir,
            layout=args.layout,
            seed=args.seed,
            layout_attempts=args.layout_attempts,
            min_node_distance=args.min_node_distance,
            radial_root=args.radial_root,
            radial_step=args.radial_step,
            radial_aspect_x=args.radial_aspect_x,
            radial_aspect_y=args.radial_aspect_y,
            radial_neighbor_refine=args.radial_neighbor_refine,
            radial_neighbor_strength=args.radial_neighbor_strength,
            radial_neighbor_anchor_weight=args.radial_neighbor_anchor_weight,
            radial_neighbor_crossing_weight=args.radial_neighbor_crossing_weight,
            radial_neighbor_max_passes=args.radial_neighbor_max_passes,
            radial_pendant_compact=args.radial_pendant_compact,
            radial_pendant_target_ratio=args.radial_pendant_target_ratio,
            radial_pendant_long_ratio=args.radial_pendant_long_ratio,
            radial_pendant_crossing_weight=args.radial_pendant_crossing_weight,
            radial_edge_equalize=args.radial_edge_equalize,
            radial_edge_target_ratio=args.radial_edge_target_ratio,
            radial_edge_space_factor=args.radial_edge_space_factor,
            radial_edge_equalize_iterations=args.radial_edge_equalize_iterations,
            radial_edge_spring_strength=args.radial_edge_spring_strength,
            radial_edge_repulsion_strength=args.radial_edge_repulsion_strength,
            radial_edge_anchor_weight=args.radial_edge_anchor_weight,
            radial_edge_crossing_weight=args.radial_edge_crossing_weight,
            figure_width=args.figure_width,
            figure_height=args.figure_height,
            node_size=args.node_size,
            label_fontsize=args.label_fontsize,
            dpi=args.dpi,
            show_title=args.show_title,
        )

        stem = f"{safe_filename(args.compound)}_Core_Subnetwork"
        nodes_output = output_dir / f"{stem}_Nodes.csv"
        edges_output = output_dir / f"{stem}_Edges.csv"
        report_output = output_dir / f"{stem}_Connector_Report.csv"
        positions_output = output_dir / f"{stem}_Layout_Positions.csv"

        final_nodes.to_csv(nodes_output, index=False, encoding="utf-8-sig")
        final_edges.to_csv(edges_output, index=False, encoding="utf-8-sig")

        report_rows = []
        candidate_col = str(node_cols["candidate"]) if node_cols["candidate"] is not None else None
        node_lookup = all_nodes.set_index(name_col, drop=False)
        for order, node in enumerate(added_nodes, start=1):
            is_candidate = False
            if candidate_col is not None and node in node_lookup.index:
                row = node_lookup.loc[node]
                if isinstance(row, pd.DataFrame):
                    row = row.iloc[0]
                is_candidate = parse_bool_value(row.get(candidate_col))
            report_rows.append(
                {
                    "Record_Type": (
                        "Added_Measured_Omics_Protein"
                        if connector_pool == "measured-omics"
                        else "Added_Candidate_Protein"
                    ),
                    "Node": node,
                    "Order": order,
                    "Is_Candidate": is_candidate,
                    "Reason": f"Steiner connector selected by {steiner_method}",
                }
            )
        for node in dropped_names:
            report_rows.append(
                {
                    "Record_Type": (
                        "Dropped_Only_After_Full_Omics_Search"
                        if connector_pool == "measured-omics"
                        else "Dropped_After_Candidates_Only_Search"
                    ),
                    "Node": node,
                    "Order": "",
                    "Is_Candidate": True,
                    "Reason": (
                        "No protein-protein path to the largest TopN group after allowing "
                        "all measured omics proteins"
                        if connector_pool == "measured-omics"
                        else "No path to the largest TopN group when only candidate proteins are allowed"
                    ),
                }
            )
        pd.DataFrame(
            report_rows,
            columns=["Record_Type", "Node", "Order", "Is_Candidate", "Reason"],
        ).to_csv(report_output, index=False, encoding="utf-8-sig")

        pd.DataFrame(
            [
                {"Node": node, "X": float(xy[0]), "Y": float(xy[1])}
                for node, xy in positions.items()
            ]
        ).to_csv(positions_output, index=False, encoding="utf-8-sig")

        print(f"Top-N 排名文件：{rank_path}")
        print(f"Top-N 排名指标：{node_cols['rank']}（升序，数值越小越靠前）")
        print(f"蛋白池模式：{protein_pool_mode}")
        if connector_pool == "measured-omics":
            print(f"完整组学表：{omics_path}")
            print(f"组学表实测蛋白数：{len(allowed_pool_genes)}")
        else:
            print("完整组学表：未读取")
            print(f"Candidates_Rank 候选蛋白数：{len(allowed_pool_genes)}")
        print(f"KG edges：{args.kg_edges.expanduser()}")
        print(f"KG nodes：{args.kg_nodes.expanduser()}")
        for key, value in kg_mapping_diagnostics.items():
            print(f"映射诊断 {key}：{value}")
        print(f"逐蛋白映射诊断：{mapping_report_path}")
        print(f"允许连接图节点数：{connector_graph.number_of_nodes()}")
        print(f"允许连接图 PPI 边数：{connector_graph.number_of_edges()}")
        print(f"原始 TIDPC Top-N 节点数：{len(original_top_nodes)}")
        print("原始 Top-N：" + ", ".join(original_top_names))
        print(f"最终保留 Top-N 节点数：{len(retained_top_nodes)}")
        if dropped_names:
            print("在完整允许蛋白图中仍不可连接、最终抛弃的 Top-N：" + ", ".join(dropped_names))
            print("完整允许蛋白图中的 Top-N 分组：")
            for group in groups:
                print("  - " + ", ".join(group))
        else:
            print("全部 Top-N 均已保留。")
        print(f"Steiner 方法：{steiner_method}")
        added_label = "实测组学蛋白" if connector_pool == "measured-omics" else "候选蛋白"
        print(f"新增{added_label}数：{added_count}")
        if added_nodes:
            print(f"新增{added_label}：" + ", ".join(added_nodes))
        else:
            if len(retained_top_nodes) == len(original_top_nodes):
                print("无需新增蛋白，全部 Top-N 已经形成一个整体。")
            else:
                print("无需新增蛋白；当前最大可连接 Top-N 分组内部已连通。")
        print(f"最终绘制节点数：{len(final_nodes)}")
        print(f"最终绘制边数：{len(final_edges)}")

        for path in figure_paths:
            print(f"已保存：{path}")
        print(f"已保存：{nodes_output}")
        print(f"已保存：{edges_output}")
        print(f"已保存：{report_output}")
        print(f"已保存：{positions_output}")
        return 0

    except Exception as exc:
        print(f"错误：{exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
