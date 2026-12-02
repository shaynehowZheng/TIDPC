import json
import glob
import pandas as pd
import networkx as nx
import numpy as np
from pathlib import Path
from pyvis.network import Network

# 示例参数 (与原始脚本保持一致)
DRUG_NAME_EXAMPLE = 'Resmetirom-100uM'
TOP_PERCENT_INTERMEDIARIES_EXAMPLE = 0.3
TARGET_DISEASE = 'metabolic dysfunction-associated steatotic liver disease'


def _resolve_parquet_paths(path_or_paths, kind: str) -> list[Path]:
    """将文件、目录、glob 或路径列表解析为 parquet 文件列表。"""
    if isinstance(path_or_paths, (str, Path)):
        candidates = [path_or_paths]
    else:
        candidates = list(path_or_paths)

    resolved = []
    for candidate in candidates:
        candidate = Path(candidate)
        candidate_str = str(candidate)
        if any(char in candidate_str for char in "*?["):
            resolved.extend(Path(x) for x in glob.glob(candidate_str))
        elif candidate.is_dir():
            # 优先匹配对应类型；匹配不到时读取目录下全部 parquet
            matched = sorted(candidate.glob(f"*{kind}*.parquet"))
            resolved.extend(matched or sorted(candidate.glob("*.parquet")))
        elif candidate.is_file():
            resolved.append(candidate)
        else:
            raise FileNotFoundError(f"找不到 parquet 路径: {candidate}")

    resolved = sorted(dict.fromkeys(path.resolve() for path in resolved))
    if not resolved:
        raise FileNotFoundError(f"没有找到可用的 {kind} parquet 文件。")
    return resolved


def _parse_properties(value) -> dict:
    """兼容 JSON 字符串、字典和空值。"""
    if isinstance(value, dict):
        return value
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return {}
    if isinstance(value, str):
        try:
            parsed = json.loads(value)
            return parsed if isinstance(parsed, dict) else {}
        except json.JSONDecodeError:
            return {}
    return {}


def load_parquet_knowledge_graph(
    edges_path='datasets/edges.parquet',
    nodes_path='datasets/nodes.parquet',
    ppi_default_score: float = 1.0
) -> pd.DataFrame:
    """
    读取 nodes/edges parquet，并转换为旧 kg.csv 使用的统一字段：
    x_name, y_name, relation, score。

    支持单个合并文件，也支持目录、glob 或多个拆分 parquet 文件。
    """
    node_files = _resolve_parquet_paths(nodes_path, 'node')
    edge_files = _resolve_parquet_paths(edges_path, 'edge')

    df_nodes = pd.concat(
        [pd.read_parquet(path, columns=['id', 'label', 'properties']) for path in node_files],
        ignore_index=True
    ).drop_duplicates(subset=['id'], keep='first')
    df_edges = pd.concat(
        [pd.read_parquet(path) for path in edge_files],
        ignore_index=True
    )

    required_node_cols = {'id', 'label', 'properties'}
    required_edge_cols = {'from', 'to', 'label', 'relation', 'properties'}
    if not required_node_cols.issubset(df_nodes.columns):
        missing = required_node_cols - set(df_nodes.columns)
        raise KeyError(f"nodes.parquet 缺少字段: {sorted(missing)}")
    if not required_edge_cols.issubset(df_edges.columns):
        missing = required_edge_cols - set(df_edges.columns)
        raise KeyError(f"edges.parquet 缺少字段: {sorted(missing)}")

    node_name_map = {}
    for row in df_nodes.itertuples(index=False):
        props = _parse_properties(row.properties)
        label = str(row.label).upper()
        if label == 'GEN':
            display_name = props.get('symbol') or props.get('name') or row.id
        elif label == 'DIS':
            display_name = props.get('name') or props.get('code') or row.id
        else:
            display_name = props.get('name') or props.get('symbol') or row.id
        node_name_map[row.id] = str(display_name)

    edge_rows = []
    for row in df_edges.to_dict(orient='records'):
        edge_label = str(row['label']).upper()
        raw_relation = str(row['relation']).upper()

        if edge_label == 'GEN-GEN' or raw_relation == 'INTERACTS_WITH':
            relation = 'protein_protein'
            score = float(ppi_default_score)
        elif edge_label in {'DIS-GEN', 'GEN-DIS'} or raw_relation == 'ASSOCIATED_WITH':
            relation = 'disease_protein'
            props = _parse_properties(row['properties'])
            score = props.get('evidence_score', 1.0)
        else:
            continue

        try:
            score = float(score)
        except (TypeError, ValueError):
            score = 1.0 if relation == 'disease_protein' else float(ppi_default_score)

        edge_rows.append({
            'x_name': node_name_map.get(row['from'], row['from']),
            'y_name': node_name_map.get(row['to'], row['to']),
            'relation': relation,
            'score': score,
            'source_id': row['from'],
            'target_id': row['to'],
            'edge_label': row['label'],
            'raw_relation': row['relation']
        })

    if not edge_rows:
        raise ValueError('未从 edges.parquet 中识别到 DIS-GEN 或 GEN-GEN 边。')

    df_kg = pd.DataFrame(edge_rows)
    # 同一对节点存在重复证据时保留最大分数，避免 NetworkX 后写入的边覆盖更高权重。
    df_kg = (
        df_kg.sort_values('score', ascending=False)
        .drop_duplicates(subset=['x_name', 'y_name', 'relation'], keep='first')
        .reset_index(drop=True)
    )
    return df_kg


def analyze_drug_disease_network(
    drug_name: str,
    target_disease: str,
    top_percent_intermediaries: float = 0.3,
    base_output_dir: str = 'scripts/results/',
    edges_path='datasets/edges.parquet',
    nodes_path='datasets/nodes.parquet',
    ppi_default_score: float = 1.0
) -> dict:
    """
    基于 CETSA 差异蛋白和知识图谱 (KG) 构建并分析药物-疾病网络。
    新增: Degree (度) 和 RWR (重启随机游走) 评分。

    Args:
        drug_name: 待分析的药物名称。
        target_disease: 目标疾病名称。
        top_percent_intermediaries: 筛选出的中间节点占差异蛋白数量的比例 (默认 0.3)。
        base_output_dir: 根输出目录 (默认 'scripts/results/')。
        edges_path: 边 parquet 文件、目录、glob 表达式或路径列表。
            默认 'datasets/edges.parquet'。也支持多个拆分文件。
        nodes_path: 节点 parquet 文件、目录、glob 表达式或路径列表。
            默认 'datasets/nodes.parquet'。也支持多个拆分文件。
        ppi_default_score: GEN-GEN 边没有显式权重时使用的默认分数。

    Returns:
        一个包含分析结果路径的字典。
    """
    print(f"--- 启动药物-疾病网络分析: {drug_name} vs {target_disease} ---")
    
    # 设置文件路径
    results_dir = Path(base_output_dir) / drug_name
    results_dir.mkdir(parents=True, exist_ok=True)
    
    # CETSA 数据路径 (来自上一个脚本的输出)
    cetsa_path = results_dir / f'{drug_name}_significant_genes.csv'
    
    output_files = {}

    print("--- 步骤 1: 加载和预处理数据 ---")
    try:
        # 1. 加载 CETSA 数据
        df_cetsa = pd.read_csv(cetsa_path)
        df_cetsa = df_cetsa.drop_duplicates(subset=['Gene Symbol'])
        # 筛选出显著的差异蛋白
        significant_genes = df_cetsa[df_cetsa['significant'] == True]['Gene Symbol'].tolist()
        

        if not significant_genes:
            print("警告: 未找到任何显著的差异蛋白。请检查您的 CETSA 数据。")
            return output_files
        
        # 2. 加载 parquet 节点与边，并转换为原 kg.csv 的内部字段格式
        df_kg = load_parquet_knowledge_graph(
            edges_path=edges_path,
            nodes_path=nodes_path,
            ppi_default_score=ppi_default_score
        )
        print(df_kg.head(2))

        # 疾病名称按大小写不敏感精确匹配，并统一为节点表中的标准名称
        disease_names = pd.concat([
            df_kg.loc[df_kg['relation'] == 'disease_protein', 'x_name'],
            df_kg.loc[df_kg['relation'] == 'disease_protein', 'y_name']
        ]).dropna().astype(str).unique()
        disease_lookup = {name.casefold(): name for name in disease_names}
        canonical_disease = disease_lookup.get(str(target_disease).casefold())
        if canonical_disease is None:
            raise ValueError(
                f"在疾病节点中未找到目标疾病: {target_disease!r}。"
                "请确认该名称与 nodes.parquet 中 properties.name 一致。"
            )
        target_disease = canonical_disease

        df_filtered = df_kg[
            (df_kg['relation'] == 'protein_protein') |
            ((df_kg['relation'] == 'disease_protein') &
             ((df_kg['x_name'] == target_disease) | (df_kg['y_name'] == target_disease)))
        ].copy()

        # 处理分数，避免距离计算出现负值或无穷大
        df_filtered['score'] = pd.to_numeric(df_filtered['score'], errors='coerce')
        df_filtered['score'] = np.where(df_filtered['score'] > 0, df_filtered['score'], 0.01)
        df_filtered['distance'] = 1 / df_filtered['score']

    except (FileNotFoundError, ValueError, KeyError, ImportError) as e:
        print(f"错误: 文件未找到。请检查路径是否正确: {e}")
        return output_files
    
    # 计算需要筛选的中间节点数量
    top_n_intermediaries = int(len(significant_genes) * top_percent_intermediaries)
    
    print("--- 步骤 2: 构建完整的知识图谱网络并进行初始筛选 ---")
    G_full = nx.from_pandas_edgelist(
        df_filtered,
        source='x_name',
        target='y_name',
        edge_attr=True,
        create_using=nx.Graph()
    )
    
    # 确保差异蛋白在完整网络中
    significant_genes = [gene for gene in significant_genes if gene in G_full]

    # 初始筛选：找到直接连接差异蛋白和疾病的“桥梁节点”
    neighbors_of_genes = set()
    for gene in significant_genes:
        if gene in G_full:
            neighbors_of_genes.update(G_full.neighbors(gene))
            
    neighbors_of_disease = set()
    if target_disease in G_full:
        neighbors_of_disease.update(G_full.neighbors(target_disease))
        
    bridge_nodes = neighbors_of_genes.intersection(neighbors_of_disease)
    
    # 构建包含所有差异蛋白、疾病和一阶桥梁节点的子图 G
    nodes_for_subgraph = set(significant_genes).union(bridge_nodes)
    nodes_for_subgraph.add(target_disease)
    G = G_full.subgraph(nodes_for_subgraph).copy()

    print(f"  -> 差异蛋白数量: {len(significant_genes)}")
    print(f"  -> 一阶桥梁节点数量: {len(bridge_nodes)}")
    print(f"  -> 初始子网络节点数: {G.number_of_nodes()}，边数: {G.number_of_edges()}")

    
    print("--- 步骤 3: 基于“桥梁分数”筛选关键中间节点 ---")
    
    initial_nodes = set(significant_genes)
    initial_nodes.add(target_disease)
    candidate_intermediaries = set(G.nodes()) - initial_nodes
    
    intermediary_scores = []
    connectivity_scores_list = [] # 用于输出到 CSV
    
    # 预先计算到疾病的距离 (使用最短路径算法)
    try:
        dist_to_disease = nx.shortest_path_length(G, target=target_disease, weight='distance')
    except nx.NetworkXNoPath:
        print(f"警告: 疾病节点 '{target_disease}' 在图中是孤立的。无法进行进一步分析。")
        return output_files
    
    # 预先计算从每个差异蛋白到其他节点的距离
    dist_from_genes = {
        gene: nx.shortest_path_length(G, source=gene, weight='distance') 
        for gene in significant_genes if gene in G
    }

    for node in candidate_intermediaries:
        # --- Part 1: 到疾病的距离 (Distance_to_Disease) ---
        d_disease = dist_to_disease.get(node, float('inf'))
        if d_disease == float('inf'):
            continue 

        # --- Part 2: 广泛连接分数 (Connectivity_Score) ---
        connected_distances = []
        for sig_gene in significant_genes:
            if sig_gene in dist_from_genes and node in dist_from_genes[sig_gene]:
                dist = dist_from_genes[sig_gene][node]
                connected_distances.append(dist)
        
        num_connected = len(connected_distances)
        if num_connected == 0:
            continue

        sum_dist = sum(connected_distances)
        connectivity_score = sum_dist / (num_connected**2 + 1e-9)
        connectivity_scores_list.append((node, connectivity_score))

        # --- Part 3: 最终的桥梁分数 (Bridge Score) ---
        bridge_score = d_disease + connectivity_score * 2
        intermediary_scores.append((node, bridge_score))

    # 排序并选择 Top N
    intermediary_scores.sort(key=lambda x: x[1])
    top_intermediaries = [node for node, score in intermediary_scores[:top_n_intermediaries]]
    
    # 构建精简网络 (Used for final calculations)
    selected_nodes = initial_nodes.union(top_intermediaries)
    simplified_G = G.subgraph(selected_nodes).copy()
    
    print(f"  -> 筛选出 Top {len(top_intermediaries)} 个中间节点。")
    print(f"  -> 精简网络节点数: {simplified_G.number_of_nodes()}，边数: {simplified_G.number_of_edges()}")

    
    print("--- 步骤 4: 计算多维网络评分 (PageRank, Degree, RWR) ---")
    
    # 1. 原始评分: PageRank (全局重要性)
    pagerank_scores = nx.pagerank(simplified_G, weight='score')
    min_pagerank_score = min(pagerank_scores.values()) if pagerank_scores else 0
    
    # 2. 新增评分: Degree (ScoreDegree - 局部连接度)
    # 使用无权度 (degree) 统计连接数量
    degree_scores = dict(simplified_G.degree())
    
    # 3. 新增评分: Random Walk with Restart (ScoreRWR - 疾病相关性)
    # 以疾病节点为种子 (Seed)，计算重启随机游走概率，衡量节点与疾病的密切程度
    if target_disease in simplified_G:
        # personalization 定义了重启时回到各个节点的概率，这里只回到疾病节点
        personalization = {node: 0 for node in simplified_G.nodes()}
        personalization[target_disease] = 1.0
        rwr_scores = nx.pagerank(simplified_G, alpha=0.85, personalization=personalization, weight='score')
    else:
        rwr_scores = {node: 0 for node in simplified_G.nodes()}

    # --- 处理 PageRank 归一化 (用于可视化颜色和 Score 字段) ---
    final_gene_scores = {}
    for gene in significant_genes:
        if gene == target_disease:
            continue
        if nx.has_path(simplified_G, source=gene, target=target_disease):
            final_gene_scores[gene] = pagerank_scores.get(gene, 0)
        else:
            final_gene_scores[gene] = min_pagerank_score * 0.9

    if not final_gene_scores:
        normalized_scores = {}
    else:
        log_scores = {gene: np.log10(score + 1e-3) for gene, score in final_gene_scores.items()}
        min_log_score = min(log_scores.values())
        max_log_score = max(log_scores.values())
        
        if max_log_score > min_log_score:
            normalized_scores = {
                gene: (score - min_log_score) / (max_log_score - min_log_score)
                for gene, score in log_scores.items()
            }
        else:
            normalized_scores = {gene: 0 for gene in final_gene_scores.keys()}

    # --- 步骤 5: 生成网络图与保存结果 ---
    
    # 准备可视化网络
    net = Network(height="800px", width="100%", bgcolor="#ffffff", font_color="black", notebook=True)
    net.toggle_physics(True)
    # 保持原有的样式配置
    net.set_options("""
    var options = {
    "nodes": {
        "font": { "size": 14, "face": "Tahoma" }
    },
    "edges": {
        "color": { "inherit": true },
        "smooth": { "enabled": true, "type": "continuous" }
    },
    "physics": {
        "enabled": true,
        "stabilization": { "iterations": 100 }
    }
    }
    """)

    for node in simplified_G.nodes():
        title = f"Node: {node}"
        size = 15
        
        # 获取各维度分数
        score_val = normalized_scores.get(node, 0) if node in significant_genes else 0
        degree_val = degree_scores.get(node, 0)
        rwr_val = rwr_scores.get(node, 0)

        # 构建 Tooltip 内容
        tooltip_extra = f"<br>Degree: {degree_val}<br>RWR Score: {rwr_val:.6f}"

        if node == target_disease:
            title = f"疾病: {node}"
            size = 25
            color = '#ff6b6b' 
        elif node in significant_genes:
            title = f"差异蛋白: {node}<br>Score (Norm PageRank): {score_val:.4f}{tooltip_extra}"
            size = 15
            red = int(150 * (1 - score_val))
            green = int(150 * (1 - score_val))
            blue = int(150 + 105 * (1 - score_val))
            color = f"rgb({red}, {green}, {blue})"
        elif node in top_intermediaries:
            title = f"中间节点: {node}{tooltip_extra}"
            size = 12
            color = '#999999'
        else:
            color = '#cccccc'
            size = 10
        
        net.add_node(node, label=node, title=title, size=size, color=color)

    for u, v, data in simplified_G.edges(data=True):
        relation_type = data.get('relation', 'unknown')
        edge_title = f"{u} -- {v}<br>Relation: {relation_type}"
        if 'disease' in relation_type:
            edge_color = '#ff8888'
            width = 3
        elif 'protein_protein' in relation_type:
            edge_color = '#8888ff'
            width = 2
        else:
            edge_color = '#dddddd'
            width = 1
        net.add_edge(u, v, title=edge_title, color=edge_color, width=width)

    html_path = results_dir / f'{drug_name}_disease_network.html'
    net.save_graph(str(html_path))
    output_files['network_html'] = str(html_path)
    print(f"网络交互图已保存到 {html_path}")

    # --- 整合并输出所有评分到 CSV ---
    score_data_list = []
    for gene, norm_score in normalized_scores.items():
        score_data_list.append({
            'Gene Symbol': gene,
            'Score': norm_score,  # 原有的 PageRank 归一化分
            'ScoreDegree': degree_scores.get(gene, 0),  # 新增 Degree
            'ScoreRWR': rwr_scores.get(gene, 0)        # 新增 RWR
        })
    
    df_scores = pd.DataFrame(score_data_list)
    # 按综合 Score 排序，也可以改为按 RWR 或 Degree 排序
    df_scores.sort_values(by='Score', ascending=False, inplace=True)
    
    scores_path = results_dir / f'{drug_name}_network_scores.csv'
    df_scores.to_csv(scores_path, index=False)
    output_files['protein_scores_csv'] = str(scores_path)
    print(f"多维蛋白得分 (Score, ScoreDegree, ScoreRWR) 已保存到 {scores_path}")

    # --- 输出关键中间节点得分 ---
    df_intermediary_candidates = pd.DataFrame(connectivity_scores_list, columns=['Gene Symbol', 'Connectivity_Score'])
    df_intermediary_selected = df_intermediary_candidates[df_intermediary_candidates['Gene Symbol'].isin(top_intermediaries)].copy()
    
    # 补充中间节点的 PageRank
    df_intermediary_selected['PageRank_Score'] = df_intermediary_selected['Gene Symbol'].map(pagerank_scores)
    
    df_intermediary_selected.sort_values(by='Connectivity_Score', ascending=True, inplace=True)
    df_intermediary_selected['Connectivity_Scores_Rank'] = df_intermediary_selected['Connectivity_Score'].rank(method='min', ascending=True).astype(int)
    df_intermediary_selected['PageRank_Score_Rank'] = df_intermediary_selected['PageRank_Score'].rank(method='min', ascending=False).astype(int)

    df_intermediary_selected = df_intermediary_selected[[
        'Gene Symbol', 'PageRank_Score', 'PageRank_Score_Rank', 
        'Connectivity_Score', 'Connectivity_Scores_Rank'
    ]]

    intermediary_path = results_dir / f'{drug_name}_intermediary_scores.csv'
    df_intermediary_selected.to_csv(intermediary_path, index=False)
    output_files['intermediary_scores_csv'] = str(intermediary_path)
    print(f"关键中间节点得分和排名已保存到 {intermediary_path}")

    print("\n所有分析步骤完成！")
    return output_files

# --- 示例调用 ---
if __name__ == '__main__':
    # 假设 'datasets/edges.parquet' 和 'datasets/nodes.parquet' 存在
    # 假设上一个脚本已经运行，并生成了 CETSA 差异基因文件

    analysis_results = analyze_drug_disease_network(
        drug_name=DRUG_NAME_EXAMPLE,
        target_disease=TARGET_DISEASE,
        top_percent_intermediaries=TOP_PERCENT_INTERMEDIARIES_EXAMPLE
    )
    
    print("\n--- 分析结果文件路径 ---")
    for key, path in analysis_results.items():
        print(f"{key}: {path}")