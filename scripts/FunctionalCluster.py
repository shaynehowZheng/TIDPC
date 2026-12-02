import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.manifold import TSNE
from sklearn.cluster import KMeans
import os
import pickle
import hashlib
import matplotlib.cm as cm
import gseapy as gp  # 需要 pip install gseapy
import time  # <--- 记得在文件顶部导入这个
from adjustText import adjust_text
from KEGG import plot_enrichment_barplot
# 只有在不开代理完全连不上外网时才使用这一步
# 将 '127.0.0.1:7890' 替换为你 VPN 软件显示的端口
# proxy = "http://127.0.0.1:7890" 

# os.environ['http_proxy'] = proxy
# os.environ['https_proxy'] = proxy
# os.environ['HTTP_PROXY'] = proxy
# os.environ['HTTPS_PROXY'] = proxy

# print(f"已强制设置代理为: {proxy}")

# ================= 配置区域 =================
drug_name = "SLBZ"
score_col = "omics_network"  
top_n = 30              
N_CLUSTERS = 5

# 富集分析配置
# 可选数据库: 'KEGG_2021_Human', 'GO_Biological_Process_2023', 'GO_Molecular_Function_2023', 'GO_Cellular_Component_2023', 'Reactome_2022'
ENRICH_DBS = ['KEGG_2021_Human'] 
ENRICH_P_VALUE_CUTOFF = 0.05

# 路径设置
base_dir = f"scripts/results/{drug_name}"
score_path = f"{base_dir}/{drug_name}_integrated_scores.csv"
output_dir = f"{base_dir}/clustering"
enrich_dir = f"{base_dir}/enrichment"  # 新增富集分析结果目录

vec_go_path = "datasets/gene_vec_go_256.csv"
vec_archs4_path = "datasets/gene_vec_archs4_256.csv"
mapping_path = "datasets/data/ENSGID_to_NCBIGeneID.txt"

TSNE_CACHE_DIR = "datasets/tsne_cache"
TSNE_CACHE_FILE = os.path.join(TSNE_CACHE_DIR, f"tsne_results_2d_{drug_name}.pkl")

# 创建必要目录
os.makedirs(output_dir, exist_ok=True)
os.makedirs(enrich_dir, exist_ok=True)
os.makedirs(TSNE_CACHE_DIR, exist_ok=True)

cmap_discrete = cm.get_cmap('viridis', N_CLUSTERS) 
# ================= 工具函数 =================

def calculate_feature_hash(vec_go_path, vec_archs4_path):
    hash_md5 = hashlib.md5()
    for filepath in [vec_go_path, vec_archs4_path]:
        if os.path.exists(filepath):
            with open(filepath, 'rb') as f:
                for chunk in iter(lambda: f.read(4096), b""):
                    hash_md5.update(chunk)
    return hash_md5.hexdigest()

def save_tsne_cache(aligned_ids, tsne_results, feature_hash):
    print(f"正在保存全局 t-SNE 结果到缓存...")
    cache_data = {
        'aligned_ids': aligned_ids,
        'tsne_results': tsne_results,
        'feature_hash': feature_hash,
        'dimensions': 2
    }
    try:
        with open(TSNE_CACHE_FILE, 'wb') as f:
            pickle.dump(cache_data, f)
    except Exception as e:
        print(f"⚠ 缓存保存失败: {e}")

# ================= 富集分析核心函数 =================

def run_enrichment(gene_list, group_name, category_name):
    """
    运行富集分析并保存结果
    :param gene_list: 基因 Symbol 列表
    :param group_name: 组名 (例如 'All_Genes', 'Task1_Cluster0')
    :param category_name: 类别 (例如 'KEGG', 'GO')
    """
    if len(gene_list) < 3:
        print(f"  [跳过] {group_name} 基因数量太少 ({len(gene_list)})，无法进行富集分析")
        return

    print(f"  正在进行富集分析: {group_name} (N={len(gene_list)})...")
    
    try:
        # 调用 Enrichr API
        enr = gp.enrichr(gene_list=gene_list,
                         gene_sets=ENRICH_DBS,
                         organism='human', 
                         outdir=None) # 不自动保存，手动处理
        
        results = enr.results
        # 筛选显著结果
        sig_results = results[results['Adjusted P-value'] < ENRICH_P_VALUE_CUTOFF]
        
        if sig_results.empty:
            print(f"    - {group_name}: 无显著富集通路")
            return

        # 保存 CSV
        out_csv = os.path.join(enrich_dir, f"{group_name}_enrichment.csv")
        results.to_csv(out_csv, index=False)
        
        out_img = os.path.join(enrich_dir, f"{group_name}_barplot.png")
        plot_enrichment_barplot(results.copy(), 'KEGG Pathways', out_img)
            
    except Exception as e:
        print(f"  ⚠ {group_name} 富集分析出错: {e}")

# ================= 数据处理 =================

def load_data_and_process():
    print("正在读取特征数据...")
    df_vec_go = pd.read_csv(vec_go_path, header=None, index_col=0)
    df_vec_archs4 = pd.read_csv(vec_archs4_path, header=None, index_col=0)
    
    common_ids = sorted(list(set(df_vec_go.index) & set(df_vec_archs4.index)))
    features_go = df_vec_go.loc[common_ids].values
    features_archs4 = df_vec_archs4.loc[common_ids].values
    features_concat = np.hstack([features_go, features_archs4])
    
    print(f"正在读取评分文件: {score_path}")
    if not os.path.exists(score_path):
        raise FileNotFoundError(f"找不到评分文件: {score_path}")
    df_score = pd.read_csv(score_path)
    
    # 构建 ID 映射字典
    df_map = pd.read_csv(mapping_path, sep="\t").dropna(subset=['NCBI gene (formerly Entrezgene) ID'])
    symbol_to_id = dict(zip(df_map['Gene name'], df_map['NCBI gene (formerly Entrezgene) ID'].astype(int)))
    id_to_symbol = dict(zip(df_map['NCBI gene (formerly Entrezgene) ID'].astype(int), df_map['Gene name'])) # 反向映射
    
    if 'entrez_id' not in df_score.columns:
        df_score['entrez_id'] = df_score['Gene Symbol'].map(symbol_to_id)
    
    df_score_clean = df_score.dropna(subset=['entrez_id']).copy()
    df_score_clean['entrez_id'] = df_score_clean['entrez_id'].astype(int)
    scored_ids = set(df_score_clean['entrez_id'].values)
    
    # 目标基因
    target_ids = sorted(list(set(common_ids) & scored_ids))
    target_indices = [common_ids.index(i) for i in target_ids]
    target_features = features_concat[target_indices]
    
    # Top N 基因
    df_target_score = df_score_clean[df_score_clean['entrez_id'].isin(target_ids)]
    df_top_n = df_target_score.sort_values(by=score_col, ascending=False).head(top_n)
    top_n_map = dict(zip(df_top_n['entrez_id'], df_top_n['Gene Symbol']))
    
    # 获取全量 Symbol 列表 (用于 Angle 1)
    # 注意：这里我们只取那些既有评分又有特征向量的基因，因为只有它们参与了聚类
    target_symbols = [id_to_symbol.get(uid, str(uid)) for uid in target_ids]

    return {
        'all_ids': common_ids,
        'all_features': features_concat,
        'target_ids': target_ids,
        'target_indices': target_indices,
        'target_features': target_features,
        'top_n_map': top_n_map,
        'target_symbols': target_symbols,
        'id_to_symbol': id_to_symbol
    }

def perform_kmeans(data, n_clusters):
    kmeans = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
    return kmeans.fit_predict(data)

def analyze_clusters_enrichment(labels, target_ids, id_to_symbol, task_prefix):
    """
    对聚类结果进行批量富集分析
    """
    print(f"\n>> 开始对 {task_prefix} 的聚类结果进行富集分析...")
    
    df_cluster = pd.DataFrame({'entrez_id': target_ids, 'cluster': labels})
    df_cluster['symbol'] = df_cluster['entrez_id'].map(id_to_symbol)
    
    for i in range(N_CLUSTERS):
        cluster_genes = df_cluster[df_cluster['cluster'] == i]['symbol'].dropna()
        cluster_genes.to_csv(os.path.join(enrich_dir, f"{task_prefix}_Cluster{i}_genes.txt"), index=False, header=False)
        cluster_genes = cluster_genes.tolist()
        group_name = f"{task_prefix}_Cluster{i}"
        
        # 运行分析
        run_enrichment(cluster_genes, group_name, "Cluster")
        
        # === 新增：防止 503 错误的各种延时 ===
        print("  ...等待 5 秒以避免服务器限流...") 
        time.sleep(5)  # 暂停5秒，如果还是报错，可以改到 10 或 15

def plot_clustering_discrete(x, y, labels, target_ids, top_n_map, title, filename, background_data=None):
    plt.figure(figsize=(12, 10))
    sns.set_style("white")
    
    if background_data is not None:
        plt.scatter(background_data[:, 0], background_data[:, 1], 
                    c='lightgray', s=10, alpha=0.2, label='Background Genes', zorder=0)
    
    id_to_idx = {uid: i for i, uid in enumerate(target_ids)}
    
    for i in range(N_CLUSTERS):
        idx = labels == i
        color = cmap_discrete(i)
        plt.scatter(x[idx], y[idx], color=color, label=f'Cluster {i}', 
                    s=40, alpha=0.8, edgecolor='white', linewidth=0.5, zorder=2)
    
    top_n_indices = [id_to_idx[uid] for uid in top_n_map.keys() if uid in id_to_idx]
    if top_n_indices:
        plt.scatter(x[top_n_indices], y[top_n_indices], 
                    s=80, facecolors='none', edgecolors='red', linewidth=1.5, zorder=3, label=f'Top {top_n} Candidates')

    texts = []
    for uid, symbol in top_n_map.items():
        if uid in id_to_idx:
            idx = id_to_idx[uid]
            texts.append(plt.text(x[idx], y[idx], symbol, fontsize=9, fontweight='bold', color='black', zorder=4))
            
    if adjust_text and texts:
        adjust_text(texts, arrowprops=dict(arrowstyle='-', color='gray', lw=0.5))
    
    plt.title(title, fontsize=16)
    plt.legend(title="Groups", bbox_to_anchor=(1.05, 1), loc='upper left')
    
    save_path = os.path.join(output_dir, filename)
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close() # 关闭图片释放内存
    print(f"✓ 图片已保存: {save_path}")

# ================= 主逻辑 =================

def main():
    data = load_data_and_process()
    id_to_symbol = data['id_to_symbol']
    
    print("\n" + "="*50)
    print("Step 0: 基础集合富集分析")
    print("="*50)
    
    # ---------------- Task 1 ----------------
    print("\n" + "="*50)
    print("Task 1: 512维聚类 + 富集分析")
    print("="*50)
    labels_high = perform_kmeans(data['target_features'], N_CLUSTERS)
    
    # 可视化
    tsne_subset = TSNE(n_components=2, random_state=42, init='pca', learning_rate='auto').fit_transform(data['target_features'])
    plot_clustering_discrete(tsne_subset[:, 0], tsne_subset[:, 1], labels_high, 
                             data['target_ids'], data['top_n_map'], 
                             f"Task 1: Clustering on 512D Vectors", "1_high_dim.png")
    
    # Angle 3 (Task 1): 聚类富集
    analyze_clusters_enrichment(labels_high, data['target_ids'], id_to_symbol, "Task1_HighDim")

    # # ---------------- Task 2 ----------------
    # print("\n" + "="*50)
    # print("Task 2: 局部 2D 聚类 + 富集分析")
    # print("="*50)
    # labels_low = perform_kmeans(tsne_subset, N_CLUSTERS)
    
    # plot_clustering_discrete(tsne_subset[:, 0], tsne_subset[:, 1], labels_low, 
    #                          data['target_ids'], data['top_n_map'], 
    #                          f"Task 2: Clustering on Subset 2D t-SNE", "2_subset_low_dim.png")
    
    # # Angle 3 (Task 2): 聚类富集
    # analyze_clusters_enrichment(labels_low, data['target_ids'], id_to_symbol, "Task2_Subset2D")

    # # ---------------- Task 3 ----------------
    # print("\n" + "="*50)
    # print("Task 3: 全局 t-SNE 上下文聚类 + 富集分析")
    # print("="*50)
    
    # global_tsne_results = None
    # feature_hash = calculate_feature_hash(vec_go_path, vec_archs4_path)
    
    # if os.path.exists(TSNE_CACHE_FILE):
    #     try:
    #         with open(TSNE_CACHE_FILE, 'rb') as f:
    #             cache = pickle.load(f)
    #         if cache.get('feature_hash') == feature_hash and len(cache['aligned_ids']) == len(data['all_ids']):
    #             print("✓ 成功加载全局 t-SNE 缓存")
    #             global_tsne_results = cache['tsne_results']
    #         else:
    #             print("⚠ 缓存过期或特征数据已变更，将重新计算")
    #     except Exception:
    #         pass
            
    # if global_tsne_results is None:
    #     print("⚡ 正在计算全局 t-SNE (这需要几分钟)...")
    #     tsne_all = TSNE(n_components=2, random_state=42, init='pca', learning_rate='auto', n_jobs=-1)
    #     global_tsne_results = tsne_all.fit_transform(data['all_features'])
    #     save_tsne_cache(data['all_ids'], global_tsne_results, feature_hash)
    
    # target_global_coords = global_tsne_results[data['target_indices']]
    # labels_global = perform_kmeans(target_global_coords, N_CLUSTERS)
    
    # plot_clustering_discrete(
    #     target_global_coords[:, 0], target_global_coords[:, 1], labels_global, 
    #     data['target_ids'], data['top_n_map'], 
    #     f"Task 3: Clustering on Global t-SNE Context", "3_global_context.png",
    #     background_data=global_tsne_results
    # )
    
    # # Angle 3 (Task 3): 聚类富集
    # analyze_clusters_enrichment(labels_global, data['target_ids'], id_to_symbol, "Task3_GlobalContext")

if __name__ == "__main__":
    main()