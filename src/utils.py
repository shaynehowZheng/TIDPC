import torch
import numpy as np
import random
import matplotlib
matplotlib.use('Agg')  # 关键修复：强制使用非交互式后端，完美解决 X Server 报错
import matplotlib.pyplot as plt
import os
import networkx as nx
import seaborn as sns 
from sklearn.metrics import roc_curve, auc, precision_recall_curve, average_precision_score
from pyvis.network import Network 

def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    print(f"[Info] Random seed set to {seed}")

def check_dir(path):
    if not os.path.exists(path):
        os.makedirs(path)
        print(f"[Info] Created directory: {path}")

def plot_training_history(history, save_path):
    epochs = range(1, len(history['train_loss']) + 1)
    plt.figure(figsize=(12, 5))
    plt.subplot(1, 2, 1)
    plt.plot(epochs, history['train_loss'], label='Train Loss')
    plt.plot(epochs, history['val_loss'], label='Val Loss')
    plt.title('Loss History')
    plt.xlabel('Epochs')
    plt.ylabel('Loss')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    plt.subplot(1, 2, 2)
    plt.plot(epochs, history['val_recall_10'], label='Recall@10', color='green')
    plt.plot(epochs, history['val_mrr'], label='MRR', color='orange')
    plt.title('Validation Metrics')
    plt.xlabel('Epochs')
    plt.ylabel('Score')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(save_path)
    plt.close()

def plot_global_cv_metrics(fold_metrics_list, global_results, output_dir):
    y_true_global = global_results['y_true']
    y_score_global = global_results['y_score']
    
    # 1. ROC
    plt.figure(figsize=(8, 6))
    for i, res in enumerate(fold_metrics_list):
        fpr, tpr, _ = roc_curve(res['y_true'], res['y_score'])
        roc_auc = auc(fpr, tpr)
        plt.plot(fpr, tpr, lw=1, alpha=0.3, label=f'Fold {i+1} (AUC = {roc_auc:.2f})')

    fpr_g, tpr_g, _ = roc_curve(y_true_global, y_score_global)
    auc_g = auc(fpr_g, tpr_g)
    plt.plot(fpr_g, tpr_g, color='b', label=f'Global OOF (AUC = {auc_g:.2f})', lw=2.5, alpha=.9)
    plt.plot([0, 1], [0, 1], linestyle='--', lw=2, color='r', label='Chance', alpha=.8)
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title('ROC Curve (Diff Genes Only)')
    plt.legend(loc="lower right")
    plt.grid(True, alpha=0.3)
    plt.savefig(os.path.join(output_dir, 'cv_roc_curve_global.png'), dpi=300)
    plt.close()

    # 2. PR
    plt.figure(figsize=(8, 6))
    for i, res in enumerate(fold_metrics_list):
        precision, recall, _ = precision_recall_curve(res['y_true'], res['y_score'])
        avg_prec = average_precision_score(res['y_true'], res['y_score'])
        plt.plot(recall, precision, lw=1, alpha=0.3, label=f'Fold {i+1} (AP = {avg_prec:.2f})')
        
    precision_g, recall_g, _ = precision_recall_curve(y_true_global, y_score_global)
    avg_prec_g = average_precision_score(y_true_global, y_score_global)
    plt.plot(recall_g, precision_g, color='b', lw=2.5, label=f'Global OOF (AP = {avg_prec_g:.2f})')
    plt.xlabel('Recall')
    plt.ylabel('Precision')
    plt.title('PR Curve (Diff Genes Only)')
    plt.legend(loc="best")
    plt.grid(True, alpha=0.3)
    plt.savefig(os.path.join(output_dir, 'cv_pr_curve_global.png'), dpi=300)
    plt.close()

def plot_attention_graph(data, edge_index_attn, alpha_weights, save_path, drug_name):
    """
    使用 PyVis 绘制并保存交互式的注意力权重网络图 (.html)
    """
    net = Network(height="900px", width="100%", directed=True, bgcolor="#ffffff", font_color="#333333")
    net.force_atlas_2based(gravity=-60, central_gravity=0.01, spring_length=120, spring_strength=0.08, damping=0.4, overlap=0)
    
    node_names = data.node_names
    for i, name in enumerate(node_names):
        is_diff = data.x[i, 2].item() == 1.0
        is_disease = data.x[i, 3].item() == 1.0
        is_target = data.y[i].item() == 1.0
        
        if is_target:
            node_color = '#ffd166' 
            node_shape = 'star'
            node_size = 40
            n_type = "True Target"
        elif is_disease:
            node_color = '#ff6b6b' 
            node_shape = 'square'
            node_size = 30
            n_type = "Disease"
        elif is_diff:
            node_color = '#457b9d' 
            node_shape = 'dot'
            node_size = 18
            n_type = "Diff Gene"
        else:
            node_color = '#ced4da' 
            node_shape = 'dot'
            node_size = 12
            n_type = "Bridge Node"
            
        tooltip = f"Gene/Node: {name}\nType: {n_type}"
        net.add_node(n_id=int(i), label=str(name), title=tooltip, color=node_color, shape=node_shape, size=int(node_size))
        
    edges = edge_index_attn.t().numpy()
    weights = alpha_weights.numpy().flatten()
    threshold = np.percentile(weights, 75) if len(weights) > 0 else 0
    
    for (u, v), w in zip(edges, weights):
        if u == v: continue
        if w >= threshold:
            edge_width = max(2.0, float(w * 15)) 
            edge_color = "rgba(69, 123, 157, 0.9)" 
            edge_title = f"Attention: {w:.4f} (High)"
        else:
            edge_width = 1.0
            edge_color = "rgba(220, 220, 220, 0.6)" 
            edge_title = f"Attention: {w:.4f} (Base Edge)"
            
        net.add_edge(source=int(u), to=int(v), value=float(w), width=edge_width, title=edge_title, color=edge_color)
            
    net.save_graph(save_path)

# =========================================================================
# 新增: 数据分布可视化 (EDA)
# =========================================================================

def plot_summary_statistics(summary_df, output_dir):
    """
    绘制并保存化合物的 Status 和 Indications 的分布条形图
    """
    import pandas as pd
    plt.figure(figsize=(16, 7))
    
    # 子图1: 药物状态 (Status) 分布
    plt.subplot(1, 2, 1)
    if 'Status' in summary_df.columns:
        # 清洗大小写不一致的问题 (比如 Approved vs approved)
        cleaned_status = summary_df['Status'].astype(str).str.title()
        status_counts = cleaned_status.value_counts()
        
        # 修复 FutureWarning: 增加 hue 变量并设置 legend=False
        sns.barplot(
            x=status_counts.values, 
            y=status_counts.index, 
            hue=status_counts.index, 
            palette='Set2', 
            edgecolor='black', 
            legend=False
        )
        
        plt.title('Distribution of Compound Status', fontsize=14)
        plt.xlabel('Number of Compounds', fontsize=12)
        plt.ylabel('Status', fontsize=12)
        plt.grid(axis='x', alpha=0.3)
        for i, v in enumerate(status_counts.values):
            plt.text(v + 0.1, i, str(v), va='center', fontweight='bold')

    # 子图2: 适应症 (Indications) 分布
    plt.subplot(1, 2, 2)
    if 'Indications' in summary_df.columns:
        # 同样清洗字符串，并只取 Top 15，避免条目过多看不清
        cleaned_ind = summary_df['Indications'].astype(str).str.lower().str.strip()
        ind_counts = cleaned_ind.value_counts().head(15)
        
        # 修复 FutureWarning: 增加 hue 变量并设置 legend=False
        sns.barplot(
            x=ind_counts.values, 
            y=ind_counts.index, 
            hue=ind_counts.index, 
            palette='viridis', 
            edgecolor='black',
            legend=False
        )
        
        plt.title('Top 15 Compound Indications', fontsize=14)
        plt.xlabel('Number of Compounds', fontsize=12)
        plt.ylabel('Indication', fontsize=12)
        plt.grid(axis='x', alpha=0.3)
        for i, v in enumerate(ind_counts.values):
            plt.text(v + 0.1, i, str(v), va='center', fontweight='bold')

    plt.tight_layout()
    save_path = os.path.join(output_dir, 'summary_statistics_dist.png')
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()

def plot_diff_protein_distribution(diff_counts_dict, output_dir):
    """
    绘制每个药物所包含的“差异蛋白数量”分布直方图
    """
    plt.figure(figsize=(10, 6))
    counts = list(diff_counts_dict.values())
    
    if not counts:
        return
        
    # 绘制直方图和核密度估计(KDE)
    sns.histplot(counts, bins=30, kde=True, color='#e63946', edgecolor='black', alpha=0.7)
    
    # 添加中位数和均值参考线
    median_val = np.median(counts)
    mean_val = np.mean(counts)
    plt.axvline(median_val, color='#1d3557', linestyle='--', linewidth=2, label=f'Median: {median_val:.0f}')
    plt.axvline(mean_val, color='#457b9d', linestyle=':', linewidth=2, label=f'Mean: {mean_val:.0f}')
    
    plt.title('Distribution of Differential Protein Counts per Compound', fontsize=15)
    plt.xlabel('Number of Significant Proteins (FC>cutoff & p<cutoff)', fontsize=12)
    plt.ylabel('Frequency (Number of Compounds)', fontsize=12)
    plt.legend(fontsize=11)
    plt.grid(axis='y', alpha=0.3)
    
    plt.tight_layout()
    save_path = os.path.join(output_dir, 'diff_proteins_distribution.png')
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()