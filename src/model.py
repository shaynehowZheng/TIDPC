import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GATv2Conv, GCNConv, RGCNConv, BatchNorm

# ==========================================
# 模型 1: GAT (图注意力网络 - 现有的核心模型)
# ==========================================
class TargetDiscoveryGAT(nn.Module):
    def __init__(self, node_in_dim=14, edge_in_dim=1, global_in_dim=2, hidden_dim=32, num_heads=4, dropout=0.4):
        super().__init__()
        self.dropout_ratio = dropout
        
        self.conv1 = GATv2Conv(node_in_dim, hidden_dim, heads=num_heads, edge_dim=edge_in_dim, concat=True, dropout=dropout)
        self.bn1 = BatchNorm(hidden_dim * num_heads)

        self.conv2 = GATv2Conv(hidden_dim * num_heads, hidden_dim, heads=1, edge_dim=edge_in_dim, concat=False, dropout=dropout)
        self.bn2 = BatchNorm(hidden_dim)

        combined_dim = hidden_dim + 1 + global_in_dim
        self.classifier = nn.Sequential(
            nn.Linear(combined_dim, 32),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(32, 1)
        )

    def forward(self, data, return_attention_weights=False):
        x_in, edge_index, edge_attr, batch, global_feat = data.x, data.edge_index, data.edge_attr, data.batch, data.global_feat

        x = self.conv1(x_in, edge_index, edge_attr=edge_attr)
        x = F.elu(self.bn1(x))
        x = F.dropout(x, p=self.dropout_ratio, training=self.training)

        if return_attention_weights:
            x, (edge_index_attn, alpha) = self.conv2(x, edge_index, edge_attr=edge_attr, return_attention_weights=True)
        else:
            x = self.conv2(x, edge_index, edge_attr=edge_attr)
            
        x = F.elu(self.bn2(x))
        x = F.dropout(x, p=self.dropout_ratio, training=self.training)

        pagerank_feat = x_in[:, 7:8] # 索引7 是特征重建后的 PageRank
        global_feat_expanded = global_feat[batch]
        combined_features = torch.cat([x, pagerank_feat, global_feat_expanded], dim=1)

        out = self.classifier(combined_features)
        if return_attention_weights: return out, (edge_index_attn, alpha)
        return out

# ==========================================
# 模型 2: GCN (经典图卷积网络 - 同构图基准)
# ==========================================
class TargetDiscoveryGCN(nn.Module):
    def __init__(self, node_in_dim=14, edge_in_dim=1, global_in_dim=2, hidden_dim=32, num_heads=1, dropout=0.4):
        super().__init__()
        # 注意: GCNConv 的 hidden_dim 我们将其调大以匹配 GAT concat 后的维度容量，保证参数量公平
        expanded_dim = hidden_dim * 2 
        self.dropout_ratio = dropout
        
        self.conv1 = GCNConv(node_in_dim, expanded_dim)
        self.bn1 = BatchNorm(expanded_dim)
        self.conv2 = GCNConv(expanded_dim, hidden_dim)
        self.bn2 = BatchNorm(hidden_dim)

        combined_dim = hidden_dim + 1 + global_in_dim
        self.classifier = nn.Sequential(
            nn.Linear(combined_dim, 32),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(32, 1)
        )

    def forward(self, data, return_attention_weights=False):
        x_in, edge_index, edge_attr, batch, global_feat = data.x, data.edge_index, data.edge_attr, data.batch, data.global_feat
        edge_weight = edge_attr.squeeze(-1) if edge_attr is not None else None

        x = self.conv1(x_in, edge_index, edge_weight=edge_weight)
        x = F.elu(self.bn1(x))
        x = F.dropout(x, p=self.dropout_ratio, training=self.training)

        x = self.conv2(x, edge_index, edge_weight=edge_weight)
        x = F.elu(self.bn2(x))
        x = F.dropout(x, p=self.dropout_ratio, training=self.training)

        pagerank_feat = x_in[:, 7:8]
        global_feat_expanded = global_feat[batch]
        combined_features = torch.cat([x, pagerank_feat, global_feat_expanded], dim=1)

        out = self.classifier(combined_features)
        if return_attention_weights: return out, (None, None) # GCN 无注意力权重
        return out

# ==========================================
# 模型 3: HeteroGNN (异构图神经网络 - 使用关系图卷积 RGCN)
# ==========================================
class TargetDiscoveryHetero(nn.Module):
    def __init__(self, node_in_dim=14, edge_in_dim=1, global_in_dim=2, hidden_dim=32, num_heads=1, dropout=0.4):
        super().__init__()
        self.dropout_ratio = dropout
        expanded_dim = hidden_dim * 2
        
        # 节点有4种类型: Up(0), Down(1), Bridge(2), Disease(3)
        # 异构边的组合 (Src -> Dst) 最多有 4 x 4 = 16 种关系
        self.num_relations = 16
        
        self.conv1 = RGCNConv(node_in_dim, expanded_dim, num_relations=self.num_relations)
        self.bn1 = BatchNorm(expanded_dim)
        
        self.conv2 = RGCNConv(expanded_dim, hidden_dim, num_relations=self.num_relations)
        self.bn2 = BatchNorm(hidden_dim)

        combined_dim = hidden_dim + 1 + global_in_dim
        self.classifier = nn.Sequential(
            nn.Linear(combined_dim, 32),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(32, 1)
        )

    def forward(self, data, return_attention_weights=False):
        x_in, edge_index, batch, global_feat = data.x, data.edge_index, data.batch, data.global_feat
        
        # 动态构建异构边类型 (Edge Type): src_type * 4 + dst_type
        # 这将同构图瞬间转化为 16 个通道的异构图传播！
        node_type = data.node_type
        src_types = node_type[edge_index[0]]
        dst_types = node_type[edge_index[1]]
        edge_type = src_types * 4 + dst_types

        x = self.conv1(x_in, edge_index, edge_type)
        x = F.elu(self.bn1(x))
        x = F.dropout(x, p=self.dropout_ratio, training=self.training)

        x = self.conv2(x, edge_index, edge_type)
        x = F.elu(self.bn2(x))
        x = F.dropout(x, p=self.dropout_ratio, training=self.training)

        pagerank_feat = x_in[:, 7:8] 
        global_feat_expanded = global_feat[batch]
        combined_features = torch.cat([x, pagerank_feat, global_feat_expanded], dim=1)

        out = self.classifier(combined_features)
        if return_attention_weights: return out, (None, None)
        return out