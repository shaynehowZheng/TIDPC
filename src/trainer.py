import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
import numpy as np
from tqdm import tqdm
import os
import copy

class EarlyStopping:
    def __init__(self, patience=10, min_delta=0):
        self.patience = patience
        self.min_delta = min_delta
        self.counter = 0
        self.best_loss = None
        self.early_stop = False

    def __call__(self, val_loss):
        if self.best_loss is None:
            self.best_loss = val_loss
        elif val_loss > self.best_loss - self.min_delta:
            self.counter += 1
            if self.counter >= self.patience:
                self.early_stop = True
        else:
            self.best_loss = val_loss
            self.counter = 0

class Trainer:
    def __init__(self, model, device, learning_rate=0.001, weight_decay=1e-3, 
                 pos_weight_value=10.0, uncertain_penalty=0.1,
                 edge_dropout_p=0.0, feature_noise_std=0.0): 
        self.model = model.to(device)
        self.device = device
        self.pos_weight_value = pos_weight_value
        self.uncertain_penalty = uncertain_penalty
        
        self.edge_dropout_p = edge_dropout_p
        self.feature_noise_std = feature_noise_std
        
        self.optimizer = optim.Adam(model.parameters(), lr=learning_rate, weight_decay=weight_decay)
        self.scheduler = optim.lr_scheduler.ReduceLROnPlateau(self.optimizer, mode='min', factor=0.5, patience=5)
        
        self.criterion = nn.BCEWithLogitsLoss(reduction='none')
        self.history = {'train_loss': [], 'val_loss': [], 'val_recall_10': [], 'val_mrr': []}

    def compute_weighted_loss(self, logits, labels, data_x):
        base_loss = self.criterion(logits, labels)
        
        # === 关键修正: 在 14 维特征中，is_diff 的索引已经变成了 4 ===
        is_diff = data_x[:, 4] 
        
        weights = torch.ones_like(labels)
        weights[labels == 1.0] = self.pos_weight_value
        uncertain_mask = (labels == 0.0) & (is_diff == 1.0)
        weights[uncertain_mask] = self.uncertain_penalty
        final_loss = (base_loss * weights).mean()
        return final_loss

    def augment_data(self, data):
        if self.edge_dropout_p <= 0.0 and self.feature_noise_std <= 0.0:
            return data
            
        aug_x = data.x.clone()
        aug_edge_index = data.edge_index.clone()
        aug_edge_attr = data.edge_attr.clone() if data.edge_attr is not None else None
        
        if self.edge_dropout_p > 0.0:
            num_edges = aug_edge_index.size(1)
            keep_mask = torch.rand(num_edges, device=self.device) > self.edge_dropout_p
            aug_edge_index = aug_edge_index[:, keep_mask]
            if aug_edge_attr is not None:
                aug_edge_attr = aug_edge_attr[keep_mask]
                
        if self.feature_noise_std > 0.0:
            noise_mask = torch.zeros_like(aug_x, dtype=torch.bool)
            noise_mask[:, 0] = True
            noise_mask[:, 1] = True
            noise = torch.randn_like(aug_x) * self.feature_noise_std
            aug_x[noise_mask] += noise[noise_mask]
            
        data.x = aug_x
        data.edge_index = aug_edge_index
        data.edge_attr = aug_edge_attr
        return data

    def train_epoch(self, train_loader):
        self.model.train()
        total_loss = 0
        for data in train_loader:
            data = data.to(self.device)
            self.optimizer.zero_grad()
            
            aug_data = self.augment_data(data)
            
            out = self.model(aug_data)
            logits = out.flatten()
            
            loss = self.compute_weighted_loss(logits, aug_data.y, aug_data.x)
            
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
            self.optimizer.step()
            total_loss += loss.item()
        return total_loss / len(train_loader)

    def evaluate(self, loader, k_list=[5, 10]):
        self.model.eval()
        total_loss = 0
        all_ranks = []
        
        with torch.no_grad():
            for data in loader:
                data = data.to(self.device)
                out = self.model(data)
                logits = out.flatten()
                
                loss = self.compute_weighted_loss(logits, data.y, data.x)
                total_loss += loss.item()
                
                batch_ids = data.batch.cpu().numpy()
                scores = torch.sigmoid(out).cpu().numpy().flatten()
                labels = data.y.cpu().numpy().flatten()
                
                # === 关键修正: is_diff 的索引为 4 ===
                is_diff_mask = (data.x[:, 4] == 1.0).cpu().numpy()
                
                num_graphs = data.num_graphs
                for i in range(num_graphs):
                    mask = (batch_ids == i) & is_diff_mask
                    sub_scores = scores[mask]
                    sub_labels = labels[mask]
                    
                    if len(sub_scores) == 0 or np.sum(sub_labels) == 0: 
                        continue
                    
                    sorted_indices = np.argsort(sub_scores)[::-1]
                    sorted_labels = sub_labels[sorted_indices]
                    target_ranks = np.where(sorted_labels == 1)[0]
                    all_ranks.extend(target_ranks + 1)

        metrics = {}
        all_ranks = np.array(all_ranks)
        if len(all_ranks) > 0:
            for k in k_list: metrics[f'Recall@{k}'] = np.sum(all_ranks <= k) / len(all_ranks)
            metrics['MRR'] = np.mean(1.0 / all_ranks)
        else:
            for k in k_list: metrics[f'Recall@{k}'] = 0.0
            metrics['MRR'] = 0.0
            
        metrics['loss'] = total_loss / len(loader)
        return metrics

    def predict_all(self, loader, k_list=[5, 10, 20]):
        self.model.eval()
        y_true_all, y_score_all = [], []
        detailed_drug_results = []
        
        with torch.no_grad():
            for data in loader:
                data = data.to(self.device)
                out = self.model(data)
                
                scores = torch.sigmoid(out).cpu().numpy().flatten()
                labels = data.y.cpu().numpy().flatten()
                
                # === 关键修正: is_diff 的索引为 4 ===
                is_diff_mask = (data.x[:, 4] == 1.0).cpu().numpy()
                
                y_true_all.extend(labels[is_diff_mask])
                y_score_all.extend(scores[is_diff_mask])
                
                batch_ids = data.batch.cpu().numpy()
                num_graphs = data.num_graphs
                
                node_names_flat = []
                if hasattr(data, 'node_names'):
                    for item in data.node_names:
                        if isinstance(item, list):
                            node_names_flat.extend(item)
                        else:
                            node_names_flat.append(item)
                
                for i in range(num_graphs):
                    d_name = data.drug_name[i] if isinstance(data.drug_name, list) else data.drug_name
                    
                    mask_graph = (batch_ids == i)
                    mask_eval = mask_graph & is_diff_mask
                    
                    num_nodes = mask_graph.sum()
                    num_diff = mask_eval.sum()
                    
                    sub_scores = scores[mask_eval]
                    sub_labels = labels[mask_eval]
                    
                    if len(sub_scores) == 0 or np.sum(sub_labels) == 0:
                        detailed_drug_results.append({
                            'Drug': d_name,
                            'Evaluated_Target': 'Not_In_Diff_Genes',
                            'Target_Rank': 9999,
                            'Target_Score': 0.0,
                            'Total_Nodes': num_nodes,
                            'Total_Diff_Candidates': num_diff
                        })
                        continue
                        
                    eval_indices = np.where(mask_eval)[0]
                    sorted_idx_within_eval = np.argsort(sub_scores)[::-1]
                    
                    for rank_zero_based, idx_in_sub in enumerate(sorted_idx_within_eval):
                        if sub_labels[idx_in_sub] == 1.0:
                            actual_node_idx = eval_indices[idx_in_sub]
                            gene_name = node_names_flat[actual_node_idx]
                            detailed_drug_results.append({
                                'Drug': d_name,
                                'Evaluated_Target': gene_name,
                                'Target_Rank': rank_zero_based + 1,
                                'Target_Score': float(sub_scores[idx_in_sub]),
                                'Total_Nodes': int(num_nodes),
                                'Total_Diff_Candidates': int(num_diff)
                            })

        ranks = [r['Target_Rank'] for r in detailed_drug_results if r['Target_Rank'] != 9999]
        target_ranks_arr = np.array(ranks)
        metrics = {}
        if len(target_ranks_arr) > 0:
            for k in k_list: metrics[f'Recall@{k}'] = np.sum(target_ranks_arr <= k) / len(target_ranks_arr)
            metrics['MRR'] = np.mean(1.0 / target_ranks_arr)
        else:
            for k in k_list: metrics[f'Recall@{k}'] = 0.0
            metrics['MRR'] = 0.0

        return {
            'y_true': np.array(y_true_all),
            'y_score': np.array(y_score_all),
            'detailed_results': detailed_drug_results,
            'metrics': metrics,
            'target_ranks': ranks
        }

    def run(self, train_loader, val_loader, epochs=50, save_path=None, patience=15):
        best_mrr = 0.0
        best_model_wts = copy.deepcopy(self.model.state_dict())
        early_stopper = EarlyStopping(patience=patience)
        
        print(f"Start Training (Epochs={epochs}, Patience={patience})...")
        for epoch in range(1, epochs + 1):
            train_loss = self.train_epoch(train_loader)
            val_metrics = self.evaluate(val_loader)
            self.scheduler.step(val_metrics['loss'])
            
            self.history['train_loss'].append(train_loss)
            self.history['val_loss'].append(val_metrics['loss'])
            self.history['val_mrr'].append(val_metrics['MRR'])
            current_lr = self.optimizer.param_groups[0]['lr']

            if epoch % 5 == 0 or epoch == 1:
                print(f"Ep {epoch:03d} | Tr Loss: {train_loss:.4f} | Val Loss: {val_metrics['loss']:.4f} | "
                      f"MRR (DiffOnly): {val_metrics['MRR']:.4f} | LR: {current_lr:.6f}")

            if val_metrics['MRR'] > best_mrr:
                best_mrr = val_metrics['MRR']
                best_model_wts = copy.deepcopy(self.model.state_dict())
            
            early_stopper(val_metrics['loss'])
            if early_stopper.early_stop:
                print(f"Early stopping triggered at epoch {epoch}")
                break
        
        self.model.load_state_dict(best_model_wts)
        if save_path:
            torch.save(self.model.state_dict(), save_path)
            print(f"Best model saved with Diff-Gene MRR: {best_mrr:.4f}")
        return self.history, best_mrr

def calculate_pos_weight(dataset):
    all_labels = []
    for data in dataset:
        all_labels.extend(data.y.cpu().numpy())
    all_labels = np.array(all_labels)
    num_pos = np.sum(all_labels)
    num_neg = len(all_labels) - num_pos
    if num_pos == 0: return 1.0
    return float(num_neg / num_pos)