import numpy as np
import pandas as pd
from sklearn.cross_decomposition import PLSRegression
from tqdm import tqdm
from src.data_builder import _calculate_vip

def compute_global_vips(fc_matrix):
    """
    计算全局特异性特征 VIP (基于 PLS-DA)
    """
    X = fc_matrix.values
    genes = fc_matrix.columns.tolist()
    drugs = fc_matrix.index.tolist()
    
    vip_dict = {}
    n_comp = min(2, len(drugs) - 1) if len(drugs) > 1 else 1
    
    for i, target_drug in enumerate(tqdm(drugs, desc="Calculating VIP")):
        y = np.zeros(len(drugs))
        y[i] = 1
        try:
            pls = PLSRegression(n_components=n_comp, scale=False)
            pls.fit(X, y)
            vips = _calculate_vip(pls, X)
            vip_dict[target_drug] = {genes[k]: float(vips[k]) for k in range(len(genes))}
        except Exception:
            vip_dict[target_drug] = {g: 0.0 for g in genes}
            
    return vip_dict

def compute_acs_matrix(fc_matrix, p_matrix, active_drugs, inactive_drugs):
    """
    计算活性一致性得分矩阵 (Activity Consistency Score, ACS)
    融合非线性抑制、显著性加权与 Cohen's d 的高阶算法。
    """
    ACS_TAU_FC = 1.0
    ACS_TAU_P = 2.0
    ACS_ACTIVITY_THRESHOLD = 0.2
    ACS_EPS = 1e-4

    # 1. 计算 signed perturbation (x_cg)
    x_matrix = np.tanh(fc_matrix / ACS_TAU_FC) * np.clip(p_matrix / ACS_TAU_P, 0, 1)
    
    valid_active = [d for d in active_drugs if d in x_matrix.index]
    valid_inactive = [d for d in inactive_drugs if d in x_matrix.index]
    
    if not valid_active or not valid_inactive:
        return pd.DataFrame(0.0, index=fc_matrix.index, columns=fc_matrix.columns), 0, len(valid_active), len(valid_inactive)
        
    x_active = x_matrix.loc[valid_active]
    x_inactive = x_matrix.loc[valid_inactive]
    
    # 2. 计算均值差 Delta_g
    delta_g = x_active.mean(axis=0) - x_inactive.mean(axis=0)
    
    # 3. 统计方向一致性比例 Pi_g
    pi_active = pd.Series(0.0, index=x_matrix.columns)
    pi_inactive = pd.Series(0.0, index=x_matrix.columns)
    
    mask_pos = delta_g >= 0
    if mask_pos.any():
        pos_genes = delta_g[mask_pos].index
        pi_active[pos_genes] = (x_active[pos_genes] > ACS_ACTIVITY_THRESHOLD).mean(axis=0)
        pi_inactive[pos_genes] = (x_inactive[pos_genes] > ACS_ACTIVITY_THRESHOLD).mean(axis=0)
        
    mask_neg = delta_g < 0
    if mask_neg.any():
        neg_genes = delta_g[mask_neg].index
        pi_active[neg_genes] = (x_active[neg_genes] < -ACS_ACTIVITY_THRESHOLD).mean(axis=0)
        pi_inactive[neg_genes] = (x_inactive[neg_genes] < -ACS_ACTIVITY_THRESHOLD).mean(axis=0)
        
    # 4. 计算对数优势比 C_g 与 全局 ACS
    C_g = np.log((pi_active + ACS_EPS) / (pi_inactive + ACS_EPS))
    acs_global = np.abs(delta_g) * np.clip(C_g, 0, None)
    
    # 5. 化合物-蛋白层个体化对齐 (Alignment_cg)
    sign_delta = np.sign(delta_g)
    alignment_matrix = np.clip(x_matrix * sign_delta, 0, None)
    
    # 6. 计算最终化合物级别 ACS_cg
    acs_matrix = alignment_matrix * acs_global
    n_nonzero = int((acs_global > 0).sum())
    
    return acs_matrix, n_nonzero, len(valid_active), len(valid_inactive)