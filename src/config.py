import os
import torch
from pathlib import Path

class Config:
    # -----------------------------------------------------------
    # 1. 路径配置
    # -----------------------------------------------------------
    PROJECT_ROOT = Path(__file__).parent.parent
    
    RAW_DATA_DIR = PROJECT_ROOT / "datasets"
    KG_PATH = RAW_DATA_DIR / "kg.csv"
    
    SOURCE_RESULTS_DIR = PROJECT_ROOT / "scripts" / "results"
    SUMMARY_PATH = SOURCE_RESULTS_DIR / "compounds_summary.csv"
    
    PROCESSED_DATA_DIR = PROJECT_ROOT / "data" / "processed"
    PROCESSED_FILE = PROCESSED_DATA_DIR / "drug_graphs_allDEGs_0.pt"
    
    RESULTS_DIR = PROJECT_ROOT / "results"
    CHECKPOINT_DIR = RESULTS_DIR / "checkpoints"
    LOG_DIR = RESULTS_DIR / "logs"

    # -----------------------------------------------------------
    # 2. 数据与特征参数 (Updated)
    # -----------------------------------------------------------
    # === 修改点：特征维度扩展至 14 (包含上下调双通道与VIP) ===
    NODE_IN_DIM = 14
    
    EDGE_IN_DIM = 1
    GLOBAL_IN_DIM = 2
    
    # -----------------------------------------------------------
    # 3. 模型超参数
    # -----------------------------------------------------------
    HIDDEN_DIM = 8
    NUM_HEADS = 4
    DROPOUT = 0.5 
    
    # -----------------------------------------------------------
    # 4. 训练超参数
    # -----------------------------------------------------------
    SEED = 42
    EPOCHS = 100
    BATCH_SIZE = 4
    LEARNING_RATE = 0.001
    WEIGHT_DECAY = 1e-3
    
    # -----------------------------------------------------------
    # 5. 系统设置
    # -----------------------------------------------------------
    DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
    NUM_WORKERS = 0 

    @staticmethod
    def init_directories():
        for p in [Config.PROCESSED_DATA_DIR, Config.CHECKPOINT_DIR, Config.LOG_DIR]:
            os.makedirs(p, exist_ok=True)
            print(f"[Config] Verified directory: {p}")