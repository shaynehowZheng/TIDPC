import pandas as pd
import numpy as np
import os

# 默认的根输出目录
BASE_OUTPUT_DIR = "scripts/results/"
example_file_path = 'C:/work/thermoproteomics/results/OurLab/20250910-JX_G19_TMT18_C127-128_F/bayes_results.csv'

# 默认阈值: p < 0.05, |FC| > 1.1
p_threshold = 0.05
fc_threshold = 1.1
def process_drug_genes(file_path: str, p_thresh: float = 0.05, fc_thresh: float = 1.1) -> dict:
    """
    从热蛋白质组学 (TTP) 结果文件中解析差异基因。

    根据设定的 p 值和折叠变化 (Fold Change) 阈值，筛选出每个药物处理的差异基因，
    并将结果保存在以药物名称命名的子文件夹中。

    Args:
        file_path: 包含热蛋白质组学贝叶斯结果的 CSV 文件路径。
        p_thresh: 显著性 P 值的阈值 (例如 0.05)。
        fc_thresh: 折叠变化的阈值 (例如 1.1，表示 |FC| > 1.1)。

    Returns:
        一个字典，键为药物名称，值为对应差异基因的数量。
    """
    print("--- 启动差异基因解析脚本 ---")

    # --- 阈值计算 ---
    log10_p_thresh = -np.log10(p_thresh)
    log2_fc_thresh = np.log2(fc_thresh)
    
    print(f"P-value 阈值: p < {p_thresh} (即 log10_p > {log10_p_thresh:.3f})")
    print(f"Fold-change 阈值: |FC| > {fc_thresh} (即 |log2_FC| > {log2_fc_thresh:.3f})")

    # --- 加载 CSV 数据 ---
    try:
        # 尝试使用默认编码 (utf-8) 读取
        df = pd.read_csv(file_path)
        print(f"成功加载数据文件: {file_path} (使用默认编码)")
    except UnicodeDecodeError:
        try:
            # 如果 utf-8 失败，尝试其他常见编码 (如 Windows/Latin-1 编码)
            df = pd.read_csv(file_path, encoding='ISO-8859-1')
            print(f"成功加载数据文件: {file_path} (使用 ISO-8859-1 编码)")
        except FileNotFoundError:
            print(f"错误: 文件未找到于 {file_path}。请检查路径。")
            return {}
        except Exception as e:
            print(f"错误: 无法读取文件 {file_path}，请检查文件格式或编码。错误详情: {e}")
            return {}
    except FileNotFoundError:
        print(f"错误: 文件未找到于 {file_path}。请检查路径。")
        return {}

    # --- 准备结果存储 ---
    results_summary = {}

    # 查找所有药物名称 (以 'Significant_' 开头的列)
    # 假设文件中至少有 3 种药物的数据 (虽然脚本会处理所有找到的药物)
    drug_names = [col.replace('log2_FC_', '') 
                  for col in df.columns if col.startswith('log2_FC_')]
    
    if not drug_names:
        print("警告: 未找到任何药物相关的列 ('Significant_*')。脚本结束。")
        return {}
        
    print(f"\n找到 {len(drug_names)} 种药物: {drug_names}")
    
    # 确保根输出目录存在
    os.makedirs(BASE_OUTPUT_DIR, exist_ok=True)
    print(f"确保根输出目录存在: {BASE_OUTPUT_DIR}")

    # --- 处理每种药物 ---
    for drug in drug_names:
        fc_col = f'log2_FC_{drug}'
        p_col = f'log10_p_{drug}'
        sig_col = f'Significant_{drug}'

        # 检查当前药物所需的列是否存在
        required_cols = ['Gene Symbol', fc_col, p_col, sig_col]
        if not all(col in df.columns for col in required_cols):
            print(f"警告: 药物 '{drug}' 缺少所需列 ({required_cols})。跳过。")
            continue

        # 1. 定义差异基因的筛选条件: 
        #    p < p_thresh (即 log10_p > log10_p_thresh) 
        #    AND |FC| > fc_thresh (即 |log2_FC| > log2_fc_thresh)
        condition = (
            (df[p_col] > log10_p_thresh) &
            (df[fc_col].abs() > log2_fc_thresh)
        )
        # condition = (df[sig_col] == True)
        # 2. 准备输出数据帧
        # 包含所有基因，并计算 'significant' 标记
        drug_data = df[['Gene Symbol', fc_col, p_col]].copy()
        # 确保 'Gene Symbol' 列的字母全部大写
        drug_data['Gene Symbol'] = drug_data['Gene Symbol'].str.upper()
        drug_data['significant'] = condition

        # 重命名列以提高输出 CSV 的清晰度
        drug_data.rename(columns={
            fc_col: 'log2_FC',
            p_col: 'log10_p'
        }, inplace=True)
        
        # 过滤掉 'Gene Symbol' 为空值的行
        drug_data.dropna(subset=['Gene Symbol'], inplace=True)
        # drug_data = drug_data[drug_data['significant']==True]
        # 3. 统计结果
        num_significant_genes = int(drug_data['significant'].sum())
        results_summary[drug] = num_significant_genes
        
        print(f"\n🧪 药物: {drug}")
        print(f"🎯 找到差异基因数量: {num_significant_genes}")

        # 4. 创建药物特有的输出目录
        drug_output_dir = os.path.join(BASE_OUTPUT_DIR, drug)
        os.makedirs(drug_output_dir, exist_ok=True)
        
        # 5. 保存结果文件
        output_file_name = f"{drug}_significant_genes.csv"
        output_path = os.path.join(drug_output_dir, output_file_name)
        
        # 只保存需要的列
        drug_data.to_csv(output_path, index=False)
        print(f"结果已保存至: {output_path}")

    print("\n脚本执行完成。")
    return results_summary

# --- 示例调用（您可以根据实际情况修改）---

if __name__ == '__main__':
    # 注意: 示例文件路径是根据您原始脚本中的路径修改，但可能需要根据您的本地环境调整。
    # 建议使用一个已知正确的路径和编码来测试。

    
    summary = process_drug_genes(
        file_path=example_file_path, 
        p_thresh=p_threshold, 
        fc_thresh=fc_threshold
    )
    
    print("\n--- 差异基因数量总结 ---")
    if summary:
        for drug, count in summary.items():
            print(f"💊 {drug}: {count} 个差异基因")
    else:
        print("未找到任何差异基因结果。")