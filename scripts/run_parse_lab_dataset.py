import pandas as pd
import os

def process_protein_data(input_file):
    # 1. 读取文件
    # 根据你提供的示例，列之间看起来是制表符或多个空格，通常此类文件为 .csv 或 .txt(tsv)
    # 这里假设是 csv，如果是 tab 分隔符，请将 sep=',' 改为 sep='\t'
    try:
        df = pd.read_csv(input_file, sep=None, engine='python', encoding='utf-8-sig')
    except Exception as e:
        print(f"读取文件失败: {e}")
        return

    # 2. 识别所有的化合物名称
    # 规律：化合物名称出现在 "log2_FC_" 之后
    compound_prefix = "log2_FC_"
    compounds = [col.replace(compound_prefix, "") for col in df.columns if col.startswith(compound_prefix)]
    
    print(f"检测到以下化合物: {compounds}")

    # 3. 设置输出目录
    output_dir = os.path.join("data", "processed", "test")
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)
        print(f"创建目录: {output_dir}")

    # 4. 循环处理每个化合物
    for comp in compounds:
        # 定义该化合物对应的原始列名
        cols_map = {
            f"log2_FC_{comp}": "log2_FC",
            f"log10_p_{comp}": "log10_p",
            f"Significant_{comp}": "significant",
            f"mean_{comp}": "mean_abundance",
            f"mean_percent_{comp}": "mean_abundance_percent",
            f"log10_adjp_{comp}": "log10_adjp"
        }

        # 检查基础列是否存在
        base_cols = ["# PSMs", "Gene Symbol"]
        
        # 提取数据
        try:
            # 选取基础列 + 当前化合物相关的列
            available_comp_cols = [c for c in cols_map.keys() if c in df.columns]
            current_df = df[base_cols + available_comp_cols].copy()
            
            # 重命名列
            current_df = current_df.rename(columns=cols_map)
            
            # 按照要求的顺序排列列（如果某些列不存在则跳过）
            target_order = ["# PSMs", "Gene Symbol", "log2_FC", "log10_p", "significant", "mean_abundance", "mean_abundance_percent", "log10_adjp"]
            existing_order = [c for c in target_order if c in current_df.columns]
            current_df = current_df[existing_order]

            # 5. 保存文件
            # 文件名处理：去除可能的特殊字符
            safe_comp_name = comp.replace("/", "_")
            output_path = os.path.join(output_dir, f"{safe_comp_name}.csv")
            
            current_df.to_csv(output_path, index=False, encoding='utf-8-sig')
            print(f"成功导出: {output_path}")
            
        except KeyError as e:
            print(f"处理化合物 {comp} 时缺少列: {e}")

if __name__ == "__main__":
    # 在这里输入你的原始文件名
    input_filename = "C:/work/thermoproteomics/results/OurLab/G10/bayes_results.csv" 
    
    if os.path.exists(input_filename):
        process_protein_data(input_filename)
    else:
        print(f"找不到输入文件: {input_filename}")