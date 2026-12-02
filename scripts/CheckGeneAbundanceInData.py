import pandas as pd
import glob
import os
import numpy as np
from typing import Dict, Any

# 1. 定义文件路径、基因列表和列名
directory_path = r'C:\work\thermoproteomics\data\OurLab'
GENE_COLUMN = 'Gene Symbol'
ABUNDANCE_PREFIX = 'Abundance: '

# PROTEIN_ANNOTATIONS: Dict[str, Dict[str, str]] = {
#    'ABL1', 'ACHE', 'ACVR1', 'ADH1A', 'ADH1B', 'ADH1C', 'ADRA1A', 'ADRA1B', 'ADRA1D', 'ADRA2A', 'ADRA2B', 'ADRA2C', 'ADRB1', 'ADRB2', 'ADRB3', 'AGTR1', 'AKR1B1', 'AKT1', 'AKT2', 'AKT3', 'ALK', 'ALPL', 'AOC3', 'APP', 'AR', 'ATP2A1', 'ATP2A2', 'ATP4A', 'AVPR1A', 'AVPR1B', 'AVPR2', 'AXL', 'BCL2', 'BCR', 'BRAF', 'BTK', 'CACNA1B', 'CACNA2D1', 'CACNA2D2', 'CALCRL', 'CDA', 'CDK2', 'CDK4', 'CDK6', 'CDK9', 'CHRM1', 'CHRM2', 'CHRM3', 'CHRM4', 'CHRM5', 'CHRNA1', 'CLCN2', 'CLPP', 'CNR1', 'CNR2', 'CRBN', 'CSF1R', 'CSNK1A1', 'CXCR4', 'CYP19A1', 'CYP51A1', 'CYSLTR1', 'DDR2', 'DHFR', 'DNMT1', 'DRD1', 'DRD2', 'EDNRA', 'EGFR', 'EPAS1', 'EPHA2', 'ERBB2', 'ERBB3', 'ERBB4', 'ESR1', 'ESR2', 'EZH1', 'EZH2', 'F10', 'F2', 'FDPS', 'FGF2', 'FGFR1', 'FGFR2', 'FGFR3', 'FGFR4', 'FLT1', 'FLT3', 'FLT4', 'FNTA', 'FNTB', 'FOLH1', 'FOLR1', 'FRK', 'FYN', 'GABRA1', 'GART', 'GHRH', 'GHSR', 'GIPR', 'GLP1R', 'GNRH1', 'GNRHR', 'GRIN1', 'GUCY1A1', 'GUCY1B1', 'HCK', 'HDAC1', 'HDAC10', 'HDAC2', 'HDAC3', 'HDAC6', 'HMGCR', 'HRH1', 'HSP90AA1', 'HSP90AB1', 'HTR1A', 'HTR1B', 'HTR2A', 'HTR3A', 'IFNG', 'IGF1R', 'IKZF1', 'IKZF3', 'IL12A', 'IL1B', 'IL2', 'IL6', 'INSR', 'IRAK1', 'ITK', 'JAK1', 'JAK2', 'KDM1A', 'KDR', 'KIT', 'KRAS', 'LCK', 'LYN', 'MAP2K1', 'MAP2K2', 'MAPK11', 'MCM2', 'MCM3', 'MCM4', 'MCM5', 'MCM6', 'MCM7', 'MEN1', 'MERTK', 'MET', 'MME', 'MPL', 'MRC1', 'MTNR1A', 'MTNR1B', 'MTOR', 'NFE2L2', 'NPR3', 'NR1H4', 'NR3C1', 'NR3C2', 'NTRK1', 'NTRK2', 'NTRK3', 'OPRD1', 'OPRK1', 'OPRM1', 'PARP1', 'PARP2', 'PARP3', 'PDE3A', 'PDGFRA', 'PDGFRB', 'PDK1', 'PGR', 'PIK3CA', 'PIK3CB', 'PIK3CD', 'PIK3CG', 'PIM1', 'PLG', 'PPARA', 'PPARG', 'PRKAB1', 'PTGS1', 'PTGS2', 'PTK2', 'RAF1', 'RARA', 'RARB', 'RARG', 'RET', 'ROS1', 'RXRA', 'RXRB', 'RXRG', 'S1PR1', 'S1PR3', 'S1PR4', 'S1PR5', 'SERPINC1', 'SLC5A2', 'SLC6A2', 'SLC6A3', 'SLC6A4', 'SMO', 'SRC', 'SSTR2', 'STAT3', 'STING1', 'SYK', 'TACR1', 'TACR3', 'TEK', 'TERT', 'TLR3', 'TNF', 'TOP1', 'TOP2A', 'TTR', 'TUBB1', 'TXNRD1', 'TYMP', 'TYMS', 'TYRO3', 'VDR', 'VEGFA', 'XPO1', 'YES1'
# }
PROTEIN_ANNOTATIONS: Dict[str, Dict[str, str]] = {
   'HRD1', 'BTRC', 'STUB1', 'MARCH8', 'SPOP'
}
# 3. 初始化结果存储
# gene_results: 存储每个基因组的最终结果，新增 max_abundance 和 max_file
gene_results: Dict[str, Dict[str, Any]] = {
    group: {
        'file_count': 0, 
        'total_file_abundance': 0.0, 
        'abundance_values': [], 
        'files': [], 
        'max_abundance': -np.inf, 
        'max_file': 'N/A'
    } 
    for group in PROTEIN_ANNOTATIONS
}

# 4. 获取路径下所有 .xlsx 文件
file_pattern = os.path.join(directory_path, '*.xlsx')
excel_files = glob.glob(file_pattern)

# 5. 遍历每个文件，进行基因匹配和丰度计算
print(f"开始在 {len(excel_files)} 个文件中检测基因组并计算丰度...")

for file_path in excel_files:
    file_name = os.path.basename(file_path)
    
    try:
        # 尝试读取所有数据，便于识别列名
        df_all = pd.read_excel(file_path, sheet_name=0)
        
        # 识别丰度列
        abundance_cols = [col for col in df_all.columns if col.startswith(ABUNDANCE_PREFIX)]
        
        if not abundance_cols:
            print(f"警告：文件 {file_name} 中未找到以 '{ABUNDANCE_PREFIX}' 开头的丰度列，跳过丰度计算。")
            cols_to_use = [GENE_COLUMN]
        else:
            cols_to_use = [GENE_COLUMN] + abundance_cols
        
        # 重新读取或使用子集，确保只处理所需的列
        df = df_all[cols_to_use].copy()
        
        # 清洗基因列：转换为大写字符串，并去除NaN（但需保留行索引）
        df[GENE_COLUMN] = df[GENE_COLUMN].astype(str).str.upper()
        df = df.dropna(subset=[GENE_COLUMN]) # 删除Gene Symbol为NaN的行
        
        # 对每个目标基因组进行检查和计算
        for gene_group_str in PROTEIN_ANNOTATIONS:
            # 拆分基因组：'SGLT2/SLC5A2' -> ['SGLT2', 'SLC5A2']
            target_names_upper = [name.strip().upper() for name in gene_group_str.split('/')]
            
            # 创建一个布尔掩码，找出所有匹配的行
            match_mask = pd.Series([False] * len(df), index=df.index)
            
            for target_name in target_names_upper:
                # 使用 .str.contains 且忽略大小写 (已转换为大写，所以是准确的包含)
                mask = df[GENE_COLUMN].str.contains(target_name, na=False)
                match_mask = match_mask | mask # 使用 "或" 逻辑合并所有匹配

            # 提取匹配的行数据
            matched_rows = df[match_mask].copy()

            if not matched_rows.empty:
                # --- 1. 基因组命中文件计数与记录 ---
                if file_name not in gene_results[gene_group_str]['files']:
                    gene_results[gene_group_str]['files'].append(file_name)
                    gene_results[gene_group_str]['file_count'] += 1
                
                # --- 2. 丰度计算与最大丰度记录 ---
                if abundance_cols:
                    # 将丰度数据转换为数值，非数值（如NaN）自动转为NaN
                    abundance_data = matched_rows[abundance_cols].apply(pd.to_numeric, errors='coerce')
                    
                    # 堆叠所有丰度值，并丢弃NaN
                    stacked_abundances = abundance_data.stack().dropna()
                    
                    if not stacked_abundances.empty:
                        # 计算当前文件所有匹配基因行、所有丰度列的平均值
                        file_mean_abundance = stacked_abundances.mean()
                        
                        # 记录所有有效的丰度值（用于计算总平均）
                        gene_results[gene_group_str]['abundance_values'].extend(stacked_abundances.tolist())
                        
                        # 记录当前文件的平均丰度（用于计算 Mean of File Means）
                        gene_results[gene_group_str]['total_file_abundance'] += file_mean_abundance
                        
                        # --- 新增功能 1: 记录最大丰度及其来源文件 ---
                        current_max_abundance = stacked_abundances.max()
                        if current_max_abundance > gene_results[gene_group_str]['max_abundance']:
                            gene_results[gene_group_str]['max_abundance'] = current_max_abundance
                            gene_results[gene_group_str]['max_file'] = file_name
                        

    except FileNotFoundError:
        print(f"错误：文件未找到 - {file_name}")
    except ValueError as e:
        print(f"警告：文件 {file_name} 读取错误 (可能格式问题或列缺失): {e}")
    except Exception as e:
        print(f"处理文件 {file_name} 时发生未知错误: {e}")

# 6. 格式化最终结果并生成表格
results_list = []
for group, data in gene_results.items():
    
    # 计算所有文件的总平均丰度
    all_files_mean = np.mean(data['abundance_values']) if data['abundance_values'] else np.nan
    
    # 计算每个文件的平均丰度（当前文件平均丰度的总和 / 命中文件数）
    mean_of_file_means = data['total_file_abundance'] / data['file_count'] if data['file_count'] > 0 and data['total_file_abundance'] > 0 else np.nan

    # 新增功能 2: 添加定位和功能信息
    
    results_list.append({
        '基因组名称 (Gene Group)': group,
        '出现在文件数量 (File Count)': data['file_count'],
        '最大丰度 (Max Abundance)': data['max_abundance'] if data['max_abundance'] != -np.inf else 'N/A',
        '最大丰度所在文件 (Max Abundance File)': data['max_file'],
        '每个文件平均丰度(Mean of File Means)': mean_of_file_means if not np.isnan(mean_of_file_means) else 'N/A',
        '所有文件总平均丰度(Overall Mean)': all_files_mean if not np.isnan(all_files_mean) else 'N/A',
        '具体文件列表 (Files Found In)': ', '.join(data['files']) if data['files'] else '未找到'
    })

results_df = pd.DataFrame(results_list)

# 7. 显示结果并保存为新的 Excel 文件
print("\n--- 基因组丰度统计汇总 ---")
# 打印结果，按文件数量降序排列
results_df_sorted = results_df.sort_values(by='出现在文件数量 (File Count)', ascending=False)
print(results_df_sorted.to_markdown(index=False))

# 可选：将结果保存到指定路径
output_file = os.path.join(directory_path, 'Gene_Group_Abundance_Summary.xlsx')
results_df.to_excel(output_file, index=False)
print(f"\n结果已保存至: {output_file}")