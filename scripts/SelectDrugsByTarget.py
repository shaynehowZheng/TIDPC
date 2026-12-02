import pandas as pd
import os

# 1. 定义需要筛选的高丰度靶点列表
high_abundance_targets = {
    "HSP90AB1", "HSP90AA1", "XPO1", "GART", "TXNRD1", "AKR1B1", "MCM3", 
    "MCM5", "MCM6", "MCM2", "ATP2A2", "MCM4", "MCM7", "STAT3", "DNMT1", 
    "FDPS", "CLPP", "MAP2K1", "AR", "TYMP", "MAP2K2", "KDM1A", "PARP1", 
    "CDK2", "FNTA", "F2", "HDAC2", "HDAC1", "EPHA2", "EGFR", "PTK2", 
    "CDK6", "TYMS", "SRC", "AKT2", "SERPINC1", "MET", "CDK4", "CDA", 
    "AKT1", "PGR", "ALK", "DHFR", "CSNK1A1", "APP", "CRBN", "MTOR", 
    "HDAC3", "FNTB", "FGF2"
}

# 2. 文件路径配置
input_file = '药物抓取结果_分列版.csv'
output_file = '高丰度靶点药物筛选结果.csv'

def filter_drugs():
    if not os.path.exists(input_file):
        print(f"❌ 错误：找不到文件 '{input_file}'，请确保文件在当前目录下。")
        return

    print(f"📖 正在读取 {input_file} ...")
    
    try:
        # 读取 CSV，使用 utf-8-sig 编码以防中文乱码
        df = pd.read_csv(input_file, encoding='utf-8-sig')
        
        # 检查是否存在“靶点”列
        if '靶点' not in df.columns:
            print("❌ 错误：CSV 文件中未找到 '靶点' 列。请检查表头名称。")
            return

        # 3. 定义筛选逻辑
        def find_intersection(target_str):
            if pd.isna(target_str) or target_str == '':
                return ''
            
            # 处理分隔符，假设是分号分隔 (如 "CDK4;CDK6")
            # 这里同时处理中文分号，以防万一
            targets = [t.strip() for t in str(target_str).replace('；', ';').split(';')]
            
            # 计算交集
            intersection = set(targets) & high_abundance_targets
            
            if intersection:
                # 返回排序后的交集，用分号连接
                return ';'.join(sorted(list(intersection)))
            else:
                return ''

        # 4. 应用逻辑：创建新列“高丰度靶点”
        print("🔍 正在筛选靶点...")
        df['高丰度靶点'] = df['Targets'].apply(find_intersection)

        # 5. 过滤：只保留“高丰度靶点”不为空的行
        filtered_df = df[df['高丰度靶点'] != '']

        # 6. 保存结果
        if not filtered_df.empty:
            filtered_df.to_csv(output_file, index=False, encoding='utf-8-sig')
            print(f"✅ 成功！已筛选出 {len(filtered_df)} 条药物记录。")
            print(f"💾 结果已保存至: {output_file}")
            
            # 打印前几条预览
            print("\n📋 结果预览:")
            print(filtered_df[['英文名称', '靶点', '高丰度靶点']].head().to_string(index=False))
        else:
            print("⚠️ 未找到包含指定高丰度靶点的药物。")

    except Exception as e:
        print(f"❌ 发生错误: {e}")

if __name__ == '__main__':
    filter_drugs()