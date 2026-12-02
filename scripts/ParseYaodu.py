import json
import csv
import os

# --- 配置区域 ---
INPUT_FILE = '新建 Text Document.txt'            # 输入文件名
OUTPUT_FILE = '药物抓取结果_分列版.csv'  # 输出文件名

def parse_mixed_json_content(content):
    """
    智能解析器：提取文件中的所有 JSON 对象
    """
    decoder = json.JSONDecoder()
    pos = 0
    json_objects = []
    
    print(f"🔍 正在分析文件内容 (长度: {len(content)})...")
    
    while pos < len(content):
        start_index = content.find('{', pos)
        if start_index == -1:
            break
        try:
            obj, end_index = decoder.raw_decode(content[start_index:])
            json_objects.append(obj)
            pos = start_index + end_index
        except json.JSONDecodeError:
            pos = start_index + 1
            continue
    return json_objects

def extract_drug_info():
    if not os.path.exists(INPUT_FILE):
        print(f"❌ 错误：找不到文件 '{INPUT_FILE}'")
        return

    with open(INPUT_FILE, 'r', encoding='utf-8') as f:
        content = f.read()

    data_list = parse_mixed_json_content(content)
    
    all_records = []
    for data_json in data_list:
        records = []
        # 兼容不同的 JSON 层级
        if isinstance(data_json, dict):
            if 'data' in data_json and isinstance(data_json['data'], dict):
                records = data_json['data'].get('records', [])
            elif 'records' in data_json:
                records = data_json['records']
        if records:
            all_records.extend(records)

    if not all_records:
        print("❌ 未找到药物记录")
        return

    print(f"✅ 提取到 {len(all_records)} 条数据，正在处理...")

    parsed_rows = []
    for item in all_records:
        # 1. 基础名称
        cn_name = item.get('cnName', '')
        en_name = item.get('enName', '')
        
        # 2. 批准日期 (优先取 firstApprovalDate)
        # [cite_start]数据源中 firstApprovalDate 通常即为最早日期 [cite: 1, 12]
        approval_date = item.get('firstApprovalDate')
        if not approval_date:
            approval_date = item.get('highestDate', '')

        # 3. 作用机制 (MOA) - 分开提取
        # [cite_start]提取 moa 列表下的 cnName [cite: 2]
        moa_list = item.get('moa', [])
        moa_names = [m.get('cnName', '') for m in moa_list if m and m.get('cnName')]
        moa_str = "; ".join(moa_names)

        # 4. 靶点 (Target) - 分开提取
        # [cite_start]提取 targetVo 列表下的 enShortName (如 CDK4) [cite: 2]
        target_list = item.get('targetVo', [])
        target_names = []
        for t in target_list:
            if not t: continue
            # 优先用英文缩写(enShortName)，如果没有则用中文名(cnName)兜底
            name = t.get('enShortName')
            if not name:
                name = t.get('cnName')
            if name:
                target_names.append(name)
        target_str = ";".join(target_names)

        # 5. 全球适应症
        indications = item.get('activeIndication', [])
        indication_names = [i.get('cnName', '') for i in indications if i and i.get('cnName')]
        indication_str = "; ".join(indication_names)

        # 6. 别名
        cn_aliases = item.get('cnAliasName', []) or []
        en_aliases = item.get('enAliasName', []) or []
        all_aliases = (cn_aliases if isinstance(cn_aliases, list) else []) + \
                      (en_aliases if isinstance(en_aliases, list) else [])
        alias_str = "; ".join([str(a) for a in all_aliases if a])

        parsed_rows.append([
            cn_name, 
            en_name, 
            approval_date, 
            moa_str,      # 新增独立列：作用机制
            target_str,   # 新增独立列：靶点
            indication_str, 
            alias_str
        ])

    # 写入 CSV
    file_exists = os.path.isfile(OUTPUT_FILE)
    try:
        with open(OUTPUT_FILE, 'a', newline='', encoding='utf-8-sig') as f:
            writer = csv.writer(f)
            if not file_exists:
                # 更新表头，将机制和靶点分开
                header = ['中文名称', '英文名称', '首次批准日期', '作用机制', '靶点', '全球适应症', '药物别名']
                writer.writerow(header)
            writer.writerows(parsed_rows)
        print(f"🎉 处理完成！结果已保存至: {OUTPUT_FILE}")
        
    except PermissionError:
        print(f"❌ 错误：无法写入 '{OUTPUT_FILE}'，请先关闭 Excel。")

if __name__ == '__main__':
    extract_drug_info()