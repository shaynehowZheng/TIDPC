import os
import glob
import re
import pandas as pd
import numpy as np


def find_abundance_columns(df: pd.DataFrame, drug: str) -> list[str]:
    """
    精确识别某个化合物对应的重复丰度列。

    例如 drug='ORI-BnBr-1' 时，只匹配：
        ORI-BnBr-1_1, ORI-BnBr-1_2, ORI-BnBr-1_3, ORI-BnBr-1_4

    不会误匹配：
        logFC_ORI-BnBr-1, p_ORI-BnBr-1, adj_logp_ORI-BnBr-1 等统计列。
    """
    pattern = re.compile(rf"^{re.escape(drug)}_\d+$")
    return [col for col in df.columns if pattern.match(str(col))]


def process_lab_data():
    # 路径配置
    data_dir = os.path.join("data", "raw", "lab", "南科大第2-3批_差异分析结果和活性信息")
    out_inference_dir = os.path.join("data", "processed", "test")
    out_summary_dir = os.path.join("data", "processed")

    # 确保输出目录存在
    os.makedirs(out_inference_dir, exist_ok=True)
    os.makedirs(out_summary_dir, exist_ok=True)

    # 扫描目录下所有的结果文件
    all_files = glob.glob(os.path.join(data_dir, "results_*.xlsx"))

    if not all_files:
        print(f"[Error] 未在 {data_dir} 找到任何 results_*.xlsx 文件！")
        return

    summary_records = []

    for file in all_files:
        print(f"\n正在解析文件: {os.path.basename(file)}...")
        df = pd.read_excel(file)

        # 自动识别列名中包含的化合物名称：以 logFC_ 前缀为准
        fc_cols = [col for col in df.columns if str(col).startswith("logFC_")]
        drugs = [str(col).replace("logFC_", "", 1) for col in fc_cols]

        if not drugs:
            print("  [Warning] 未识别到任何 logFC_ 开头的化合物列，已跳过该文件。")
            continue

        for drug in drugs:
            # 锁定该化合物对应的列
            col_gene = "gene"
            col_logfc = f"logFC_{drug}"
            col_logp = f"logp_{drug}"
            col_adj_logp = f"adj_logp_{drug}"

            # 找到该化合物的重复丰度列，例如 ORI-BnBr-1_1 到 ORI-BnBr-1_4
            abundance_cols = find_abundance_columns(df, drug)

            # 校验必需的列是否存在
            required_cols = [col_gene, col_logfc, col_logp, col_adj_logp]
            missing_cols = [c for c in required_cols if c not in df.columns]
            if missing_cols:
                print(f"  [Warning] {drug} 缺少必需列 {missing_cols}，已跳过。")
                continue

            if not abundance_cols:
                print(f"  [Warning] {drug} 未找到丰度重复列，mean 和 mean_percent 将输出为空。")

            # 提取所需列：gene + 统计列 + 丰度列
            use_cols = [col_gene, col_logfc, col_logp, col_adj_logp] + abundance_cols
            sub_df = df[use_cols].copy()
            sub_df = sub_df.dropna(subset=[col_gene])

            # 转化为安全的数值格式，防止 Excel 中的文本干扰
            numeric_cols = [col_logfc, col_logp, col_adj_logp] + abundance_cols
            for col in numeric_cols:
                sub_df[col] = pd.to_numeric(sub_df[col], errors="coerce")

            # 计算 mean：该基因在当前化合物所有重复丰度列中的平均丰度
            # 例如 ORI-BnBr-1 的 mean = mean(ORI-BnBr-1_1, ..., ORI-BnBr-1_4)
            if abundance_cols:
                sub_df["mean_abundance"] = sub_df[abundance_cols].mean(axis=1, skipna=True)

                # 计算 mean_percent：该基因 mean 占当前化合物所有基因 mean 总和的比例
                total_mean_abundance = sub_df["mean_abundance"].sum(skipna=True)
                if pd.notna(total_mean_abundance) and total_mean_abundance != 0:
                    sub_df["mean_abundance_percent"] = sub_df["mean_abundance"] / total_mean_abundance
                else:
                    sub_df["mean_abundance_percent"] = np.nan
            else:
                sub_df["mean_abundance"] = np.nan
                sub_df["mean_abundance_percent"] = np.nan

            # 输出格式要求：PSMs 和 significant 当前没有对应信息，留空
            sub_df["# PSMs"] = ""
            sub_df["significant"] = ""

            # 重命名列以匹配目标格式
            sub_df = sub_df.rename(
                columns={
                    col_gene: "Gene Symbol",
                    col_logfc: "log2_FC",
                    col_logp: "log10_p",
                    col_adj_logp: "log10_adjp",
                }
            )

            # 整理最终列的输出顺序
            final_df = sub_df[
                [
                    "# PSMs",
                    "Gene Symbol",
                    "log2_FC",
                    "log10_p",
                    "significant",
                    "mean_abundance",
                    "mean_abundance_percent",
                    "log10_adjp",
                ]
            ]

            # summary 中仍然保留一个候选数量统计。
            # 这里沿用原脚本的统计口径：log10_p > -log10(0.01)，且 |log2FC| > log2(1)。
            # 注意：由于 log2(1)=0，该条件等价于 |log2FC| > 0。
            is_significant_for_count = final_df["log10_p"].fillna(0.0) > -np.log10(0.01)
            fc_threshold = np.log2(1)
            num_degs = int(
                np.sum(
                    (is_significant_for_count)
                    & (final_df["log2_FC"].fillna(0.0).abs() > fc_threshold)
                )
            )

            # 存储单化合物 CSV 推断文件
            save_path = os.path.join(out_inference_dir, f"{drug}.csv")
            final_df.to_csv(save_path, index=False)
            print(
                f"  -> [Success] 生成: {drug}.csv "
                f"(丰度列: {len(abundance_cols)} 个; 候选数: {num_degs} 个)"
            )

            # 动态添加到 Summary 记录列表中
            summary_records.append(
                {
                    "Compound Name": drug,
                    "Targets": "",          # 预留空位由人工填入
                    "Indications": "",      # 预留空位由人工填入
                    "Source": "Lab",
                    "Incubation status": "lysate",
                    "Filter Candidates（Number of DEGs）": num_degs,
                }
            )

    # 汇总完毕，生成并保存全局统计表格
    if summary_records:
        summary_df = pd.DataFrame(summary_records)
        summary_path = os.path.join(out_summary_dir, "compounds_summary_infer.csv")
        summary_df.to_csv(summary_path, index=False)
        print(f"\n{'=' * 50}")
        print(f"[Finished] 总计 {len(summary_records)} 个化合物的组学数据转换完毕。")
        print(f"[Finished] 全局化合物统计表格已生成至: {summary_path}")
        print(f"{'=' * 50}")


if __name__ == "__main__":
    process_lab_data()
