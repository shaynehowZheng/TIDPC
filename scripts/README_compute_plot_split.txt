Benchmark 计算/绘图分离版
========================

文件
----
1. run_benchmark_compute_only.py
   - 调用现有 benchmark runner
   - 完成排序、ROC AUC、Hit/MRR、热图矩阵、候选数等计算
   - 保存所有 aggregate 与 per-compound 画图输入
   - 不生成 PNG/PDF/SVG

2. plot_benchmark_from_saved_data.py
   - 从 <output_dir>/Plot_Data 读取数据
   - 调用当前项目的 src.unsupervised_viz，恢复已有绘图风格与功能

安装位置
--------
复制到项目 scripts 目录：

  scripts/run_benchmark_compute_only.py
  scripts/plot_benchmark_from_saved_data.py

计算（不画图）
--------------

  python scripts/run_benchmark_compute_only.py ^
    --runner scripts/run_unsupervised_discovery.py ^
    -- --output_dir results\unsupervised_analysis [其余原参数]

说明：wrapper 默认强制下游 --batch_plot_mode all，但相关函数只保存 payload，
因此会为所有化合物保存网络图/散点图所需数据而不真正绘图。

统一画图
--------

  python scripts/plot_benchmark_from_saved_data.py ^
    --output-dir results\unsupervised_analysis ^
    --sections all

仅画 aggregate benchmark：

  python scripts/plot_benchmark_from_saved_data.py ^
    --output-dir results\unsupervised_analysis ^
    --sections benchmark,candidate-counts

仅画某个化合物的网络与散点图：

  python scripts/plot_benchmark_from_saved_data.py ^
    --output-dir results\unsupervised_analysis ^
    --sections compound-network,compound-scatter ^
    --compound Olaparib

绘制每个化合物的 ROC：

  python scripts/plot_benchmark_from_saved_data.py ^
    --output-dir results\unsupervised_analysis ^
    --sections benchmark ^
    --plot-compound-rocs

主要数据输出
------------
<output_dir>/Plot_Data/Benchmark/All_Candidates_For_Benchmark_Plots.csv.gz
<output_dir>/Plot_Data/Per_Compound/<compound>/Network/
<output_dir>/Plot_Data/Per_Compound/<compound>/Scatter/
<output_dir>/Plot_Data/Source_QC/
<output_dir>/Plot_Data/Network_QC/
<output_dir>/Plot_Data/Random_Disease_Control/
<output_dir>/Plot_Data/Plot_Data_Manifest.csv

同时保留已有 benchmark 数据表，例如：
Benchmark_True_Target_Rank_Long.csv
Benchmark_Hit_MRR_Summary.csv
Benchmark_True_Target_RankPercentile_Heatmap_Matrix.csv
Benchmark_AUC_Summary.csv
Benchmark_ROC_Curve_Data.csv
Compound_ROC/Compound_ROC_AUC_Summary.csv
Compound_ROC/Compound_ROC_Curve_Data.csv.gz
