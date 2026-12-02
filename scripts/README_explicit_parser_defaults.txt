Benchmark 计算/绘图分离版 v1.1：显式 parser.add_argument 参数
============================================================

文件
----
1. run_benchmark_compute_only_v1_1.py
2. plot_benchmark_from_saved_data_v1_1.py

主要变化
--------
- 不再使用：
    python wrapper.py --runner xxx.py -- --output_dir ...
- 计算脚本已显式列出 benchmark runner 的主要 parser.add_argument 参数。
- 可以直接在 build_parser() 中修改 default=...，随后直接运行脚本。
- 绘图脚本为每一类图提供独立 True/False 开关，也可直接修改默认值。
- 仍保留命令行覆盖默认值的能力。

计算
----
直接使用代码中默认参数：

    python scripts/run_benchmark_compute_only_v1_1.py

命令行临时覆盖：

    python scripts/run_benchmark_compute_only_v1_1.py ^
      --output_dir results\unsupervised_analysis ^
      --tidpc_consensus_mode normalized_mean ^
      --max_workers 8 ^
      --skip_random_disease_control

重要：计算脚本中 batch_plot_mode 默认是 all，但这里只控制为所有化合物保存
网络图和散点图 payload；不会实际生成 PNG/PDF/SVG。

绘图
----
使用代码中默认参数绘制全部图：

    python scripts/plot_benchmark_from_saved_data_v1_1.py

仅关闭部分图：

    python scripts/plot_benchmark_from_saved_data_v1_1.py ^
      --no-plot-source-qc ^
      --no-plot-network-qc ^
      --no-plot-random-control

仅画 Olaparib：

    python scripts/plot_benchmark_from_saved_data_v1_1.py ^
      --compound Olaparib

兼容旧 sections 写法：

    python scripts/plot_benchmark_from_saved_data_v1_1.py ^
      --sections benchmark,candidate-counts

修改代码默认值
--------------
计算脚本：搜索“Input/output paths”“Scope and engagement rules”或
“Graph, ranking and compute settings”，直接修改 parser.add_argument 中的 default。

绘图脚本：搜索“Plot switches”，修改对应 parser.set_defaults，例如：

    parser.set_defaults(plot_source_qc=False)
    parser.set_defaults(plot_network_qc=False)
