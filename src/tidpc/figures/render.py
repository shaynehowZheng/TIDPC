"""保留原始面板函数生成论文图，不生成补充工作簿。"""

from pathlib import Path
import pandas as pd

def render(analysis, output):
    from . import figure2 as f2, figure3 as f3
    output=Path(output)
    out2,out3=output/'figure2',output/'figure3'
    out2.mkdir(parents=True,exist_ok=True)
    out3.mkdir(parents=True,exist_ok=True)
    groups=[]
    for suffix in ['lysate','cell']:
        group=f2.load_group(Path(analysis)/f'Benchmark_Public_PISA_{suffix}')
        group['cand']=f2.recompute_ranks(group['cand'])
        group['auc_df']=f2.per_compound_auc(group['cand'])
        group['tests']=f2.paired_tests(group['auc_df'])
        group['rank_pct']=f2.compound_rank_percentiles(group['cand'])
        group['rank_tests']=f2.paired_rank_tests(group['rank_pct'])
        group['topk']=f2.topk_recovery(group['cand'],f2.TOPK_VALUES)
        group['topk_ci']=f2.bootstrap_topk_ci(group['cand'],f2.TOPK_VALUES,n_boot=f2.N_BOOT)
        # 生成机器可读的绘图输入，不生成补充工作簿。
        for key in ['auc_df','tests','rank_pct','rank_tests','topk','topk_ci']:
            group[key].to_csv(out2/f'{suffix}_{key}.csv',index=False)
        groups.append(group)
    head=f2.build_head_to_head_analysis(f2.load_head_to_head(Path(analysis)/'CellPainting_AUC_Comparison'),groups[1]['cand'])
    f2.make_main_figure(groups,head,out2)
    f2.make_supp_heatmap(groups,out2)
    f3.set_theme()
    ablation=pd.concat([f3.compute_ablation_metrics(Path(analysis)/f'Benchmark_Public_PISA_{suffix}'/'Benchmark_Candidates_With_Consensus_Metrics.csv',label)
                        for suffix,label in [('lysate','Lysate'),('cell','Cell')]],ignore_index=True)
    _,_,random_figure=f3.prepare_random_auc(Path(analysis)/'Random_Disease_Control_AUC_ByTask.csv')
    stats=f3.build_statistics(ablation,random_figure)
    f3.build_main_figure(ablation,random_figure,stats,out3)
    f3.build_supplementary_ablation(ablation,stats,out3)
    f3.build_supplementary_random(random_figure,stats,out3)
    ablation.to_csv(out3/'ablation_plot_data.csv',index=False)
    random_figure.to_csv(out3/'random_disease_plot_data.csv',index=False)
    stats.to_csv(out3/'statistics.csv',index=False)
