"""Regression checks for unified runner scoring; no analysis outputs overwritten."""
import sys
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
import run_unsupervised_discovery as runner
from src.tidpc.ranking import add_tidpc_consensus_rank_for_drug as score
from src.unsupervised_viz import _single_feature_specs

assert runner.add_tidpc_consensus_rank_for_drug is score
assert runner.build_parser().parse_args([]).thermal_basis == 'adjusted'
assert runner.build_parser().parse_args(['--thermal_basis','raw']).thermal_basis == 'raw'
count=0
for source in ['Public_PISA_lysate','Public_PISA_cell']:
    raw=pd.read_csv(ROOT/f'results/unsupervised_analysis/Benchmark_{source}/Benchmark_Candidates_With_Consensus_Metrics.csv')
    expected=pd.read_csv(ROOT/f'results/benchmark_adjusted_p_20260920/All_Candidates_Rank_{source}.csv').set_index(['Drug_ID','Gene'])
    for drug,g in raw.groupby('Drug_ID'):
        new=runner.add_tidpc_consensus_rank_for_drug(g,mode='normalized_mean',thermal_basis='adjusted')
        e=expected.loc[list(zip(new.Drug_ID,new.Gene))]
        for col in ['P_Rank','TIDPC_Rank','TIDPC_Score','TIDPC_Rank_Change_From_P']:
            np.testing.assert_allclose(new[col],e[col],atol=1e-12,rtol=0)
        legacy=score(g,mode='normalized_mean',thermal_basis='raw')
        np.testing.assert_allclose(legacy.TIDPC_Score,g.TIDPC_Score,atol=1e-12,rtol=0)
        assert [s for s in _single_feature_specs(new,'test') if s[0]=='P_Rank'][0][1]=='log10_adjp'
        count+=1
# Exercise the single-compound graph-to-score path with discordant thermal columns.
x=np.array([[1,0,9,1,0,0,.8,.1,.3],[1,0,5,1,0,0,.4,.7,.6],[1,0,2,1,0,0,.1,.2,.1]])
lookup={gene:{'log10_adjp':value,'has_original_log10_adjp':True} for gene,value in zip(['A','B','C'],[3,3,1])}
result=runner.rank_candidates_from_graph(SimpleNamespace(x=x,node_names=['A','B','C']),'test','test','test',['A'],lookup).set_index('Gene')
assert result.loc['A','P_Rank']==result.loc['B','P_Rank']==1
assert result.loc['A','DWPR_Rank']==1 and result.loc['B','Degree_Rank']==1
assert result.loc['B','HitPPI_Rank']==1
assert set(result.Thermal_Evidence_Basis)=={'adjusted'}
print(f'PASS: {count} public compounds reproduce adjusted-P ranks/scores and legacy raw scores; single-compound path and benchmark score selection verified.')
