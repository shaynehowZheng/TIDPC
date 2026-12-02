"""Re-evaluate frozen benchmark pools using adjusted-P thermal evidence."""
import sys,json,hashlib,argparse
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from src.tidpc.ranking import add_tidpc_consensus_rank_for_drug
from src.tidpc.evaluation import export_benchmark

def digest(path):return hashlib.sha256(path.read_bytes()).hexdigest()

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--source',type=Path,default=ROOT/'results/unsupervised_analysis')
    parser.add_argument('--output',type=Path,default=ROOT/'results/benchmark_adjusted_p_20260920')
    args=parser.parse_args()
    args.output.mkdir(parents=True,exist_ok=False)
    comparisons=[];all_frames=[];hashes={};checks=[]
    for name in ['Public_PISA_lysate','Public_PISA_cell','InHouse_iTSA']:
        path=args.source/f'Benchmark_{name}/Benchmark_Candidates_With_Consensus_Metrics.csv'
        if not path.exists():continue
        hashes[str(path)]=digest(path)
        old=pd.read_csv(path);new_groups=[]
        assert not old.duplicated(['Drug_ID','Gene']).any()
        for drug,g in old.groupby('Drug_ID',sort=True):
            raw=add_tidpc_consensus_rank_for_drug(g,mode='normalized_mean',thermal_basis='raw')
            error=np.max(np.abs(raw.TIDPC_Score-g.TIDPC_Score))
            assert error<1e-12,(drug,error)
            new=add_tidpc_consensus_rank_for_drug(g,mode='normalized_mean',thermal_basis='adjusted')
            assert new[['Gene','Is_True_Target','HitPPI_PageRank','DiseaseWeighted_PageRank']].equals(g[['Gene','Is_True_Target','HitPPI_PageRank','DiseaseWeighted_PageRank']])
            checks.append(float(error));new_groups.append(new)
            y=g.Is_True_Target.astype(int)
            if y.nunique()!=2:continue
            for method,old_score,new_score in [('P_Rank',g.P_Val,new.log10_adjp),('TIDPC',g.TIDPC_Score,new.TIDPC_Score)]:
                before=roc_auc_score(y,old_score);after=roc_auc_score(y,new_score)
                comparisons.append(dict(Dataset=name,Drug_ID=drug,Compound=g.Compound.iloc[0],Method=method,
                    N_Candidates=len(g),N_Targets=int(y.sum()),Raw_P_AUROC=before,Adjusted_P_AUROC=after,
                    Delta_AUROC=after-before))
        frame=pd.concat(new_groups,ignore_index=True).sort_values(['Drug_ID','TIDPC_Rank','Gene'])
        export_benchmark(frame,args.output/f'Benchmark_{name}',name)
        frame.to_csv(args.output/f'All_Candidates_Rank_{name}.csv',index=False)
        all_frames.append(frame)
    pd.concat(all_frames).to_csv(args.output/'All_Candidates_Rank_All_Sources.csv',index=False)
    comp=pd.DataFrame(comparisons);comp.to_csv(args.output/'AUROC_comparison_per_compound.csv',index=False)
    summary=[]
    for (dataset,method),g in comp.groupby(['Dataset','Method'],sort=False):
        delta=np.round(g.Delta_AUROC.to_numpy(),12)
        summary.append(dict(Dataset=dataset,Method=method,N=len(g),
            Old_median=g.Raw_P_AUROC.median(),New_median=g.Adjusted_P_AUROC.median(),
            Old_mean=g.Raw_P_AUROC.mean(),New_mean=g.Adjusted_P_AUROC.mean(),
            Mean_delta=g.Delta_AUROC.mean(),Median_paired_delta=g.Delta_AUROC.median(),
            Improved=int((delta>0).sum()),Unchanged=int((delta==0).sum()),Worsened=int((delta<0).sum()),
            Min_delta=g.Delta_AUROC.min(),Max_delta=g.Delta_AUROC.max()))
    result=pd.DataFrame(summary);result.to_csv(args.output/'AUROC_comparison_summary.csv',index=False)
    assert all(digest(Path(path))==h for path,h in hashes.items())
    manifest=dict(scope='Frozen-pool benchmark reranking and evaluation; no graph rerun or random controls',
        thermal_basis='adjusted',P_Rank='descending log10_adjp, competition ties',
        fusion='0.5 minmax(log10_adjp) + 0.5 minmax(DiseaseWeighted_PageRank)',
        evaluation='compound-level AUROC with half credit for tied scores',
        raw_P_Val_preserved=True,input_hashes=hashes,max_raw_tidpc_reproduction_error=max(checks),
        original_files_unchanged=True)
    (args.output/'verification.json').write_text(json.dumps(manifest,indent=2),encoding='utf-8')
    (args.output/'README.md').write_text('''# Adjusted-P benchmark rerun

The original candidate pools, target labels and exported network components are frozen. P_Rank and the TIDPC thermal component now use log10_adjp (−log10 adjusted P). P_Val remains the original raw-P transform for provenance. No adjusted P values are recalculated within candidate pools. All compound ranks and TIDPC scores are recomputed, followed by benchmark export. Original unsupervised_analysis files are unchanged.

AUROC_comparison_summary.csv and AUROC_comparison_per_compound.csv compare against the original raw-P benchmark. The current Fig2 standalone adjusted-P baseline already uses log10_adjp, so its AUROC is unchanged relative to this rerun; its TIDPC still uses raw P and corresponds to the old TIDPC column here. Published figures, supplementary tables, random-disease controls and the web platform are not regenerated by this script.
''',encoding='utf-8')
    print(result.to_string(index=False))

if __name__=='__main__':main()
