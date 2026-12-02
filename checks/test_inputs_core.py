import unittest
import tempfile
from pathlib import Path
import networkx as nx
import pandas as pd
from tidpc.core import AnalysisError, analyze_compound
from tidpc.resources import Resources
from tidpc.inputs import parse_table, normalize_upload, ColumnMapping
from tidpc.baseline import compare_table

class CoreChecks(unittest.TestCase):
    def test_mapping_and_probability_validation(self):
        with tempfile.TemporaryDirectory() as folder:
            path=Path(folder)/'input.csv'
            path.write_text('gene,fc,p,fdr\nA,1,0.001,0.01\nB,2,0.002,0.02\n')
            raw,_=parse_table(path)
            normalized=normalize_upload(raw,ColumnMapping('gene','fc','p','fdr'))
            self.assertAlmostEqual(normalized.log10_p.iloc[0],3.)
            raw.loc[0,'p']=0
            with self.assertRaises(AnalysisError):
                normalize_upload(raw,ColumnMapping('gene','fc','p','fdr'))

    def test_single_core_deterministic_and_labels_do_not_leak(self):
        graph=nx.Graph()
        graph.add_edge('A','B',score=.01,distance=100,relation='protein_protein')
        resources=Resources.from_graph(graph,{'disease':{'A':1}})
        frame=pd.DataFrame({'Gene Symbol':['A','B'],'log2_FC':[1.,2.],
                            'log10_p':[3.,4.],'log10_adjp':[2.,3.]})
        a=analyze_compound(frame,'disease',resources).candidates
        b=analyze_compound(frame,'disease',resources,known_targets=['B']).candidates
        pd.testing.assert_frame_equal(a.drop(columns='Is_True_Target'),b.drop(columns='Is_True_Target'))
        with self.assertRaises(AnalysisError):
            analyze_compound(frame,'missing',resources)

    def test_baseline_exact_rank_and_row_order(self):
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder)
            old=pd.DataFrame({'Drug_ID':['a','a'],'Gene':['A','B'],'TIDPC_Rank':[1.,2.]})
            old.to_csv(root/'old.csv',index=False)
            old.iloc[::-1].to_csv(root/'new.csv',index=False)
            self.assertTrue(compare_table(root/'new.csv',root/'old.csv',['Drug_ID','Gene'],root/'diff.csv')['passed'])
            old.loc[0,'TIDPC_Rank']+=1e-9
            old.to_csv(root/'new.csv',index=False)
            self.assertFalse(compare_table(root/'new.csv',root/'old.csv',['Drug_ID','Gene'],root/'diff.csv')['passed'])


    def test_adjusted_consensus_uses_fdr_not_raw_p(self):
        from tidpc.core import AnalysisConfig
        graph=nx.Graph()
        graph.add_edge('A','B',score=.01,distance=100,relation='protein_protein')
        graph.add_edge('B','C',score=.01,distance=100,relation='protein_protein')
        resources=Resources.from_graph(graph,{'disease':{'A':1,'C':.2}})
        frame=pd.DataFrame({'Gene Symbol':['A','B','C'],'log2_FC':[1.,2.,3.],
                            'log10_p':[10.,5.,4.],'log10_adjp':[2.,4.,3.]})
        result=analyze_compound(frame,'disease',resources,AnalysisConfig(thermal_basis='adjusted')).candidates.set_index('Gene')
        self.assertEqual(set(result.Thermal_Evidence_Basis),{'adjusted'})
        self.assertEqual(result.loc['A','TIDPC_P_Norm'],0.)
        self.assertEqual(result.loc['B','TIDPC_P_Norm'],1.)
        self.assertEqual(result.loc['C','TIDPC_P_Norm'],.5)
        pd.testing.assert_series_equal(result.TIDPC_Score,
            (result.TIDPC_P_Norm+result.TIDPC_DWPR_Norm)/2,check_names=False)

if __name__=='__main__': unittest.main()
