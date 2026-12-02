"""Analytical checks for the new evidence configurations."""
import sys
import unittest
from pathlib import Path
import numpy as np
import pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.tidpc.ranking import incremental_evidence_scores
from src.kg_parquet import build_disease_protein_score_lookup

class EvidenceTests(unittest.TestCase):
    def fixture(self):
        return pd.DataFrame({'Drug_ID':['one']*3,'P_Val':[0.,1.,2.],
            'HitPPI_PageRank':[0.,2.,4.], 'DiseaseWeighted_PageRank':[3.,1.,2.],
            'Disease_Association_Score':[1.,0.,.25]})

    def test_known_scores_and_no_second_log(self):
        out = incremental_evidence_scores(self.fixture())
        np.testing.assert_allclose(out.Thermal_PPI_Score,[0,.5,1])
        np.testing.assert_allclose(out.Thermal_Disease_Score,[.5,.25,.625])
        np.testing.assert_allclose(out.TIDPC_Recomputed_Score,[.5,.25,.75])

    def test_no_associations_preserves_thermal_order(self):
        data = self.fixture()
        data['Disease_Association_Score'] = 0.
        out = incremental_evidence_scores(data)
        np.testing.assert_allclose(out.Thermal_Disease_Score,[.25,.5,.75])
        np.testing.assert_allclose(out.Direct_Disease_Normalized,.5)

    def test_label_independence(self):
        data = self.fixture()
        before = incremental_evidence_scores(data)
        data['Is_True_Target'] = [0,1,0]
        after = incremental_evidence_scores(data)
        pd.testing.assert_frame_equal(before,after.drop(columns='Is_True_Target'))

    def test_pool_mixing_and_missing_evidence_rejected(self):
        data = self.fixture()
        data.loc[0,'Drug_ID'] = 'another'
        with self.assertRaises(ValueError): incremental_evidence_scores(data)
        data = self.fixture()
        data.loc[0,'Disease_Association_Score'] = np.nan
        with self.assertRaises(ValueError): incremental_evidence_scores(data)

    def test_native_scores_aliases_and_duplicate_maximum(self):
        edges = pd.DataFrame({'relation':['disease_protein']*3,
            'x_name':['Disease A']*3,'y_name':['GENE1']*3,
            'x_aliases':[('Alias A',)]*3,'evidence_score':[.2,.7,0.],
            'score':[99.,99.,99.]})
        lookup = build_disease_protein_score_lookup(edges)
        self.assertEqual(lookup['alias a']['GENE1'],.7)
        self.assertEqual(lookup['disease a']['GENE1'],.7)

if __name__ == '__main__': unittest.main()
