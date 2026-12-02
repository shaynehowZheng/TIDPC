import json
import tempfile
from pathlib import Path
import unittest
import networkx as nx
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from tidpc.kg import load_kg_from_parquet, build_disease_protein_score_lookup
from tidpc.resources_legacy import prepare_weighted_kg_edges
from tidpc.resources import load_resources, Resources
from tidpc.graph import build_compact_kg
from tidpc.core import analyze_compound

class StreamingResourceTests(unittest.TestCase):
    def test_legacy_equivalence_alias_collisions_weights_and_filtered_scope(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            nodes=[
                ('d1','DIS',{'name':'Disease','exact_synonyms':['collision','unique']}),
                ('d2','DIS',{'name':'Other','exact_synonyms':['collision','Disease']}),
                ('g1','GEN',{'symbol':'A'}),('g2','GEN',{'symbol':'B'}),
                ('g3','GEN',{'symbol':'A'}),('g4','GEN',{'symbol':'ISOLATED'}),
                ('x','DRG',{'name':'unrelated'})]
            edges=[
                ('g1','g2',{'score':.1}),('g2','g1',{'score':.8}),('g1','g1',{}),
                ('d1','g1',{'evidence_score':.4}),('g3','d1',{'evidence_score':.7}),
                ('d2','g1',{'evidence_score':.9}),('d2','g2',{'evidence_score':.2}),
                ('d1','g2',{'score':100}),('d1','g2',{'evidence_score':-1}),('x','g1',{})]
            pq.write_table(pa.table({'id':[n[0] for n in nodes],'label':[n[1] for n in nodes],
                                    'properties':[json.dumps(n[2]) for n in nodes]}),root/'nodes.parquet')
            pq.write_table(pa.table({'from':[e[0] for e in edges],'to':[e[1] for e in edges],
                                    'label':['unspecified']*len(edges),'relation':['unspecified']*len(edges),
                                    'undirected':[False]*len(edges),
                                    'properties':[json.dumps(e[2]) for e in edges]}),root/'edges.parquet')
            frame=load_kg_from_parquet(root/'nodes.parquet',root/'edges.parquet',batch_size=2)
            weighted=prepare_weighted_kg_edges(frame,.01)
            ppi=weighted[weighted.relation.eq('protein_protein')]
            graph=nx.from_pandas_edgelist(ppi,'x_name','y_name',edge_attr=['relation','score','distance'])
            graph.add_nodes_from(frame.attrs['protein_nodes'])
            old=Resources.from_graph(graph,build_disease_protein_score_lookup(frame))
            new=load_resources(root/'nodes.parquet',root/'edges.parquet')
            self.assertEqual(dict(old.priors),dict(new.priors))
            self.assertEqual(old.graph.node_names,new.graph.node_names)
            for name in ['indices','indptr','edge_score','edge_distance','degrees','edge_is_ppi']:
                np.testing.assert_array_equal(getattr(old.graph,name),getattr(new.graph,name))
            subset=load_resources(root/'nodes.parquet',root/'edges.parquet',disease='Disease')
            self.assertEqual(subset.priors['disease'],old.priors['disease'])
            measurements=pd.DataFrame({'Gene Symbol':['A','B'],'log2_FC':[1.,2.],
                                       'log10_p':[3.,4.],'log10_adjp':[2.,3.]})
            pd.testing.assert_frame_equal(analyze_compound(measurements,'Disease',old).candidates,
                                          analyze_compound(measurements,'Disease',subset).candidates)
            unique=load_resources(root/'nodes.parquet',root/'edges.parquet',disease='unique')
            self.assertEqual(len(unique.priors.canonical),1)
            self.assertIs(unique.priors['d1'],unique.priors['unique'])
            self.assertNotIn('other',unique.priors)
