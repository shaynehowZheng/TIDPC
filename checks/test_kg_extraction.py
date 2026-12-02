import tempfile
import unittest
from pathlib import Path
import pyarrow as pa
import pyarrow.parquet as pq
from scripts.extract_analysis_kg import extract

class ExtractionTests(unittest.TestCase):
    def test_types_reverse_edges_properties_and_no_overwrite(self):
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder)
            nodes=pa.table({'id':['d','g','h','drug'],'label':['DIS','GEN','GEN','DRG'],
                            'properties':['{"name":"disease"}','{"symbol":"A"}','{"symbol":"B"}','{}']})
            edges=pa.table({'from':['d','g','g','d','drug'],'to':['g','d','h','d','g'],
                            'label':['DIS-GEN','GEN-DIS','GEN-GEN','DIS-DIS','DRG-GEN'],
                            'relation':['ASSOCIATED_WITH','ASSOCIATED_WITH','protein_protein','PARENT','TARGET'],
                            'undirected':[False,False,True,False,False],
                            'properties':['{"evidence_score":0.123456789}','{"evidence_score":0.2}','{"score":0.8}','{}','{}']})
            pq.write_table(nodes,root/'nodes_origin.parquet')
            pq.write_table(edges,root/'edges_origin.parquet')
            report=extract(root/'nodes_origin.parquet',root/'edges_origin.parquet',root/'out',batch_size=2)
            self.assertTrue(pq.read_table(root/'out/nodes.parquet').equals(nodes.slice(0,3)))
            self.assertTrue(pq.read_table(root/'out/edges.parquet').equals(edges.slice(0,3)))
            self.assertEqual(report['outputs']['edges']['rows'],3)
            with self.assertRaises(FileExistsError):
                extract(root/'nodes_origin.parquet',root/'edges_origin.parquet',root/'out')

    def test_missing_endpoint_does_not_publish_partial_graph(self):
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder)
            pq.write_table(pa.table({'id':['d'],'label':['DIS'],'properties':['{}']}),root/'n.parquet')
            pq.write_table(pa.table({'from':['d'],'to':['missing'],'label':['DIS-GEN'],
                                    'relation':['ASSOCIATED_WITH'],'properties':['{}']}),root/'e.parquet')
            with self.assertRaises(ValueError):
                extract(root/'n.parquet',root/'e.parquet',root/'out',2)
            self.assertFalse((root/'out/nodes.parquet').exists())
            self.assertFalse((root/'out/edges.parquet').exists())
