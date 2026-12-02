from pathlib import Path
import sys,json,collections,math
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from src.kg_parquet import _dataset_rows,_node_record,_as_dict,_positive_float
nodes={r['id']:_node_record(r) for r in _dataset_rows('datasets/nodes.parquet',['id','label','properties'])}
ppi=set();dg=set();dgpos=set();raw=collections.Counter();rel=collections.Counter()
for r in _dataset_rows('datasets/edges.parquet',['from','to','relation','properties']):
 a=nodes.get(r['from']);b=nodes.get(r['to'])
 if not a or not b:continue
 if a['type']==b['type']=='protein':
  raw['ppi']+=1;rel[r['relation']]+=1;ppi.add(tuple(sorted([a['display'],b['display']])))
 elif {a['type'],b['type']}=={'protein','disease'}:
  d,g=(a,b) if a['type']=='disease' else (b,a);pair=(d['display'],g['display']);dg.add(pair);raw['disease_gene']+=1
  if _positive_float(_as_dict(r['properties']).get('evidence_score')) is not None:dgpos.add(pair)
proteins={v for p in ppi for v in p}|{g for d,g in dgpos}
out=dict(X_PPI_unique_including_self=len(ppi),PPI_without_self=sum(a!=b for a,b in ppi),PPI_self=sum(a==b for a,b in ppi),Y_disease_protein_positive_score=len(dgpos),disease_protein_all_unique=len(dg),Z_covered_gene_protein_names=len(proteins),D_covered_disease_names=len({d for d,g in dgpos}),PPI_proteins=len({v for p in ppi for v in p}),disease_associated_proteins=len({g for d,g in dgpos}),raw_records=dict(raw),PPI_raw_relations=dict(rel),node_types=dict(collections.Counter(n['label'] for n in nodes.values())))
Path('paper/OptimusKG_local_statistics.json').write_text(json.dumps(out,indent=2),encoding='utf-8');print(json.dumps(out,indent=2))
