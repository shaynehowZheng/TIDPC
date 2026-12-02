import pandas as pd

# 读取节点表
df = pd.read_csv('/var/lib/neo4j/import/nodes.csv')
print(len(df))
print(df.head())
test = df[df['node_name'] == 'ACLY']
print(test)
# 节点类型标准化函数
def normalize_type(node_type):
    if node_type == 'gene/protein':
        return 'gene'
    if node_type == 'effect/phenotype':
        return 'phenotype'
    return node_type.replace(' ', '_')  # 避免 Cypher 报错

# 获取所有节点类型
node_types = df['node_type'].unique()
print(df['node_type'].value_counts())
cypher_blocks = []

for node_type in node_types:
    norm_type = normalize_type(node_type)

    cypher = f"""
// 导入 {node_type} 类型节点 --> {norm_type}
LOAD CSV WITH HEADERS FROM 'file:///nodes.csv' AS row
WITH row WHERE row.node_type = '{node_type}'
MERGE (n:{norm_type} {{ node_index: toInteger(row.node_index) }})
SET n.id = row.node_id,
    n.name = row.node_name,
    n.source = row.node_source
"""
    cypher_blocks.append(cypher.strip())

# 保存 Cypher 脚本
with open('scripts/import_nodes.cypher', 'w', encoding='utf-8') as f:
    f.write(';\n\n'.join(cypher_blocks))
