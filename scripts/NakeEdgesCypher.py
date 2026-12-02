import pandas as pd

# 加载关系表格
df = pd.read_csv('/var/lib/neo4j/import/kg.csv', low_memory=False)
print(len(df))
types = ['gene/protein', 'disease', 'drug', 'pathway']
df = df[df['x_type'].isin(types) & df['y_type'].isin(types)]
# 节点类型标准化函数
def normalize_type(node_type):
    if node_type == 'gene/protein':
        return 'gene'
    if node_type == 'effect/phenotype':
        return 'phenotype'
    return node_type.replace(' ', '_')  # 替换空格避免 Cypher 错误

# 获取所有关系类型
relations = df['display_relation'].unique()
print(df['display_relation'].value_counts())
cypher_blocks = []

for relation in relations:
    # 筛选当前关系的子表
    sub_df = df[df['display_relation'] == relation]
    
    # 找出所有 x_type 和 y_type 的组合
    type_pairs = sub_df[['x_type', 'y_type']].drop_duplicates()
    print(relation)
    print(sub_df[['x_type', 'y_type']].value_counts())
    for _, pair in type_pairs.iterrows():
        x_type = normalize_type(pair['x_type'])
        y_type = normalize_type(pair['y_type'])
        rel_label = relation.replace(' ', '_').replace('-', '_').upper()
        # 构造 WHERE 条件同时满足关系名 + 类型组合
        where_clause = (
            f"row.display_relation = '{relation}' AND "
            f"row.x_type = '{pair['x_type']}' AND "
            f"row.y_type = '{pair['y_type']}'"
        )

        cypher = f"""
// {relation} ({pair['x_type']} -> {pair['y_type']}) --> {rel_label}
LOAD CSV WITH HEADERS FROM 'file:///kg.csv' AS row
WITH row WHERE {where_clause}
MATCH (a:{x_type} {{node_index: toInteger(row.x_index)}})
MATCH (b:{y_type} {{node_index: toInteger(row.y_index)}})
MERGE (a)-[r:{rel_label}]-(b)
SET r.relation = row.relation
SET r.score = row.score
"""
        cypher_blocks.append(cypher.strip())

# 输出所有语句到文件
with open('scripts/import_edges.cypher', 'w', encoding='utf-8') as f:
    f.write(';\n\n'.join(cypher_blocks)) 