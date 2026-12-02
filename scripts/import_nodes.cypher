// 导入 gene/protein 类型节点 --> gene
LOAD CSV WITH HEADERS FROM 'file:///nodes.csv' AS row
WITH row WHERE row.node_type = 'gene/protein'
MERGE (n:gene { node_index: toInteger(row.node_index) })
SET n.id = row.node_id,
    n.name = row.node_name,
    n.source = row.node_source;

// 导入 drug 类型节点 --> drug
LOAD CSV WITH HEADERS FROM 'file:///nodes.csv' AS row
WITH row WHERE row.node_type = 'drug'
MERGE (n:drug { node_index: toInteger(row.node_index) })
SET n.id = row.node_id,
    n.name = row.node_name,
    n.source = row.node_source;

// 导入 effect/phenotype 类型节点 --> phenotype
LOAD CSV WITH HEADERS FROM 'file:///nodes.csv' AS row
WITH row WHERE row.node_type = 'effect/phenotype'
MERGE (n:phenotype { node_index: toInteger(row.node_index) })
SET n.id = row.node_id,
    n.name = row.node_name,
    n.source = row.node_source;

// 导入 disease 类型节点 --> disease
LOAD CSV WITH HEADERS FROM 'file:///nodes.csv' AS row
WITH row WHERE row.node_type = 'disease'
MERGE (n:disease { node_index: toInteger(row.node_index) })
SET n.id = row.node_id,
    n.name = row.node_name,
    n.source = row.node_source;

// 导入 biological_process 类型节点 --> biological_process
LOAD CSV WITH HEADERS FROM 'file:///nodes.csv' AS row
WITH row WHERE row.node_type = 'biological_process'
MERGE (n:biological_process { node_index: toInteger(row.node_index) })
SET n.id = row.node_id,
    n.name = row.node_name,
    n.source = row.node_source;

// 导入 molecular_function 类型节点 --> molecular_function
LOAD CSV WITH HEADERS FROM 'file:///nodes.csv' AS row
WITH row WHERE row.node_type = 'molecular_function'
MERGE (n:molecular_function { node_index: toInteger(row.node_index) })
SET n.id = row.node_id,
    n.name = row.node_name,
    n.source = row.node_source;

// 导入 cellular_component 类型节点 --> cellular_component
LOAD CSV WITH HEADERS FROM 'file:///nodes.csv' AS row
WITH row WHERE row.node_type = 'cellular_component'
MERGE (n:cellular_component { node_index: toInteger(row.node_index) })
SET n.id = row.node_id,
    n.name = row.node_name,
    n.source = row.node_source;

// 导入 exposure 类型节点 --> exposure
LOAD CSV WITH HEADERS FROM 'file:///nodes.csv' AS row
WITH row WHERE row.node_type = 'exposure'
MERGE (n:exposure { node_index: toInteger(row.node_index) })
SET n.id = row.node_id,
    n.name = row.node_name,
    n.source = row.node_source;

// 导入 pathway 类型节点 --> pathway
LOAD CSV WITH HEADERS FROM 'file:///nodes.csv' AS row
WITH row WHERE row.node_type = 'pathway'
MERGE (n:pathway { node_index: toInteger(row.node_index) })
SET n.id = row.node_id,
    n.name = row.node_name,
    n.source = row.node_source;

// 导入 anatomy 类型节点 --> anatomy
LOAD CSV WITH HEADERS FROM 'file:///nodes.csv' AS row
WITH row WHERE row.node_type = 'anatomy'
MERGE (n:anatomy { node_index: toInteger(row.node_index) })
SET n.id = row.node_id,
    n.name = row.node_name,
    n.source = row.node_source