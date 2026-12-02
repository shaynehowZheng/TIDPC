// gene
LOAD CSV WITH HEADERS FROM 'file:///nodes.csv' AS row
WITH row WHERE row.node_type = 'gene/protein'
MERGE (n:gene {node_index: toInteger(row.node_index)})
SET n.node_name = row.node_name,
    n.node_source = row.node_source;
 

// drug
LOAD CSV WITH HEADERS FROM 'file:///nodes.csv' AS row
WITH row WHERE row.node_type = 'drug'
MERGE (n:drug {node_index: toInteger(row.node_index)})
SET n.node_name = row.node_name,
    n.node_source = row.node_source;
 

// phenotype
LOAD CSV WITH HEADERS FROM 'file:///nodes.csv' AS row
WITH row WHERE row.node_type = 'effect/phenotype'
MERGE (n:`phenotype` {node_index: toInteger(row.node_index)})
SET n.node_name = row.node_name,
    n.node_source = row.node_source;
 

// disease
LOAD CSV WITH HEADERS FROM 'file:///nodes.csv' AS row
WITH row WHERE row.node_type = 'disease'
MERGE (n:disease {node_index: toInteger(row.node_index)})
SET n.node_name = row.node_name,
    n.node_source = row.node_source;
 

// biological_process
LOAD CSV WITH HEADERS FROM 'file:///nodes.csv' AS row
WITH row WHERE row.node_type = 'biological_process'
MERGE (n:biological_process {node_index: toInteger(row.node_index)})
SET n.node_name = row.node_name,
    n.node_source = row.node_source;

// molecular_function
LOAD CSV WITH HEADERS FROM 'file:///nodes.csv' AS row
WITH row WHERE row.node_type = 'molecular_function'
MERGE (n:molecular_function {node_index: toInteger(row.node_index)})
SET n.node_name = row.node_name,
    n.node_source = row.node_source;

// cellular_component
LOAD CSV WITH HEADERS FROM 'file:///nodes.csv' AS row
WITH row WHERE row.node_type = 'cellular_component'
MERGE (n:cellular_component {node_index: toInteger(row.node_index)})
SET n.node_name = row.node_name,
    n.node_source = row.node_source;

// exposure
LOAD CSV WITH HEADERS FROM 'file:///nodes.csv' AS row
WITH row WHERE row.node_type = 'exposure'
MERGE (n:exposure {node_index: toInteger(row.node_index)})
SET n.node_name = row.node_name,
    n.node_source = row.node_source;

// pathway
LOAD CSV WITH HEADERS FROM 'file:///nodes.csv' AS row
WITH row WHERE row.node_type = 'pathway'
MERGE (n:pathway {node_index: toInteger(row.node_index)})
SET n.node_name = row.node_name,
    n.node_source = row.node_source;

// anatomy
LOAD CSV WITH HEADERS FROM 'file:///nodes.csv' AS row
WITH row WHERE row.node_type = 'anatomy'
MERGE (n:anatomy {node_index: toInteger(row.node_index)})
SET n.node_name = row.node_name,
    n.node_source = row.node_source;
