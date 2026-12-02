// ppi (gene/protein -> gene/protein) --> PPI
LOAD CSV WITH HEADERS FROM 'file:///kg.csv' AS row
WITH row WHERE row.display_relation = 'ppi' AND row.x_type = 'gene/protein' AND row.y_type = 'gene/protein'
MATCH (a:gene {node_index: toInteger(row.x_index)})
MATCH (b:gene {node_index: toInteger(row.y_index)})
MERGE (a)-[r:PPI]-(b)
SET r.relation = row.relation
SET r.score = row.score;

// carrier (drug -> gene/protein) --> CARRIER
LOAD CSV WITH HEADERS FROM 'file:///kg.csv' AS row
WITH row WHERE row.display_relation = 'carrier' AND row.x_type = 'drug' AND row.y_type = 'gene/protein'
MATCH (a:drug {node_index: toInteger(row.x_index)})
MATCH (b:gene {node_index: toInteger(row.y_index)})
MERGE (a)-[r:CARRIER]-(b)
SET r.relation = row.relation
SET r.score = row.score;

// carrier (gene/protein -> drug) --> CARRIER
LOAD CSV WITH HEADERS FROM 'file:///kg.csv' AS row
WITH row WHERE row.display_relation = 'carrier' AND row.x_type = 'gene/protein' AND row.y_type = 'drug'
MATCH (a:gene {node_index: toInteger(row.x_index)})
MATCH (b:drug {node_index: toInteger(row.y_index)})
MERGE (a)-[r:CARRIER]-(b)
SET r.relation = row.relation
SET r.score = row.score;

// enzyme (drug -> gene/protein) --> ENZYME
LOAD CSV WITH HEADERS FROM 'file:///kg.csv' AS row
WITH row WHERE row.display_relation = 'enzyme' AND row.x_type = 'drug' AND row.y_type = 'gene/protein'
MATCH (a:drug {node_index: toInteger(row.x_index)})
MATCH (b:gene {node_index: toInteger(row.y_index)})
MERGE (a)-[r:ENZYME]-(b)
SET r.relation = row.relation
SET r.score = row.score;

// enzyme (gene/protein -> drug) --> ENZYME
LOAD CSV WITH HEADERS FROM 'file:///kg.csv' AS row
WITH row WHERE row.display_relation = 'enzyme' AND row.x_type = 'gene/protein' AND row.y_type = 'drug'
MATCH (a:gene {node_index: toInteger(row.x_index)})
MATCH (b:drug {node_index: toInteger(row.y_index)})
MERGE (a)-[r:ENZYME]-(b)
SET r.relation = row.relation
SET r.score = row.score;

// target (drug -> gene/protein) --> TARGET
LOAD CSV WITH HEADERS FROM 'file:///kg.csv' AS row
WITH row WHERE row.display_relation = 'target' AND row.x_type = 'drug' AND row.y_type = 'gene/protein'
MATCH (a:drug {node_index: toInteger(row.x_index)})
MATCH (b:gene {node_index: toInteger(row.y_index)})
MERGE (a)-[r:TARGET]-(b)
SET r.relation = row.relation
SET r.score = row.score;

// target (gene/protein -> drug) --> TARGET
LOAD CSV WITH HEADERS FROM 'file:///kg.csv' AS row
WITH row WHERE row.display_relation = 'target' AND row.x_type = 'gene/protein' AND row.y_type = 'drug'
MATCH (a:gene {node_index: toInteger(row.x_index)})
MATCH (b:drug {node_index: toInteger(row.y_index)})
MERGE (a)-[r:TARGET]-(b)
SET r.relation = row.relation
SET r.score = row.score;

// transporter (drug -> gene/protein) --> TRANSPORTER
LOAD CSV WITH HEADERS FROM 'file:///kg.csv' AS row
WITH row WHERE row.display_relation = 'transporter' AND row.x_type = 'drug' AND row.y_type = 'gene/protein'
MATCH (a:drug {node_index: toInteger(row.x_index)})
MATCH (b:gene {node_index: toInteger(row.y_index)})
MERGE (a)-[r:TRANSPORTER]-(b)
SET r.relation = row.relation
SET r.score = row.score;

// transporter (gene/protein -> drug) --> TRANSPORTER
LOAD CSV WITH HEADERS FROM 'file:///kg.csv' AS row
WITH row WHERE row.display_relation = 'transporter' AND row.x_type = 'gene/protein' AND row.y_type = 'drug'
MATCH (a:gene {node_index: toInteger(row.x_index)})
MATCH (b:drug {node_index: toInteger(row.y_index)})
MERGE (a)-[r:TRANSPORTER]-(b)
SET r.relation = row.relation
SET r.score = row.score;

// contraindication (drug -> disease) --> CONTRAINDICATION
LOAD CSV WITH HEADERS FROM 'file:///kg.csv' AS row
WITH row WHERE row.display_relation = 'contraindication' AND row.x_type = 'drug' AND row.y_type = 'disease'
MATCH (a:drug {node_index: toInteger(row.x_index)})
MATCH (b:disease {node_index: toInteger(row.y_index)})
MERGE (a)-[r:CONTRAINDICATION]-(b)
SET r.relation = row.relation
SET r.score = row.score;

// off-label use (drug -> disease) --> OFF_LABEL_USE
LOAD CSV WITH HEADERS FROM 'file:///kg.csv' AS row
WITH row WHERE row.display_relation = 'off-label use' AND row.x_type = 'drug' AND row.y_type = 'disease'
MATCH (a:drug {node_index: toInteger(row.x_index)})
MATCH (b:disease {node_index: toInteger(row.y_index)})
MERGE (a)-[r:OFF_LABEL_USE]-(b)
SET r.relation = row.relation
SET r.score = row.score;

// indication (drug -> disease) --> INDICATION
LOAD CSV WITH HEADERS FROM 'file:///kg.csv' AS row
WITH row WHERE row.display_relation = 'indication' AND row.x_type = 'drug' AND row.y_type = 'disease'
MATCH (a:drug {node_index: toInteger(row.x_index)})
MATCH (b:disease {node_index: toInteger(row.y_index)})
MERGE (a)-[r:INDICATION]-(b)
SET r.relation = row.relation
SET r.score = row.score;

// synergistic interaction (drug -> drug) --> SYNERGISTIC_INTERACTION
LOAD CSV WITH HEADERS FROM 'file:///kg.csv' AS row
WITH row WHERE row.display_relation = 'synergistic interaction' AND row.x_type = 'drug' AND row.y_type = 'drug'
MATCH (a:drug {node_index: toInteger(row.x_index)})
MATCH (b:drug {node_index: toInteger(row.y_index)})
MERGE (a)-[r:SYNERGISTIC_INTERACTION]-(b)
SET r.relation = row.relation
SET r.score = row.score;

// associated with (gene/protein -> disease) --> ASSOCIATED_WITH
LOAD CSV WITH HEADERS FROM 'file:///kg.csv' AS row
WITH row WHERE row.display_relation = 'associated with' AND row.x_type = 'gene/protein' AND row.y_type = 'disease'
MATCH (a:gene {node_index: toInteger(row.x_index)})
MATCH (b:disease {node_index: toInteger(row.y_index)})
MERGE (a)-[r:ASSOCIATED_WITH]-(b)
SET r.relation = row.relation
SET r.score = row.score;

// associated with (disease -> gene/protein) --> ASSOCIATED_WITH
LOAD CSV WITH HEADERS FROM 'file:///kg.csv' AS row
WITH row WHERE row.display_relation = 'associated with' AND row.x_type = 'disease' AND row.y_type = 'gene/protein'
MATCH (a:disease {node_index: toInteger(row.x_index)})
MATCH (b:gene {node_index: toInteger(row.y_index)})
MERGE (a)-[r:ASSOCIATED_WITH]-(b)
SET r.relation = row.relation
SET r.score = row.score;

// parent-child (disease -> disease) --> PARENT_CHILD
LOAD CSV WITH HEADERS FROM 'file:///kg.csv' AS row
WITH row WHERE row.display_relation = 'parent-child' AND row.x_type = 'disease' AND row.y_type = 'disease'
MATCH (a:disease {node_index: toInteger(row.x_index)})
MATCH (b:disease {node_index: toInteger(row.y_index)})
MERGE (a)-[r:PARENT_CHILD]-(b)
SET r.relation = row.relation
SET r.score = row.score;

// parent-child (pathway -> pathway) --> PARENT_CHILD
LOAD CSV WITH HEADERS FROM 'file:///kg.csv' AS row
WITH row WHERE row.display_relation = 'parent-child' AND row.x_type = 'pathway' AND row.y_type = 'pathway'
MATCH (a:pathway {node_index: toInteger(row.x_index)})
MATCH (b:pathway {node_index: toInteger(row.y_index)})
MERGE (a)-[r:PARENT_CHILD]-(b)
SET r.relation = row.relation
SET r.score = row.score;

// interacts with (gene/protein -> pathway) --> INTERACTS_WITH
LOAD CSV WITH HEADERS FROM 'file:///kg.csv' AS row
WITH row WHERE row.display_relation = 'interacts with' AND row.x_type = 'gene/protein' AND row.y_type = 'pathway'
MATCH (a:gene {node_index: toInteger(row.x_index)})
MATCH (b:pathway {node_index: toInteger(row.y_index)})
MERGE (a)-[r:INTERACTS_WITH]-(b)
SET r.relation = row.relation
SET r.score = row.score;

// interacts with (pathway -> gene/protein) --> INTERACTS_WITH
LOAD CSV WITH HEADERS FROM 'file:///kg.csv' AS row
WITH row WHERE row.display_relation = 'interacts with' AND row.x_type = 'pathway' AND row.y_type = 'gene/protein'
MATCH (a:pathway {node_index: toInteger(row.x_index)})
MATCH (b:gene {node_index: toInteger(row.y_index)})
MERGE (a)-[r:INTERACTS_WITH]-(b)
SET r.relation = row.relation
SET r.score = row.score