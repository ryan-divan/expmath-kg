# math-kg-tools

This repo contains tools being developed by LLNL for the expmath project.

We have adapted the Rust tool to generate a simple knowledge graph (KG). Work in progress, documentation is forthcoming.

###  File Structure

```
.
├── latex-tree-dump/*
│
├──lean-kg/*
│
├──pytools
│   ├── extractor.py
│   └── neo4j_formatter.py
├── jsons/*
├── output/*
├── tex/*
├── LICENSE
└── README.md
```

| No |      File Name     | Details                                                                  
|----|--------------------|-----------------|
| 1  | extractor.py       | Raw latex-tree-dump output to KG json with environment nodes             
| 2  | neo4j_formatter.py | KG JSON to Neo4j-formatted CSV files for entities and relations (by type)

### Full Neo4j query:

// ============================================================
// Automated graph import — replaces the manual Import wizard
// Place nodes.csv and relationships.csv in the DBMS's "import" folder,
// then run this whole file in one go.
// Safe to re-run: wipes previous import first.
//
// COLORING: every node gets exactly ONE dynamically assigned category label.
// Node labels are derived from subkind when present, otherwise from :LABEL.
// Relationship types are derived dynamically from the CSV :TYPE field.
// Requires APOC.
// ============================================================

// --- Wipe previous import first. This pipeline regenerates IDs each run,
//     so MERGE alone would leave old/orphaned nodes behind. Comment this
//     line out if you ever want additive (non-destructive) imports instead.
MATCH (n) DETACH DELETE n;

// --- 1. Load nodes and dynamically assign exactly one category label ---
 LOAD CSV WITH HEADERS FROM 'file:///nodes.csv' AS row
  MERGE (n {id: row.`id:ID`})
  SET n.kind          = row.kind,
      n.name          = row.name,
      n.depth         = toInteger(row.`depth:int`),
      n.start_line    = toInteger(row.`start_line:int`),
      n.start_col     = toInteger(row.`start_col:int`),
      n.end_line      = toInteger(row.`end_line:int`),
      n.end_col       = toInteger(row.`end_col:int`),
      n.content       = row.content,
      n.labels        = row.labels,
      n.subkind       = row.subkind,
      n.citation_key  = row.citation_key,
      n.parent_id     = row.parent_id,
      n.provenance    = row.provenance,
      n.embedding_model = row.embedding_model,
      n.embedding_dim   = CASE
                            WHEN row.embedding_dim IS NOT NULL AND trim(row.embedding_dim) <> ''
                            THEN toInteger(row.embedding_dim)
                            ELSE null
                          END,
      n.embedding = CASE
                      WHEN row.embedding IS NOT NULL AND trim(row.embedding) <> ''
                      THEN [x IN apoc.convert.fromJsonList(row.embedding) | toFloat(x)]
                      ELSE null
                    END
  WITH n, row,
       CASE
         WHEN row.kind = 'document' OR row.`:LABEL` = 'document'
           THEN 'Document'
         WHEN row.subkind IS NOT NULL AND trim(row.subkind) <> ''
           THEN row.subkind
         ELSE row.`:LABEL`
       END AS rawLabel
  WITH n, row,
       CASE rawLabel
         WHEN '1' THEN 'SectionLevel1'
         WHEN '2' THEN 'SectionLevel2'
         WHEN '3' THEN 'SectionLevel3'
         WHEN '4' THEN 'SectionLevel4'
         WHEN 'align*' THEN 'AlignStar'
         WHEN 'multline*' THEN 'MultlineStar'
         ELSE apoc.text.upperCamelCase(
           replace(replace(replace(toString(rawLabel), '*', ' star'), '-', ' '), '_', ' ')
         )
       END AS nodeLabel
  CALL apoc.create.addLabels(n, [nodeLabel]) YIELD node
  RETURN count(node) AS nodes_imported;

// --- 2. Load relationships and dynamically assign relationship type from :TYPE ---
LOAD CSV WITH HEADERS FROM 'file:///relationships.csv' AS row
MATCH (a {id: row.`:START_ID`})
MATCH (b {id: row.`:END_ID`})
CALL apoc.create.relationship(
  a,
  toString(row.`:TYPE`),
  apoc.map.removeKeys(row, [":START_ID", ":END_ID", ":TYPE"]),
  b
) YIELD rel
RETURN count(rel) AS relationships_imported;

// --- 3. Your usual visualization query ---
MATCH p=(a)-[r]->(b) RETURN p;
