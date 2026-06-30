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
// Place nodes.csv, relationships_CITES.csv, relationships_CONTAINS.csv,
// relationships_FOLLOWS.csv, relationships_REFERS_TO.csv in the DBMS's
// "import" folder, then run this whole file in one go.
// (relationships.csv is NOT needed — it's just the union of the 4 typed files.)
// Safe to re-run: uses MERGE, so re-importing won't create duplicates.
//
// COLORING: every node gets exactly ONE category label (never two), so
// there's nothing to prioritize in the Query tool's style panel — colors
// just work automatically, no manual setup, ever.
// ============================================================

// --- Wipe previous import first. This pipeline regenerates IDs each run,
//     so MERGE alone would leave old/orphaned nodes behind. Comment this
//     line out if you ever want additive (non-destructive) imports instead.
MATCH (n) DETACH DELETE n;

// --- 1. Load nodes (no shared label — each node gets exactly one category label below) ---
LOAD CSV WITH HEADERS FROM 'file:///nodes.csv' AS row
MERGE (n {id: row.`id:ID`})
SET n.kind        = row.kind,
    n.name         = row.name,
    n.depth        = toInteger(row.`depth:int`),
    n.start_line   = toInteger(row.`start_line:int`),
    n.start_col    = toInteger(row.`start_col:int`),
    n.end_line     = toInteger(row.`end_line:int`),
    n.end_col      = toInteger(row.`end_col:int`),
    n.content      = row.content,
    n.labels       = row.labels,
    n.subkind      = row.subkind,
    n.citation_key = row.citation_key,
    n.parent_id    = row.parent_id,
    n.provenance   = row.provenance
WITH n, row
// --- Specific environment subtype (only fires when subkind is a known LaTeX environment type) ---
FOREACH (_ IN CASE WHEN row.`:LABEL` = 'environment' AND row.subkind = 'theorem'   THEN [1] ELSE [] END | SET n:`theorem`)
FOREACH (_ IN CASE WHEN row.`:LABEL` = 'environment' AND row.subkind = 'lem'       THEN [1] ELSE [] END | SET n:`lem`)
FOREACH (_ IN CASE WHEN row.`:LABEL` = 'environment' AND row.subkind = 'Def'       THEN [1] ELSE [] END | SET n:`Def`)
FOREACH (_ IN CASE WHEN row.`:LABEL` = 'environment' AND row.subkind = 'equation'  THEN [1] ELSE [] END | SET n:`equation`)
FOREACH (_ IN CASE WHEN row.`:LABEL` = 'environment' AND row.subkind = 'align'     THEN [1] ELSE [] END | SET n:`align`)
FOREACH (_ IN CASE WHEN row.`:LABEL` = 'environment' AND row.subkind = 'align*'    THEN [1] ELSE [] END | SET n:`align_star`)
FOREACH (_ IN CASE WHEN row.`:LABEL` = 'environment' AND row.subkind = 'multline'  THEN [1] ELSE [] END | SET n:`multline`)
FOREACH (_ IN CASE WHEN row.`:LABEL` = 'environment' AND row.subkind = 'multline*' THEN [1] ELSE [] END | SET n:`multline_star`)
FOREACH (_ IN CASE WHEN row.`:LABEL` = 'environment' AND row.subkind = 'cases'     THEN [1] ELSE [] END | SET n:`cases`)
FOREACH (_ IN CASE WHEN row.`:LABEL` = 'environment' AND row.subkind = 'pmatrix'   THEN [1] ELSE [] END | SET n:`pmatrix`)
FOREACH (_ IN CASE WHEN row.`:LABEL` = 'environment' AND row.subkind = 'array'     THEN [1] ELSE [] END | SET n:`array`)
FOREACH (_ IN CASE WHEN row.`:LABEL` = 'environment' AND row.subkind = 'tabular'   THEN [1] ELSE [] END | SET n:`tabular`)
FOREACH (_ IN CASE WHEN row.`:LABEL` = 'environment' AND row.subkind = 'math'      THEN [1] ELSE [] END | SET n:`math`)
FOREACH (_ IN CASE WHEN row.`:LABEL` = 'environment' AND row.subkind = 'example'   THEN [1] ELSE [] END | SET n:`example`)
// --- Section / citation: always exactly one label each ---
FOREACH (_ IN CASE WHEN row.`:LABEL` = 'section'  THEN [1] ELSE [] END | SET n:section)
FOREACH (_ IN CASE WHEN row.`:LABEL` = 'citation' THEN [1] ELSE [] END | SET n:citation)
// --- Catch-all: any environment whose subkind isn't in the known list above (future-proofing) ---
FOREACH (_ IN CASE WHEN row.`:LABEL` = 'environment'
                    AND NOT row.subkind IN ['theorem','lem','Def','equation','align','align*','multline','multline*','cases','pmatrix','array','tabular','math','example']
                    THEN [1] ELSE [] END | SET n:environment);

// --- 2. Load each relationship type from its own typed file ---
//     (no label needed in MATCH since every node's id is unique)
LOAD CSV WITH HEADERS FROM 'file:///relationships_CITES.csv' AS row
MATCH (a {id: row.`:START_ID`})
MATCH (b {id: row.`:END_ID`})
MERGE (a)-[r:CITES]->(b)
SET r.label = row.label,
    r.citation_key = row.citation_key;

LOAD CSV WITH HEADERS FROM 'file:///relationships_CONTAINS.csv' AS row
MATCH (a {id: row.`:START_ID`})
MATCH (b {id: row.`:END_ID`})
MERGE (a)-[r:CONTAINS]->(b)
SET r.label = row.label,
    r.citation_key = row.citation_key;

LOAD CSV WITH HEADERS FROM 'file:///relationships_FOLLOWS.csv' AS row
MATCH (a {id: row.`:START_ID`})
MATCH (b {id: row.`:END_ID`})
MERGE (a)-[r:FOLLOWS]->(b)
SET r.label = row.label,
    r.citation_key = row.citation_key;

LOAD CSV WITH HEADERS FROM 'file:///relationships_REFERS_TO.csv' AS row
MATCH (a {id: row.`:START_ID`})
MATCH (b {id: row.`:END_ID`})
MERGE (a)-[r:REFERS_TO]->(b)
SET r.label = row.label,
    r.citation_key = row.citation_key;

// --- 3. Your usual visualization query ---
MATCH p=(a)-[r]->(b) RETURN p;
