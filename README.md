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
| 3  | lean_neo4j_formatter.py | Folder of lean-kg JSON/JSONL outputs to one merged Neo4j Lean KG

### LaTeX KG to Neo4j

```
python pytools/neo4j_formatter.py carleson-latex-kg/final.json carleson-latex-kg/neo4j
```

This writes `nodes_latex.csv`, `relationships_latex.csv`, and per-type
`relationships_latex_<TYPE>.csv` files.

### Lean KG to Neo4j

```
./lean_runner.sh --project /path/to/project --root /path/to/project/SourceDir -o carleson-lean-kg --jobs 1
```

This runs `lean-kg/batch_runner.sh`, writes the extracted Lean KG to
`carleson-lean-kg/final.json`, and writes Neo4j CSVs under
`carleson-lean-kg/neo4j`.

The two internal steps are:

```
python pytools/lean_extractor.py raw-lean-json carleson-lean-kg/final.json
python pytools/lean_neo4j_formatter.py carleson-lean-kg/final.json carleson-lean-kg/neo4j
```

This writes `nodes_lean.csv`, `relationships_lean.csv`, per-type
`relationships_lean_<TYPE>.csv` files. Lean declaration nodes include `lean_name`,
`lean`, and `content` properties, so they can be joined downstream with LaTeX KG
nodes whose `lean_ref` field came from `\lean{...}`.

Commands and tactics are not emitted as nodes. Lean messages are emitted and
attached directly to declarations.

### Full Neo4j query:

// ============================================================
// Automated graph import — replaces the manual Import wizard
// Place nodes_latex.csv and relationships_latex.csv in the DBMS's "import" folder,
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
 LOAD CSV WITH HEADERS FROM 'file:///nodes_latex.csv' AS row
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
      n.lean_ref      = CASE
                          WHEN row.lean_ref IS NOT NULL AND trim(row.lean_ref) <> ''
                          THEN apoc.convert.fromJsonList(row.lean_ref)
                          ELSE []
                        END,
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
  REMOVE n.lean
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
LOAD CSV WITH HEADERS FROM 'file:///relationships_latex.csv' AS row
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

### Lean Neo4j query:

// ============================================================
// Lean KG import.
// Place nodes_lean.csv and relationships_lean.csv in the DBMS's
// "import" folder, then run these statements.
// Requires APOC.
// ============================================================

// --- 1. Load Lean nodes ---
LOAD CSV WITH HEADERS FROM 'file:///nodes_lean.csv' AS row
MERGE (n {id: row.`id:ID`})
SET n.kind                 = row.kind,
    n.name                 = row.name,
    n.module               = row.module,
    n.source_file          = row.source_file,
    n.source_file_relative = row.source_file_relative,
    n.start_line           = CASE WHEN row.`start_line:int` <> '' THEN toInteger(row.`start_line:int`) ELSE null END,
    n.start_col            = CASE WHEN row.`start_col:int` <> '' THEN toInteger(row.`start_col:int`) ELSE null END,
    n.start_byte           = CASE WHEN row.`start_byte:int` <> '' THEN toInteger(row.`start_byte:int`) ELSE null END,
    n.end_line             = CASE WHEN row.`end_line:int` <> '' THEN toInteger(row.`end_line:int`) ELSE null END,
    n.end_col              = CASE WHEN row.`end_col:int` <> '' THEN toInteger(row.`end_col:int`) ELSE null END,
    n.end_byte             = CASE WHEN row.`end_byte:int` <> '' THEN toInteger(row.`end_byte:int`) ELSE null END,
    n.lean_name            = row.lean_name,
    n.lean                 = CASE
                               WHEN row.lean IS NOT NULL AND trim(row.lean) <> ''
                               THEN apoc.convert.fromJsonList(row.lean)
                               ELSE []
                             END,
    n.decl_kind            = row.decl_kind,
    n.command_kind         = row.command_kind,
    n.type_pretty          = row.type_pretty,
    n.doc_string           = row.doc_string,
    n.content              = row.content,
    n.library              = row.library,
    n.external             = CASE WHEN row.`external:boolean` <> '' THEN row.`external:boolean` = 'true' ELSE null END,
    n.severity             = row.severity,
    n.text                 = row.text
WITH n, row,
     CASE row.`:LABEL`
       WHEN 'LeanModule' THEN 'LeanModule'
       WHEN 'LeanDeclaration' THEN 'LeanDeclaration'
       WHEN 'LeanMessage' THEN 'LeanMessage'
       WHEN 'ExternalDeclaration' THEN 'ExternalDeclaration'
       ELSE apoc.text.upperCamelCase(toString(row.`:LABEL`))
     END AS nodeLabel
CALL apoc.create.addLabels(n, [nodeLabel]) YIELD node
RETURN count(node) AS lean_nodes_imported;

// --- 2. Load Lean relationships ---
LOAD CSV WITH HEADERS FROM 'file:///relationships_lean.csv' AS row
MATCH (a {id: row.`:START_ID`})
MATCH (b {id: row.`:END_ID`})
CALL apoc.create.relationship(
  a,
  toString(row.`:TYPE`),
  apoc.map.removeKeys(row, [":START_ID", ":END_ID", ":TYPE"]),
  b
) YIELD rel
RETURN count(rel) AS lean_relationships_imported;

### Lean-LaTeX bridge query:

// Creates (:LeanDeclaration)-[:FORMALIZES]->(latex node) whenever the Lean
// declaration name appears in the LaTeX node's `lean_ref` list.
MATCH (latex)
WHERE latex.lean_ref IS NOT NULL
  AND NOT (coalesce(latex.id, '') STARTS WITH 'lean-')
UNWIND latex.lean_ref AS leanKey
MATCH (lean:LeanDeclaration {lean_name: leanKey})
MERGE (lean)-[:FORMALIZES {lean_name: leanKey}]->(latex)
RETURN count(*) AS formalizes_relationships;
