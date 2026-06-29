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