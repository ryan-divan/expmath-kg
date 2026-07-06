# expmath-kg

This repo contains a Python module and accompanying scripts for bipartite knowledge graph construction from LaTeX and Lean. This is a part of DARPA's expMath program at UCLA, with further work from LLNL.

###  File Structure

```
.
├── math-kg-tools
│   ├── latex-tree-dump/
│   ├── lean-kg/
├── scripts
│   ├── latex_kg_from_json.py
│   ├── latex_kg_from_src.py
│   ├── lean_kg_from_json.py
│   ├── lean_kg_from_src.py
│   └── resolve_blueprint.py
├── src/expmath_kg
│   ├── cypher/
│   │   ├── bipartite/
│   │   ├── latex/
│   │   └── lean/
│   ├── __init__.py
│   ├── bipartite.py
│   ├── latex_kg.py
│   └── lean_kg.py
├── .gitignore
├── pyproject.toml
├── README.md
└── requirements.txt
```

| No |        Folder Name       |     Details                                                                  
|----|--------------------------|-----------------|        
| 1  | math-kg-tools/           | LaTeX and Lean file parsers / KG JSON generators
| 2  | scripts                  | Python scripts to run full construction pipelines
| 3  | src/expmath__kg          | Source code for expmath_kg module
| 4  | src/expmath_kg/cypher/   | Cypher queries for bipartite KGs, latex KGs, and lean KGs 