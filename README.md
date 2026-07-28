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

### Getting Started

1. [Create a copy of this repository](https://github.com/ryan-divan/expmath-kg).

2. Create a Python 3.13 or newer virtual environment.

    *If you're not sure how to create a suitable Python environment, the easiest way is using [Miniconda](https://docs.conda.io/en/latest/miniconda.html). On a Mac, for example, you can install Miniconda using [Homebrew](https://brew.sh/):*

    ```
    brew install miniconda
    ```

    *Then you can create and activate a new Python environment by running:*

    ```
    conda create -n my-package python=3.9
    conda activate my-package
    ```

3. Ensure that you have installed Rust and Lean. (DETAILS TBD) Then, follow the README.md files in `math-kg-tools/latex-tree-dump` and `math-kg-tools/lean-kg` to build the projects using `cargo build --release` and `lake build` respectively.

4. Now that you have a suitable Python environment, you're ready to build the module. Just run:

    ```
    pip install -r requirements.txt
    pip install -e .
    ```

5. Create a Neo4J instance on the site or locally. Ensure that APOC is installed on your instance. Please make sure to allocate enough memory to Neo4J using the `neo4j.conf` file; we assume a dedicated device with at least 16GB of RAM.

6. Copy `.env.example` to `.env` in the root folder and fill in your values (`NEO4J_URI`, `NEO4J_USER`, `NEO4J_PASSWORD`, `NEO4J_DATABASE`). `.env` is gitignored (it's per-user and may hold credentials) -- `.env.example` is the tracked reference for which fields exist, so check it after pulling in case a new one was added. If you'll be using the `:FORMALIZES` review/classification tools in `scripts/export-tools/`, also set `NEO4J_DATABASES` (a comma-separated list of database names) -- see [scripts/export-tools/README.md](scripts/export-tools/README.md).

7. Get started with pre-built code in `scripts` or create your own using the `expmath_kg` module.

### Acknowledgments

We acknowledge the use of Claude Sonnet 4.5 for minor bugfixes and gpt-5.5-high for Cypher query development.