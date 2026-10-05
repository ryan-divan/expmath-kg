# expmath-kg

This repo contains a Python module and accompanying scripts for bipartite knowledge graph construction from LaTeX and Lean. This is a part of DARPA's expMath program at UCLA, with further work from LLNL.

###  File Structure

```
.
├── math-kg-tools
│   ├── latex-tree-dump/
│   ├── lean-kg/
├── scripts
│   ├── latex/
│   │   ├── latex_kg_from_json.py
│   │   ├── latex_kg_from_src.py
│   │   └── light_latex_kg_from_src.py
│   ├── lean/
│   ├── preprocess/
│   │   └── preprocess.py
│   └── resolve_blueprint.py
├── src/expmath_kg
│   ├── cypher/
│   │   ├── bipartite/
│   │   ├── latex/
│   │   └── lean/
│   ├── __init__.py
│   ├── bipartite.py
│   ├── latex_kg.py
│   ├── lean_kg.py
│   ├── lppconfig.yml
│   └── preprocess.py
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

6. Populate a .env file in the root folder with the fields `NEO4J_URI`, `NEO4J_USER`, `NEO4J_PASSWORD`, `NEO4J_DATABASE` populated.

7. Get started with pre-built code in `scripts` or create your own using the `expmath_kg` module.

### Building a LaTeX KG

Point the pipeline at a project's root `.tex` file:

```
python scripts/latex/latex_kg_from_src.py projects/carleson-master/blueprint/src/print.tex
```

The sources are preprocessed with [latexpp](https://github.com/phfaist/latexpp)
first: `\input`/`\include` are resolved and `\newcommand`/`\newenvironment`
macros are expanded, so the whole project is dumped as one flat document.
This is not an optional tidy-up — `latex-tree-dump` parses a single file and
does not follow `\input`, so without it a blueprint root imports as little
more than its wrapper (on `carleson-master`, 89 entities instead of 13,729).

Because preprocessing flattens the project, passing the root file on its own
is usually all you need; passing the root *and* the files it includes imports
their contents twice.

The flattened document is written to `<project>/cleantex/<name>.tex` and kept,
because it — not the original source — is the file entity line/column spans
are measured against. Useful flags:

| Flag | Effect |
|------|--------|
| `--no-preprocess`   | Dump the sources exactly as they are (the pre-integration behaviour) |
| `--preprocess-dir`  | Write the flattened LaTeX somewhere other than `<project>/cleantex` |

If a project can't be preprocessed, the run stops before anything reaches
Neo4j rather than quietly importing the unflattened source.

To preprocess without building a KG — to inspect the flattened document, or to
check whether a project preprocesses at all — run the step on its own:

```
python scripts/preprocess/preprocess.py projects/carleson-master/blueprint/src/print.tex
```

Which latexpp fixes run, and in what order, is set in
`src/expmath_kg/lppconfig.yml`.

### Blueprint reconstruction (NL-FL matching)

The paper's results, all evaluated leave-one-project-out over the six
blueprint projects, with the scripts that produce each row:
[`results/paper_table1_lopo_2026-10-04.md`](results/paper_table1_lopo_2026-10-04.md).

| Method | Entry point |
|---|---|
| Lean Finder cosine baseline | `scripts/blueprint_generation/baselines/cosine_threshold_lopo.py` |
| Deterministic pipeline (GBM + Hungarian + second slot) | `scripts/blueprint_generation/gbm_v2/hungarian_match_a.py` |
| LLM judge baseline | `llm-matching/baselines/run_judge_opus55.py` |
| Hybrid pipeline (GBM triage + LLM) | `hybrid_pipeline/nested_triage.py`, then `hybrid_pipeline/run_nested_opus55.py` |
| Transfer to Tao's *Analysis I* | `hybrid_pipeline/tao_transfer.py` |

LLM steps call Claude on Vertex AI (`GOOGLE_CLOUD_PROJECT` in `.env`). See
`hybrid_pipeline/README.md` for details.

### Acknowledgments

We acknowledge the use of Claude Sonnet 4.5 for minor bugfixes and gpt-5.5-high for Cypher query development.