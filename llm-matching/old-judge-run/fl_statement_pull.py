"""Pull FormalLanguageEntity.statement (and .content, for reference/fallback)
straight from Neo4j for all 7 matching/ project databases, keyed by
(module, name) so it joins directly onto matching/data/<project>.npz's own
lean_module/lean_name columns - same join key as fl_features_pull.py.

Supersedes lean_source.py's local-.lean-file regex scan as the primary
statement source: a.statement is elaborator-derived (not a regex guess),
covers all 7 projects at ~99%+ (including flt/localic-caratheodory, which
have no local checkout at all), and is already signature-only - no proof body
to truncate. Confirmed live (2026-08-05) that a.content/a.statement are NOT
NULL here, contradicting gda/analysis/lean_source.py's docstring (which found
them NULL for carleson/pfr on whatever snapshot it checked) - these databases
have evidently been re-ingested with a fixed extractor since then.

    python fl_statement_pull.py

Writes matching/data/fl_statements_all7proj_20260806.pkl:
    {npz_project_name: {(module, name): {"statement": str|None, "content": str|None}}}
"""
import os
import pickle
import sys
import time
from pathlib import Path

PROJECT_DB = {
    "brownian-motion": "brownian-motion",
    "carleson": "carleson",
    "ergodic-theory": "ergodic-theory",
    "flt": "flt-07-31-2026",
    "localic-caratheodory": "localic-caratheodory-07-31-2026",
    "pfr": "pfr",
    "sphere-eversion": "sphere-eversion",
}

OUT_PATH = Path(__file__).resolve().parent / "data" / "fl_statements_all7proj_20260806.pkl"

CYPHER = """
MATCH (a:FormalLanguageEntity)
RETURN a.module AS module, a.name AS name, a.statement AS statement, a.content AS content
"""


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def connect():
    try:
        import dotenv
    except ImportError:
        sys.exit("this script needs python-dotenv (pip install python-dotenv)")
    dotenv.load_dotenv()

    missing = [n for n in ("NEO4J_URI", "NEO4J_USER", "NEO4J_PASSWORD")
               if not os.environ.get(n)]
    if missing:
        sys.exit("missing Neo4j credential(s) in the environment or .env: "
                 + ", ".join(missing))
    try:
        from neo4j import GraphDatabase
    except ImportError:
        sys.exit("this script needs the neo4j driver (pip install neo4j)")
    return GraphDatabase.driver(os.environ["NEO4J_URI"],
                                auth=(os.environ["NEO4J_USER"],
                                      os.environ["NEO4J_PASSWORD"]))


def pull_project(driver, db_name):
    nodes = {}
    t0 = time.time()
    with driver.session(database=db_name) as session:
        for record in session.run(CYPHER):
            key = (record["module"] or "", record["name"] or "")
            nodes[key] = {"statement": record["statement"], "content": record["content"]}
    return nodes, time.time() - t0


def main():
    driver = connect()
    result = {}
    try:
        for npz_name, db_name in PROJECT_DB.items():
            log(f"pulling '{npz_name}' (db={db_name}) ...")
            nodes, elapsed = pull_project(driver, db_name)
            n_stmt = sum(1 for v in nodes.values() if v["statement"])
            log(f"  {len(nodes)} FL nodes, {n_stmt} with non-null statement "
                f"({n_stmt / len(nodes):.1%})  ({elapsed:.1f}s)")
            result[npz_name] = nodes
    finally:
        driver.close()

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(OUT_PATH, "wb") as f:
        pickle.dump(result, f)
    log(f"wrote {OUT_PATH} ({OUT_PATH.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
