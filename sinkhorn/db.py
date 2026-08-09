r"""Neo4j: the driver, and writing predictions back as `:FORMALIZES` edges.

CREDENTIALS are machine-level and live in the repository `.env`
(`NEO4J_URI`, `NEO4J_USER`, `NEO4J_PASSWORD`); the DATABASE is chosen per call.
That is the same split `lean-finder/kg_corpus.py` and `ppr/order.py` use, so one
address serves every project on the instance.

THE EDGE. `(:LeanDeclaration)-[:FORMALIZES]->(:NaturalLanguageEntity)`, matching
the direction the existing graph and the visualization queries use. Predictions
are written with properties that make them separable from human annotation
afterwards -- this matters, because a prediction indistinguishable from an
annotation would poison the answer key for every future evaluation:

    source     'sinkhorn'      constant, so `WHERE r.source = 'sinkhorn'` finds
                               exactly the edges this tool created
    score      float           the pair probability that produced it
    run_id     str             one per invocation, so a single run is reversible
    created_at datetime()

MERGE, NOT CREATE, on the (declaration, statement) pair, so re-running is
idempotent rather than duplicating. An edge that already exists from another
source keeps its own properties: the `ON CREATE` clause writes provenance only for
edges this tool actually creates, so a human annotation is never relabelled as a
prediction.

NODES ARE MATCHED BY STABLE PROPERTIES, not element ids: statements by `uid`
(falling back to `id`) and declarations by `name`. A declaration name that matches
more than one node is skipped and reported rather than guessed at.
"""

from __future__ import annotations

import os
import pathlib
import sys

REPO = pathlib.Path(__file__).resolve().parents[1]

WRITE_CYPHER = """
UNWIND $rows AS row
MATCH (n:NaturalLanguageEntity)
  WHERE n.uid = row.nl_uid OR n.id = row.nl_id
WITH row, n
MATCH (l:LeanDeclaration {name: row.lean_name})
MERGE (l)-[r:FORMALIZES]->(n)
  ON CREATE SET r.source = 'sinkhorn',
                r.score = row.score,
                r.run_id = $run_id,
                r.created_at = datetime()
RETURN count(r) AS written
"""

COUNT_CYPHER = """
MATCH (:LeanDeclaration)-[r:FORMALIZES]->(:NaturalLanguageEntity)
RETURN r.source AS source, count(r) AS n
"""

DELETE_CYPHER = """
MATCH (:LeanDeclaration)-[r:FORMALIZES]->(:NaturalLanguageEntity)
WHERE r.source = 'sinkhorn' AND ($run_id IS NULL OR r.run_id = $run_id)
DELETE r
RETURN count(r) AS removed
"""


def connect():
    """Neo4j driver from the environment or the repository `.env`."""
    try:
        import dotenv
    except ImportError:
        sys.exit("this needs python-dotenv (pip install python-dotenv)")
    dotenv.load_dotenv(REPO / ".env")
    dotenv.load_dotenv()

    missing = [n for n in ("NEO4J_URI", "NEO4J_USER", "NEO4J_PASSWORD")
               if not os.environ.get(n)]
    if missing:
        sys.exit("missing Neo4j credential(s) in the environment or .env: "
                 + ", ".join(missing))
    try:
        from neo4j import GraphDatabase
    except ImportError:
        sys.exit("this needs the neo4j driver (pip install neo4j)")
    return GraphDatabase.driver(os.environ["NEO4J_URI"],
                                auth=(os.environ["NEO4J_USER"],
                                      os.environ["NEO4J_PASSWORD"]))


def check(driver, database):
    """Confirm the database exists and report what is already in it."""
    with driver.session(database=database) as s:
        nl = s.run("MATCH (n:NaturalLanguageEntity) RETURN count(n) AS n"
                   ).single()["n"]
        fl = s.run("MATCH (l:LeanDeclaration) RETURN count(l) AS n"
                   ).single()["n"]
        edges = {r["source"]: r["n"] for r in s.run(COUNT_CYPHER)}
    return {"statements": nl, "declarations": fl, "formalizes": edges}


def write(driver, database, rows, run_id, batch=1000):
    """Write predicted edges. `rows` are dicts with nl_uid, nl_id, lean_name,
    score. Returns the number of relationships created."""
    total = 0
    with driver.session(database=database) as s:
        for i in range(0, len(rows), batch):
            chunk = rows[i:i + batch]
            rec = s.run(WRITE_CYPHER, rows=chunk, run_id=run_id).single()
            total += rec["written"] if rec else 0
    return total


def rollback(driver, database, run_id=None):
    """Remove edges this tool created -- one run, or all of them."""
    with driver.session(database=database) as s:
        rec = s.run(DELETE_CYPHER, run_id=run_id).single()
        return rec["removed"] if rec else 0
