"""
Export NaturalLanguageEntity-centered subgraphs from Neo4j as JSON.

A "subgraph" here = one NaturalLanguageEntity (NLE) plus every
FormalLanguageEntity (FLE) that FORMALIZES it (excluding trivial
groups of size 1), plus any DEPENDS_ON edges between LeanDeclarations
within that same FLE group, plus the full :CONTAINS subgraph rooted at
the NLE (e.g. surrounding sections/sub-statements).

Note: subgraphs are NOT guaranteed disjoint -- an FLE that formalizes
multiple NLEs will appear in more than one subgraph.

Reads connection details from a .env file (NEO4J_URI, NEO4J_USER,
NEO4J_PASSWORD, NEO4J_DATABASE) in the current working directory.

Requires: pip install neo4j python-dotenv
"""

import os
import json
from neo4j import GraphDatabase
from dotenv import load_dotenv

load_dotenv()  # looks for a .env file in the current directory (or a parent)

URI = os.environ["NEO4J_URI"]
USER = os.environ["NEO4J_USER"]
PASSWORD = os.environ["NEO4J_PASSWORD"]
DATABASE = os.environ["NEO4J_DATABASE"]

QUERY = """
MATCH (b:NaturalLanguageEntity)<-[:FORMALIZES]-(f:FormalLanguageEntity)
WITH b, collect(DISTINCT f) AS fs, count(DISTINCT f) AS groupSize
WHERE groupSize > 1
UNWIND fs AS f
MATCH (f)-[r:FORMALIZES]->(b)
WITH b, fs, collect(r) AS formalizesRels
OPTIONAL MATCH (x:LeanDeclaration)-[dep:DEPENDS_ON]->(y:LeanDeclaration)
  WHERE x IN fs AND y IN fs AND x <> y
WITH b, fs, formalizesRels, collect(DISTINCT dep) AS depRels
MATCH p = (b)-[:CONTAINS*0..]->(c)
WITH b, fs, formalizesRels, depRels, collect(p) AS containsPaths
WITH b, fs, formalizesRels, depRels,
     reduce(acc = [], path IN containsPaths | acc + nodes(path)) AS containsNodesRaw,
     reduce(acc = [], path IN containsPaths | acc + relationships(path)) AS containsRelsRaw
RETURN
  {id: elementId(b), labels: labels(b), properties: properties(b)} AS nle,
  [f IN fs | {id: elementId(f), labels: labels(f), properties: properties(f)}] AS fles,
  [r IN formalizesRels | {id: elementId(r), type: type(r), startId: elementId(startNode(r)), endId: elementId(endNode(r)), properties: properties(r)}] AS formalizes,
  [r IN depRels | {id: elementId(r), type: type(r), startId: elementId(startNode(r)), endId: elementId(endNode(r)), properties: properties(r)}] AS dependsOn,
  [n IN containsNodesRaw | {id: elementId(n), labels: labels(n), properties: properties(n)}] AS containsNodesRaw,
  [r IN containsRelsRaw | {id: elementId(r), type: type(r), startId: elementId(startNode(r)), endId: elementId(endNode(r)), properties: properties(r)}] AS containsRelsRaw
"""


def _dedupe_by_id(items, exclude_id=None):
    seen = set()
    deduped = []
    for item in items:
        if item["id"] == exclude_id or item["id"] in seen:
            continue
        seen.add(item["id"])
        deduped.append(item)
    return deduped


def fetch_subgraphs(driver):
    subgraphs = []
    with driver.session(database=DATABASE) as session:
        result = session.run(QUERY)
        for record in result:
            nle = record["nle"]
            subgraphs.append({
                "natural_language_entity": nle,
                "formal_language_entities": record["fles"],
                "formalizes_edges": record["formalizes"],
                "depends_on_edges": record["dependsOn"],
                # variable-length CONTAINS paths revisit shared prefixes, so
                # both lists come back with duplicates and need deduping here.
                "contains_nodes": _dedupe_by_id(record["containsNodesRaw"], exclude_id=nle["id"]),
                "contains_edges": _dedupe_by_id(record["containsRelsRaw"]),
            })
    return subgraphs


def main():
    driver = GraphDatabase.driver(URI, auth=(USER, PASSWORD))
    try:
        subgraphs = fetch_subgraphs(driver)
    finally:
        driver.close()

    out_dir = DATABASE
    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, "subgraphs.json")

    with open(out_path, "w") as f:
        json.dump(subgraphs, f, indent=2, default=str)

    print(f"Wrote {len(subgraphs)} subgraphs to {out_path}")


if __name__ == "__main__":
    main()
