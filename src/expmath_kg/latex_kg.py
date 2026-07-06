import json
from pathlib import Path
from neo4j import GraphDatabase

KEEP_KINDS = ["environment", "math_environment", "section", "document"]

CONSTRAINTS = [
    """
    CREATE CONSTRAINT raw_entity_id IF NOT EXISTS
    FOR (n:RawEntity)
    REQUIRE n.id IS UNIQUE;
    """,
    """
    CREATE CONSTRAINT entity_id IF NOT EXISTS
    FOR (n:Entity)
    REQUIRE n.id IS UNIQUE;
    """,
    """
    CREATE CONSTRAINT citation_id IF NOT EXISTS
    FOR (n:Citation)
    REQUIRE n.id IS UNIQUE;
    """,
    """
    CREATE CONSTRAINT unresolved_label IF NOT EXISTS
    FOR (n:UnresolvedLabel)
    REQUIRE n.label IS UNIQUE;
    """
]

IMPORT_CYPHER_FILES = [
    "latex_import.cypher"
]

MODULE_DIR = Path(__file__).resolve().parent
CYPHER_DIR = MODULE_DIR / "cypher"

# TODO: Add provenance tracking, expecting an input provenance of the form:
# "provenance": 
# {
#   "input": "/Users/ryan/Desktop/math-kg-tools/latex-tree-dump/tex/ch1.tex",
#   "filename": "ch1.tex",
#   "hash": "b494b7b6010ac9d9323954cd37bfa49c4c57e6986766c70781c5074504df8e67",
#   "hash_algo": "sha256", 
#   "read_at": "2026-06-24T21:04:23.682569Z", 
#   "tool":
#     { 
#       "name": "latex-tree-dump",
#       "version": "0.1.0" 
#     }
# }
def export(URI, AUTH, DATABASE, kg_json_path, tex_path):
    import_queries = []

    for file in IMPORT_CYPHER_FILES:
        with open(CYPHER_DIR / "latex" / "import" / file, "r", encoding="utf-8") as f:
            import_queries.append(f.read())

    with open(kg_json_path, "r", encoding="utf-8") as f:
        parsed_data = json.load(f)

    with open(tex_path, "r", encoding="utf-8") as f:
        tex = f.read().splitlines()

    with GraphDatabase.driver(URI, auth=AUTH) as driver:
        with driver.session(database=DATABASE) as session:
            for constraint in CONSTRAINTS:
                session.run(constraint).consume()

            for query in import_queries:
                result = session.run(query, doc=parsed_data, keepKinds=KEEP_KINDS, tex=tex)
                print(result.single())
            print("Data inserted into Neo4j successfully.")