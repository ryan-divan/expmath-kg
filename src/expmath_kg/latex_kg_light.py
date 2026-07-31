import json
from pathlib import Path
from neo4j import GraphDatabase

# Shared with the full KG rather than duplicated (as with the entity cypher
# below); see expmath_kg.latex_kg for why the check exists.
from expmath_kg.latex_kg import check_source_matches_provenance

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
    CREATE CONSTRAINT unresolved_label IF NOT EXISTS
    FOR (n:UnresolvedLabel)
    REQUIRE n.label IS UNIQUE;
    """
]

# Entity creation is identical between the full and light KGs, so it's a
# single shared cypher file (see expmath_kg.latex_kg).
ENTITY_CYPHER_FILE = "entities.cypher"
ENTITY_CYPHER_FILE_MERGED = "entities_merged.cypher"

RELATIONS_CYPHER_FILE = "latex_relations_light.cypher"
RELATIONS_CYPHER_FILE_MERGED = "latex_relations_light_merged.cypher"

POSTPROCESS_CYPHER_FILES = [
    "latex_relabel.cypher"
]

# Number of entities sent as a single query parameter per transaction. Entity
# objects (labels, spans, subkind, content) are the bulk of a LaTeX KG-JSON
# file, so batching them keeps peak memory bounded by batch size instead of
# by file size; relations/dangling-refs are cheap {from, to, kind} triples by
# comparison and are sent in one shot.
ENTITY_BATCH_SIZE = 500

MODULE_DIR = Path(__file__).resolve().parent
CYPHER_DIR = MODULE_DIR / "cypher"

def _batches(items, batch_size):
    for i in range(0, len(items), batch_size):
        yield items[i:i + batch_size]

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
def export(URI, AUTH, DATABASE, kg_json_path, tex_path, provenance_json_path):
    with open(CYPHER_DIR / "latex" / "import" / ENTITY_CYPHER_FILE, "r", encoding="utf-8") as f:
        entity_query = f.read()

    with open(CYPHER_DIR / "latex" / "import" / "light" / RELATIONS_CYPHER_FILE, "r", encoding="utf-8") as f:
        relations_query = f.read()

    with open(kg_json_path, "r", encoding="utf-8") as f:
        parsed_data = json.load(f)

    with open(tex_path, "r", encoding="utf-8") as f:
        tex = f.read().splitlines()

    with open(provenance_json_path, "r", encoding="utf-8") as f:
        provenance_data = json.load(f)

    check_source_matches_provenance(tex_path, provenance_data)

    entities = parsed_data.get("entities", [])
    relations = parsed_data.get("relations", [])
    dangling_refs = parsed_data.get("dangling_refs", [])
    entity_ids = [e["id"] for e in entities]

    with GraphDatabase.driver(URI, auth=AUTH) as driver:
        with driver.session(database=DATABASE) as session:
            for constraint in CONSTRAINTS:
                session.run(constraint).consume()

            # RawEntity/Entity node creation, one batch of entities at a time.
            for batch in _batches(entities, ENTITY_BATCH_SIZE):
                result = session.run(entity_query, entities=batch, keepKinds=KEEP_KINDS, tex=tex)
                print(result.single())

            # Relations/dangling-refs/ids are cheap even in full, so this
            # runs once, after every entity node exists.
            result = session.run(
                relations_query,
                relations=relations,
                danglingRefs=dangling_refs,
                keepKinds=KEEP_KINDS,
                provenance=provenance_data,
                entityIds=entity_ids,
            )
            print(result.single())
            print("Data inserted into Neo4j successfully.")

# Imports a single KG JSON built from a latex-dump-merge bundle of several
# source files (produced with `latex-kg --project-root-file <root file>` on
# the merged dump). tex_paths/provenance_json_paths must be given in the same
# order the files were passed to latex-dump-merge.
def export_multi(URI, AUTH, DATABASE, kg_json_path, tex_paths, provenance_json_paths):
    with open(CYPHER_DIR / "latex" / "import" / ENTITY_CYPHER_FILE_MERGED, "r", encoding="utf-8") as f:
        entity_query = f.read()

    with open(CYPHER_DIR / "latex" / "import" / "light" / RELATIONS_CYPHER_FILE_MERGED, "r", encoding="utf-8") as f:
        relations_query = f.read()

    with open(kg_json_path, "r", encoding="utf-8") as f:
        parsed_data = json.load(f)

    tex_by_ns = {}
    provenance_list = []
    for tex_path, provenance_json_path in zip(tex_paths, provenance_json_paths):
        with open(provenance_json_path, "r", encoding="utf-8") as f:
            provenance_data = json.load(f)

        ns = provenance_data["hash"][:12]
        provenance_data["ns"] = ns
        provenance_list.append(provenance_data)

        check_source_matches_provenance(tex_path, provenance_data)

        with open(tex_path, "r", encoding="utf-8") as f:
            tex_by_ns[ns] = f.read().splitlines()

    entities = parsed_data.get("entities", [])
    relations = parsed_data.get("relations", [])
    dangling_refs = parsed_data.get("dangling_refs", [])
    entity_ids = [e["id"] for e in entities]

    with GraphDatabase.driver(URI, auth=AUTH) as driver:
        with driver.session(database=DATABASE) as session:
            for constraint in CONSTRAINTS:
                session.run(constraint).consume()

            # RawEntity/Entity node creation, one batch of entities at a time.
            for batch in _batches(entities, ENTITY_BATCH_SIZE):
                result = session.run(entity_query, entities=batch, keepKinds=KEEP_KINDS, texByNs=tex_by_ns)
                print(result.single())

            # Relations/dangling-refs/ids are cheap even in full, so this
            # runs once, after every entity node exists.
            result = session.run(
                relations_query,
                relations=relations,
                danglingRefs=dangling_refs,
                keepKinds=KEEP_KINDS,
                provenance=provenance_list,
                entityIds=entity_ids,
            )
            print(result.single())
            print("Data inserted into Neo4j successfully.")

def postprocess(URI, AUTH, DATABASE):
    postprocess_queries = []

    for file in POSTPROCESS_CYPHER_FILES:
        with open(CYPHER_DIR / "latex" / "postprocess" / file, "r", encoding="utf-8") as f:
            postprocess_queries.append(f.read())    

    with GraphDatabase.driver(URI, auth=AUTH) as driver:
        with driver.session(database=DATABASE) as session:
            for query in postprocess_queries:
                result = session.run(query)
                print(result.single())
            print("Post-processing completed successfully.")