import json
from pathlib import Path
from neo4j import GraphDatabase

NEO4J_MIN_INT = -(2**63)
NEO4J_MAX_INT = 2**63 - 1

CONSTRAINTS = [
    """
    CREATE CONSTRAINT lean_module_name IF NOT EXISTS
    FOR (m:LeanModule) REQUIRE m.name IS UNIQUE;
    """,
    """
    CREATE CONSTRAINT lean_command_id IF NOT EXISTS
    FOR (c:LeanCommand) REQUIRE c.id IS UNIQUE;
    """,
    """
    CREATE CONSTRAINT lean_declaration_id IF NOT EXISTS
    FOR (d:LeanDeclaration) REQUIRE d.id IS UNIQUE;
    """,
    """
    CREATE CONSTRAINT external_declaration_key IF NOT EXISTS
    FOR (d:ExternalDeclaration) REQUIRE d.key IS UNIQUE;
    """,
    """
    CREATE CONSTRAINT lean_message_id IF NOT EXISTS
    FOR (m:LeanMessage) REQUIRE m.id IS UNIQUE;
    """,
    """
    CREATE INDEX lean_declaration_module_name IF NOT EXISTS
    FOR (d:LeanDeclaration) ON (d.module, d.name);
    """,
    """
    CREATE INDEX external_declaration_module_name IF NOT EXISTS
    FOR (d:ExternalDeclaration) ON (d.module, d.name);
    """
]

# Node-creation queries only need the current batch's own commands/declarations
# to already exist, so they can run one batch at a time.
NODE_CYPHER_FILES = [
    "01_module_command.cypher",
    "02_lean_declaration.cypher",
    "03_lean_message.cypher",
]

# Dependency-resolution queries MATCH LeanDeclaration nodes across the whole
# file (not just the current batch), so all NODE_CYPHER_FILES batches must
# finish first.
DEPENDENCY_CYPHER_FILES = [
    "04_declaration_dependency.cypher",
    "05_external_declaration.cypher",
]

# Number of commands sent as a single query parameter per transaction. Keeps
# peak memory (client-side JSON + Bolt serialization, server-side parameter
# buffering) bounded by batch size instead of by file size.
BATCH_SIZE = 500

POSTPROCESS_CYPHER_FILES = [
    "01_resolve_external.cypher",
    "02_clean_external.cypher",
    "03_clean_imports.cypher",
    "04_rebuild_imports.cypher",
    "05_resolve_imports.cypher"
]

MODULE_DIR = Path(__file__).resolve().parent
CYPHER_DIR = MODULE_DIR / "cypher"

def _make_neo4j_safe(obj):
    """
    Recursively rewrite values that Neo4j/Bolt cannot serialize, in place.
    Mutates dicts/lists rather than rebuilding them, so peak memory is the
    parsed JSON tree once, not twice.
    """
    if isinstance(obj, dict):
        for k, v in obj.items():
            if isinstance(v, int) and not isinstance(v, bool):
                if v < NEO4J_MIN_INT or v > NEO4J_MAX_INT:
                    obj[k] = str(v)
            elif isinstance(v, (dict, list)):
                _make_neo4j_safe(v)
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            if isinstance(v, int) and not isinstance(v, bool):
                if v < NEO4J_MIN_INT or v > NEO4J_MAX_INT:
                    obj[i] = str(v)
            elif isinstance(v, (dict, list)):
                _make_neo4j_safe(v)

def _batches(items, batch_size):
    for i in range(0, len(items), batch_size):
        yield items[i:i + batch_size]

def export(URI, AUTH, DATABASE, kg_json_path):
    node_queries = []
    for file in NODE_CYPHER_FILES:
        with open(CYPHER_DIR / "lean" / "import" / file, "r", encoding="utf-8") as f:
            node_queries.append(f.read())

    dependency_queries = []
    for file in DEPENDENCY_CYPHER_FILES:
        with open(CYPHER_DIR / "lean" / "import" / file, "r", encoding="utf-8") as f:
            dependency_queries.append(f.read())

    with open(kg_json_path, "r", encoding="utf-8") as f:
        parsed_data = json.load(f)
    _make_neo4j_safe(parsed_data)

    metadata = parsed_data.get("metadata", {})
    summary = parsed_data.get("summary", {})
    commands = parsed_data.get("commands", [])

    with GraphDatabase.driver(URI, auth=AUTH) as driver:
        with driver.session(database=DATABASE) as session:
            for constraint in CONSTRAINTS:
                session.run(constraint).consume()

            # Create module/command/declaration/message nodes one batch of
            # commands at a time.
            for batch in _batches(commands, BATCH_SIZE):
                batch_doc = {"metadata": metadata, "summary": summary, "commands": batch}
                for query in node_queries:
                    result = session.run(query, doc=batch_doc)
                    print(result.single())

            # Only once every declaration node for this file exists can
            # cross-batch dependency references resolve correctly.
            for batch in _batches(commands, BATCH_SIZE):
                batch_doc = {"metadata": metadata, "summary": summary, "commands": batch}
                for query in dependency_queries:
                    result = session.run(query, doc=batch_doc)
                    print(result.single())

            print("Data inserted into Neo4j successfully.")

def postprocess(URI, AUTH, DATABASE):
    postprocess_queries = []

    for file in POSTPROCESS_CYPHER_FILES:
        with open(CYPHER_DIR / "lean" / "postprocess" / file, "r", encoding="utf-8") as f:
            postprocess_queries.append(f.read())

    with GraphDatabase.driver(URI, auth=AUTH) as driver:
        with driver.session(database=DATABASE) as session:
            for query in postprocess_queries:
                result = session.run(query)
                print(result.single())
            print("Postprocessing completed successfully.")