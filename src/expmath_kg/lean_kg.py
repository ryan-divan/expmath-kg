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

IMPORT_CYPHER_FILES = [
    "01_module_command.cypher",
    "02_lean_declaration.cypher",
    "03_lean_message.cypher",
    "04_declaration_dependency.cypher",
    "05_external_declaration.cypher",
]

POSTPROCESS_CYPHER_FILES = [
    "01_resolve_external.cypher",
    "02_clean_external.cypher",
    "03_clean_imports.cypher",
    "04_rebuild_imports.cypher",
    "05_resolve_imports.cypher"
]

MODULE_DIR = Path(__file__).resolve().parent
CYPHER_DIR = MODULE_DIR / "cypher"

def export(URI, AUTH, DATABASE, kg_json_path):
    def make_neo4j_safe(obj):
        """
        Recursively convert values that Neo4j/Bolt cannot serialize.
        """
        if isinstance(obj, bool):
            return obj

        if isinstance(obj, int):
            if obj < NEO4J_MIN_INT or obj > NEO4J_MAX_INT:
                return str(obj)
            return obj

        if isinstance(obj, list):
            return [make_neo4j_safe(x) for x in obj]

        if isinstance(obj, dict):
            return {k: make_neo4j_safe(v) for k, v in obj.items()}

        return obj
    
    import_queries = []

    for file in IMPORT_CYPHER_FILES:
        with open(CYPHER_DIR / "lean" / "import" / file, "r", encoding="utf-8") as f:
            import_queries.append(f.read())
    
    with open(kg_json_path, "r", encoding="utf-8") as f:
        parsed_data = make_neo4j_safe(json.load(f))

    with GraphDatabase.driver(URI, auth=AUTH) as driver:
        with driver.session(database=DATABASE) as session:
            for constraint in CONSTRAINTS:
                session.run(constraint).consume()
            for query in import_queries:
                result = session.run(query, doc=parsed_data)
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