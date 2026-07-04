import json
from neo4j import GraphDatabase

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

import_queries = []
postprocess_queries = []

for file in IMPORT_CYPHER_FILES:
    with open(f"cypher/lean/import/{file}", "r", encoding="utf-8") as f:
        import_queries.append(f.read())

for file in POSTPROCESS_CYPHER_FILES:
    with open(f"cypher/lean/postprocess/{file}", "r", encoding="utf-8") as f:
        postprocess_queries.append(f.read())


def export(URI, AUTH, DATABASE, kg_json_path):
    with open(kg_json_path, "r", encoding="utf-8") as f:
        json_input = json.load(f)
        parsed_data = json.loads(json.dumps(json_input))

    with GraphDatabase.driver(URI, auth=AUTH) as driver:
        with driver.session(database=DATABASE) as session:
            for constraint in CONSTRAINTS:
                session.run(constraint).consume()
            for query in import_queries:
                result = session.run(query, doc=parsed_data)
                print(result.single())
            print("Data inserted into Neo4j successfully.")

def postprocess(URI, AUTH, DATABASE):
    with GraphDatabase.driver(URI, auth=AUTH) as driver:
        with driver.session(database=DATABASE) as session:
            for query in postprocess_queries:
                result = session.run(query)
                print(result.single())
            print("Postprocessing completed successfully.")