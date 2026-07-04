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

def export(URI, AUTH, kg_json_path):
    with open("cypher/lean/lean_kg.cypher", "r", encoding="utf-8") as f:
        cypher_query = f.read()

    with open("cypher/lean/lean_postprocess.cypher", "r", encoding="utf-8") as f:
        postprocess_query = f.read()

    with open(kg_json_path, "r", encoding="utf-8") as f:
        json_input = json.load(f)
        parsed_data = json.loads(json.dumps(json_input))

    with GraphDatabase.driver(URI, auth=AUTH) as driver:
        with driver.session() as session:
            for constraint in CONSTRAINTS:
                session.run(constraint).consume()
                
            result = session.run(cypher_query, doc=parsed_data)
            print(result.single())
            print("Data inserted into Neo4j successfully.")

def postprocess(URI, AUTH):
    with open("cypher/lean/lean_postprocess.cypher", "r", encoding="utf-8") as f:
        postprocess_query = f.read()

    with GraphDatabase.driver(URI, auth=AUTH) as driver:
        with driver.session() as session:
            result = session.run(postprocess_query)
            print(result.single())
            print("Postprocessing completed successfully.")