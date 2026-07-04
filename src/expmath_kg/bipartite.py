from neo4j import GraphDatabase

CONSTRAINTS = [
    """
    CREATE INDEX lean_declaration_name IF NOT EXISTS
    FOR (d:LeanDeclaration)
    ON (d.name);
    """,
    """
    CREATE INDEX entity_labels IF NOT EXISTS
    FOR (e:Entity)
    ON (e.labels);
    """
]

def resolve_blueprint(URI, AUTH, DATABASE):
    with open("cypher/bipartite/resolve_blueprint.cypher") as f:
        cypher_query = f.read()

    with GraphDatabase.driver(URI, auth=AUTH) as driver:
        with driver.session(database=DATABASE) as session:
            for constraint in CONSTRAINTS:
                session.run(constraint).consume()
            result = session.run(cypher_query)
            print(result.single())
            print("Blueprint resolution completed successfully.")
            
