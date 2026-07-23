"""Clear all nodes/relationships from the Neo4j database configured in .env.

Usage:
    python scripts/clear_neo4j_db.py [--batch-size 10000] [--yes]
"""

import argparse
import os
import sys

from dotenv import load_dotenv
from neo4j import GraphDatabase


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--batch-size", type=int, default=10000)
    parser.add_argument("--yes", action="store_true", help="Skip confirmation prompt")
    args = parser.parse_args()

    load_dotenv()
    uri = os.environ["NEO4J_URI"]
    user = os.environ["NEO4J_USER"]
    password = os.environ["NEO4J_PASSWORD"]
    database = os.environ["NEO4J_DATABASE"]

    if not args.yes:
        confirm = input(
            f"This will permanently delete ALL nodes and relationships in "
            f"database '{database}' at {uri}. Type the database name to confirm: "
        )
        if confirm != database:
            print("Aborted.")
            sys.exit(1)

    driver = GraphDatabase.driver(uri, auth=(user, password))
    try:
        with driver.session(database=database) as session:
            total_deleted = 0
            while True:
                result = session.run(
                    """
                    MATCH (n)
                    WITH n LIMIT $batch_size
                    DETACH DELETE n
                    RETURN count(n) AS deleted
                    """,
                    batch_size=args.batch_size,
                )
                deleted = result.single()["deleted"]
                total_deleted += deleted
                print(f"Deleted {deleted} nodes (total {total_deleted})")
                if deleted == 0:
                    break
        print(f"Done. Database '{database}' cleared, {total_deleted} nodes removed.")
    finally:
        driver.close()


if __name__ == "__main__":
    main()
