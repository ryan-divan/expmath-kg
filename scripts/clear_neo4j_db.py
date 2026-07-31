"""Clear all nodes/relationships from a Neo4j database.

Usage:
    python scripts/clear_neo4j_db.py --database <db> [--batch-size 10000] [--yes]

The target database is a required argument -- this deletes everything in it, so
it must never come from an ambient .env that depends on the working directory.
Credentials (NEO4J_URI, NEO4J_USER, NEO4J_PASSWORD) still come from .env.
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
    parser.add_argument("--database", required=True,
                        help="target Neo4j database, e.g. carleson")
    args = parser.parse_args()

    load_dotenv()
    uri = os.environ["NEO4J_URI"]
    user = os.environ["NEO4J_USER"]
    password = os.environ["NEO4J_PASSWORD"]
    database = args.database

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
