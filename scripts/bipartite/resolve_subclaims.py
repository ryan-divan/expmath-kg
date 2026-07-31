"""
Resolves subclaim relationships in the bipartite KG.

Usage:
    python resolve_subclaims.py --database <db>

The target database is a required argument, because it selects which graph gets
written. Credentials (NEO4J_URI, NEO4J_USER, NEO4J_PASSWORD) still come from .env.
"""

import argparse
import os

import dotenv

import expmath_kg.bipartite as bipartite


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--database", required=True,
                        help="target Neo4j database, e.g. carleson")
    args = parser.parse_args()

    dotenv.load_dotenv()
    uri = os.environ["NEO4J_URI"]
    auth = (os.environ["NEO4J_USER"], os.environ["NEO4J_PASSWORD"])

    bipartite.resolve_subclaims(uri, auth, args.database)


if __name__ == "__main__":
    main()
