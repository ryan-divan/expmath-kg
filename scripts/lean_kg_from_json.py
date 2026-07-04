import sys
import dotenv
from pathlib import Path

import expmath_kg.lean_kg as lean_kg

dotenv.load_dotenv()

AUTH = (dotenv.get_key(dotenv.find_dotenv(), "NEO4J_USER"), dotenv.get_key(dotenv.find_dotenv(), "NEO4J_PASSWORD"))
URI = dotenv.get_key(dotenv.find_dotenv(), "NEO4J_URI")
DATABASE = dotenv.get_key(dotenv.find_dotenv(), "NEO4J_DATABASE")

def main():
    if len(sys.argv) < 2:
        print("Usage: python lean_kg_from_json.py <kg_json_dir>")
        sys.exit(1)

    kg_json_dir = Path(sys.argv[1]).resolve()

    # TODO: Store provenance data and attach to each node in the KG (may  be passed to lean_kg.export())

    print("Generating KG in Neo4j from LeanKG JSON files.")
    for kg_json_path in kg_json_dir.rglob("*.json"):
        lean_kg.export(URI, AUTH, DATABASE, kg_json_path)

    lean_kg.postprocess(URI, AUTH, DATABASE)

if __name__ == "__main__":
    main()