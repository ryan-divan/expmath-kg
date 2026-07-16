"""
Usage: 
    python resolve_subclaims.py
"""
import dotenv

import expmath_kg.bipartite as bipartite

dotenv.load_dotenv()

URI = dotenv.get_key(dotenv.find_dotenv(), "NEO4J_URI")
AUTH = (dotenv.get_key(dotenv.find_dotenv(), "NEO4J_USER"),
        dotenv.get_key(dotenv.find_dotenv(), "NEO4J_PASSWORD"))
DATABASE = dotenv.get_key(dotenv.find_dotenv(), "NEO4J_DATABASE")

def main():
    bipartite.resolve_subclaims(URI, AUTH, DATABASE)

if __name__ == "__main__":
    main()