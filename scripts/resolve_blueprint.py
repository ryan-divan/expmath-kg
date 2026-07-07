"""
Builds FORMALIZES edges from Lean statements to their corresponding LaTeX statements in the KG, 
given the original Lean and LaTeX data were constructed with a blueprint.

Usage: 
    python resolve_blueprint.py
"""

import sys
import dotenv

import expmath_kg.bipartite as bipartite

dotenv.load_dotenv()

URI = dotenv.get_key(dotenv.find_dotenv(), "NEO4J_URI")
AUTH = (dotenv.get_key(dotenv.find_dotenv(), "NEO4J_USER"),
        dotenv.get_key(dotenv.find_dotenv(), "NEO4J_PASSWORD"))
DATABASE = dotenv.get_key(dotenv.find_dotenv(), "NEO4J_DATABASE")

def main():
    bipartite.resolve_blueprint(URI, AUTH, DATABASE)

if __name__ == "__main__":
    main()