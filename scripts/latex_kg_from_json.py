import sys
import dotenv

import expmath_kg.latex_kg as latex_kg

dotenv.load_dotenv()

AUTH = (dotenv.get_key(dotenv.find_dotenv(), "NEO4J_USER"), dotenv.get_key(dotenv.find_dotenv(), "NEO4J_PASSWORD"))
URI = dotenv.get_key(dotenv.find_dotenv(), "NEO4J_URI")
DATABASE = dotenv.get_key(dotenv.find_dotenv(), "NEO4J_DATABASE")

def main():
    if len(sys.argv) < 3:
        print("Usage: python latex_kg_from_json.py --kg <kg_json_paths> --latex <tex_paths>")
        sys.exit(1)

    tex_paths = []
    kg_json_paths = []

    kg = False
    latex = False

    for i in range(1, len(sys.argv)):
        if sys.argv[i] == "--kg":
           kg = True
           latex = False
           continue
        elif sys.argv[i] == "--latex":
           latex = True
           kg = False
           continue
        if kg:
            kg_json_paths.append(sys.argv[i])
        elif latex:
            tex_paths.append(sys.argv[i])
    
    assert len(kg_json_paths) == len(tex_paths), "Number of kg_json_paths must match number of tex_paths"

    print("Generating KG in Neo4j from LaTeXKG JSON files.")
    for kg_json_path, tex_path in zip(kg_json_paths, tex_paths):
        latex_kg.export(URI, AUTH, DATABASE, kg_json_path, tex_path)

if __name__ == "__main__":
    main()