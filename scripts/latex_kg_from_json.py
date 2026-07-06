import sys
import dotenv

import expmath_kg.latex_kg as latex_kg

dotenv.load_dotenv()

AUTH = (dotenv.get_key(dotenv.find_dotenv(), "NEO4J_USER"), dotenv.get_key(dotenv.find_dotenv(), "NEO4J_PASSWORD"))
URI = dotenv.get_key(dotenv.find_dotenv(), "NEO4J_URI")
DATABASE = dotenv.get_key(dotenv.find_dotenv(), "NEO4J_DATABASE")

def main():
    if len(sys.argv) < 3:
        print("Usage: python latex_kg_from_json.py --kg <kg_json_paths> --latex <tex_paths> --provenance <provenance_json_paths>")
        sys.exit(1)

    tex_paths = []
    kg_json_paths = []
    provenance_json_paths = []

    kg = False
    latex = False
    provenance = False

    for i in range(1, len(sys.argv)):
        if sys.argv[i] == "--kg":
           kg = True
           latex = False
           provenance = False
           continue
        elif sys.argv[i] == "--latex":
           latex = True
           kg = False
           provenance = False
           continue
        elif sys.argv[i] == "--provenance":
           provenance = True
           kg = False
           latex = False
           continue
        if kg:
            kg_json_paths.append(sys.argv[i])
        elif latex:
            tex_paths.append(sys.argv[i])
        elif provenance:
            provenance_json_paths.append(sys.argv[i])
    
    assert len(kg_json_paths) == len(tex_paths), "Number of kg_json_paths must match number of tex_paths"

    print("Generating KG in Neo4j from LaTeXKG JSON files.")
    for kg_json_path, tex_path, provenance_json_path in zip(kg_json_paths, tex_paths, provenance_json_paths):
        latex_kg.export(URI, AUTH, DATABASE, kg_json_path, tex_path, provenance_json_path)

    print("Post-processing KG in Neo4j.")
    latex_kg.postprocess(URI, AUTH, DATABASE)

if __name__ == "__main__":
    main()