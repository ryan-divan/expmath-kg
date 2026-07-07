"""
Creates Neo4J LaTeX knowledge graph from source LaTeX files.

Usage: 
    python light_latex_kg_from_src.py <tex_paths>
"""

import sys
import subprocess
import dotenv
import tempfile
import json

import expmath_kg.latex_kg_light as latex_kg

dotenv.load_dotenv()

AUTH = (dotenv.get_key(dotenv.find_dotenv(), "NEO4J_USER"), dotenv.get_key(dotenv.find_dotenv(), "NEO4J_PASSWORD"))
URI = dotenv.get_key(dotenv.find_dotenv(), "NEO4J_URI")
DATABASE = dotenv.get_key(dotenv.find_dotenv(), "NEO4J_DATABASE")

latex_tree_dump_executable = "./math-kg-tools/latex-tree-dump/target/release/latex-tree-dump"
tree_dump_merge_executable = "./math-kg-tools/latex-tree-dump/target/release/tree-dump-merge"
latex_kg_executable = "./math-kg-tools/latex-tree-dump/target/release/latex-kg"

def main():
    if len(sys.argv) < 2:
        print("Usage: python latex_kg_from_src.py <tex_paths>")
        sys.exit(1)

    tex_paths = sys.argv[1:]

    dump_json_paths = []
    kg_json_paths = []
    provenance_json_paths = []
    # TODO: Store provenance data from dump_json files, to be passed to latex_kg.export() to make a FILE node
    # We can track provenance by another type of edge

    print("Generating LaTeX dump files from LaTeX source files.")
    for tex_path in tex_paths:
        dump = subprocess.run(
            [latex_tree_dump_executable, "-i", tex_path],
            capture_output=True,
            text=True,
            encoding="utf-8"
        )

        if dump.returncode != 0:
            print("latex-tree-dump failed")
            print("Command:", [str(latex_tree_dump_executable), "-i", str(tex_path)])
            print("Return code:", dump.returncode)
            print("STDOUT:")
            print(dump.stdout)
            print("STDERR:")
            print(dump.stderr)

        dump_json = json.loads(dump.stdout)

        provenance_json = dump_json.get("provenance")

        with tempfile.NamedTemporaryFile(mode="w+", suffix=".json", delete=False) as temp_file:
            json.dump(dump_json, temp_file)
            temp_file.flush()
            dump_json_paths.append(temp_file.name)

        with tempfile.NamedTemporaryFile(mode="w+", suffix=".json", delete=False) as temp_file:
            json.dump(provenance_json, temp_file)
            temp_file.flush()
            provenance_json_paths.append(temp_file.name)

    print("Generating LaTeXKG JSON files from LaTeX dump files.")
    for dump_json_path in dump_json_paths:
        kg = subprocess.run(
            [latex_kg_executable,  "--inline-commands", dump_json_path],
            capture_output=True,
            text=True,
            encoding="utf-8"
        )

        if kg.returncode != 0:
            print("latex-kg failed")
            print("Command:", [str(latex_kg_executable), "--inline-commands", str(dump_json_path)])
            print("Return code:", kg.returncode)
            print("STDOUT:")
            print(kg.stdout)
            print("STDERR:")
            print(kg.stderr)
            raise SystemExit(kg.returncode)

        kg_json = json.loads(kg.stdout)
        
        new_entities = []
        
        for entity in kg_json.get("entities", []):
            if entity.get("kind") == "document" or entity.get("kind") == "section" or entity.get("kind") == "chapter" or entity.get("subkind") == "theorem" or entity.get("subkind") == "lemma" or entity.get("subkind") == "proposition" or entity.get("subkind") == "corollary" or entity.get("subkind") == "definition" or entity.get("subkind") == "axiom" or entity.get("subkind") == "lean" or entity.get("subkind") == "uses":
                new_entities.append(entity)

        kg_json["entities"] = new_entities

        new_rels = []
        
        for rel in kg_json.get("relations", []):
            if rel.get("kind") == "contains" or rel.get("kind") == "refers_to":
                new_rels.append(rel)

        kg_json["relations"] = new_rels

        with tempfile.NamedTemporaryFile(mode="w+", suffix=".json", delete=False) as temp_file:
            json.dump(kg_json, temp_file)
            temp_file.flush()
            kg_json_paths.append(temp_file.name)

    print("Generating KG in Neo4j from LaTeXKG JSON files.")
    for kg_json_path, tex_path, provenance_json_path in zip(kg_json_paths, tex_paths, provenance_json_paths):
        latex_kg.export(URI, AUTH, DATABASE, kg_json_path, tex_path, provenance_json_path)

    print("Post-processing KG in Neo4j.")
    latex_kg.postprocess(URI, AUTH, DATABASE)

if __name__ == "__main__":
    main()