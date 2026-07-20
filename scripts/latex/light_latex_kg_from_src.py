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
from pathlib import Path

import expmath_kg.latex_kg_light as latex_kg

dotenv.load_dotenv()

AUTH = (dotenv.get_key(dotenv.find_dotenv(), "NEO4J_USER"), dotenv.get_key(dotenv.find_dotenv(), "NEO4J_PASSWORD"))
URI = dotenv.get_key(dotenv.find_dotenv(), "NEO4J_URI")
DATABASE = dotenv.get_key(dotenv.find_dotenv(), "NEO4J_DATABASE")

latex_tree_dump_executable = "./math-kg-tools/latex-tree-dump/target/release/latex-tree-dump"
latex_dump_merge_executable = "./math-kg-tools/latex-tree-dump/target/release/latex-dump-merge"
latex_kg_executable = "./math-kg-tools/latex-tree-dump/target/release/latex-kg"

def run_or_die(cmd, tool_name):
    result = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8")

    if result.returncode != 0:
        print(f"{tool_name} failed")
        print("Command:", [str(c) for c in cmd])
        print("Return code:", result.returncode)
        print("STDOUT:")
        print(result.stdout)
        print("STDERR:")
        print(result.stderr)
        raise SystemExit(result.returncode)

    return result

# Keeps only the "contains"/"refers_to" relations that the light schema cares about.
def filter_light_relations(kg_json):
    # new_entities = []
    #
    # for entity in kg_json.get("entities", []):
    #     if entity.get("kind") == "document" or entity.get("kind") == "section" or entity.get("kind") == "chapter" or entity.get("subkind") == "theorem" or entity.get("subkind") == "lemma" or entity.get("subkind") == "proposition" or entity.get("subkind") == "corollary" or entity.get("subkind") == "definition" or entity.get("subkind") == "axiom" or entity.get("subkind") == "lean" or entity.get("subkind") == "uses":
    #         new_entities.append(entity)
    #
    # kg_json["entities"] = new_entities

    kg_json["relations"] = [
        rel for rel in kg_json.get("relations", [])
        if rel.get("kind") in ("contains", "refers_to")
    ]
    return kg_json

def main():
    if len(sys.argv) < 2:
        print("Usage: python light_latex_kg_from_src.py <tex_paths>")
        sys.exit(1)

    tex_paths = sys.argv[1:]

    dump_json_paths = []
    provenance_json_paths = []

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

    root_file = Path(tex_paths[0]).name

    if len(tex_paths) > 1:
        # Several files passed in at once: merge them (in the given order)
        # into a single project so that TeX counters (and computed_number)
        # carry over continuously across files instead of restarting at 1
        # in each one.
        print("Merging LaTeX dump files, in order, via latex-dump-merge.")
        with tempfile.NamedTemporaryFile(mode="w+", suffix=".json", delete=False) as temp_file:
            merged_dump_path = temp_file.name

        run_or_die(
            [latex_dump_merge_executable, "--output", merged_dump_path] + dump_json_paths,
            "latex-dump-merge",
        )

        print("Generating LaTeXKG JSON from merged LaTeX dump file.")
        kg = run_or_die(
            [latex_kg_executable, "--inline-commands", "--project-root-file", root_file, merged_dump_path],
            "latex-kg",
        )

        kg_json = filter_light_relations(json.loads(kg.stdout))

        with tempfile.NamedTemporaryFile(mode="w+", suffix=".json", delete=False) as temp_file:
            json.dump(kg_json, temp_file)
            temp_file.flush()
            merged_kg_json_path = temp_file.name

        print("Generating KG in Neo4j from merged LaTeXKG JSON file.")
        latex_kg.export_multi(URI, AUTH, DATABASE, merged_kg_json_path, tex_paths, provenance_json_paths)
    else:
        print("Generating LaTeXKG JSON file from LaTeX dump file.")
        kg = run_or_die(
            [latex_kg_executable, "--inline-commands", "--project-root-file", root_file, dump_json_paths[0]],
            "latex-kg",
        )

        kg_json = filter_light_relations(json.loads(kg.stdout))

        with tempfile.NamedTemporaryFile(mode="w+", suffix=".json", delete=False) as temp_file:
            json.dump(kg_json, temp_file)
            temp_file.flush()
            kg_json_path = temp_file.name

        print("Generating KG in Neo4j from LaTeXKG JSON file.")
        latex_kg.export(URI, AUTH, DATABASE, kg_json_path, tex_paths[0], provenance_json_paths[0])

    print("Post-processing KG in Neo4j.")
    latex_kg.postprocess(URI, AUTH, DATABASE)

if __name__ == "__main__":
    main()