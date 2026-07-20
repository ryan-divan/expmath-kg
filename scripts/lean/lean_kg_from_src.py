"""
Creates Neo4J Lean knowledge graph from a raw Lean source directory, with a compiled project.

Usage: 
    python lean_kg_from_src.py <lean_project_dir> <lean_root_dir>
"""

import sys
import subprocess
import dotenv
import tempfile
from pathlib import Path

import expmath_kg.lean_kg as lean_kg

dotenv.load_dotenv()

AUTH = (dotenv.get_key(dotenv.find_dotenv(), "NEO4J_USER"), dotenv.get_key(dotenv.find_dotenv(), "NEO4J_PASSWORD"))
URI = dotenv.get_key(dotenv.find_dotenv(), "NEO4J_URI")
DATABASE = dotenv.get_key(dotenv.find_dotenv(), "NEO4J_DATABASE")

lean_kg_dir = Path("math-kg-tools/lean-kg/v4.29.0-rc6").resolve()
lean_kg_executable = lean_kg_dir / "batch_runner.sh"

def main():
    if len(sys.argv) < 3:
        print("Usage: python lean_kg_from_src.py <lean_project_dir> <lean_root_dir> <optional:delete_dir>")
        sys.exit(1)

    project_dir = Path(sys.argv[1]).resolve()
    root_dir = Path(sys.argv[2]).resolve()
    # for debugging
    delete_dir = True
    if len(sys.argv) > 3 and sys.argv[3].lower() == "false":
        delete_dir = False
    kg_json_paths = []

    # TODO: Enrich the provenance data stored in the modules, add a provenance-type edge instead of just contains
    # for LeanModule -> LeanDeclaration or LeanModule -> LeanCommand

    with tempfile.TemporaryDirectory(delete=delete_dir) as temp_dir:
        print("Generating LeanKG JSON files from Lean project.")
        if not delete_dir:
            print("Output directory:", temp_dir)
        output = subprocess.run(
            [lean_kg_executable, "--project", project_dir, "--root", root_dir, "--outdir", temp_dir],
            text=True,
            capture_output=True,
            cwd=lean_kg_dir,
            encoding="utf-8"
        )

        if output.returncode != 0:
            print("lean-kg failed")
            print("Command:", [str(lean_kg_executable), "--project", project_dir, "--root", root_dir, "--outdir", temp_dir])
            print("Return code:", output.returncode)
            print("STDOUT:")
            print(output.stdout)
            print("STDERR:")
            print(output.stderr)

        target_dir = Path(temp_dir)

        print("Generating KG in Neo4j from LeanKG JSON files.")
        for kg_json_path in target_dir.rglob("*.json"):
            lean_kg.export(URI, AUTH, DATABASE, kg_json_path)

    lean_kg.postprocess(URI, AUTH, DATABASE)

if __name__ == "__main__":
    main()