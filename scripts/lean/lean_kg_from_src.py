"""
Creates Neo4J Lean knowledge graph from a raw Lean source directory, with a compiled project.

Usage:
    python lean_kg_from_src.py --database <db> <lean_project_dir> <lean_root_dir>

The target database is a required argument, because it selects which graph gets
written. Credentials (NEO4J_URI, NEO4J_USER, NEO4J_PASSWORD) still come from .env.
"""

import argparse
import os
import subprocess
import tempfile
from pathlib import Path

import dotenv

import expmath_kg.lean_kg as lean_kg

lean_kg_dir = Path("math-kg-tools/lean-kg/v4.29.0-rc6").resolve()
lean_kg_executable = lean_kg_dir / "batch_runner.sh"

def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("lean_project_dir")
    parser.add_argument("lean_root_dir")
    parser.add_argument("--keep-temp-dir", action="store_true",
                        help="keep the lean-kg output directory, for debugging")
    parser.add_argument("--database", required=True,
                        help="target Neo4j database, e.g. carleson")
    args = parser.parse_args()

    dotenv.load_dotenv()
    uri = os.environ["NEO4J_URI"]
    auth = (os.environ["NEO4J_USER"], os.environ["NEO4J_PASSWORD"])
    database = args.database
    project_dir = Path(args.lean_project_dir).resolve()
    root_dir = Path(args.lean_root_dir).resolve()
    delete_dir = not args.keep_temp_dir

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

        print(f"Generating KG in Neo4j database '{database}' from LeanKG JSON files.")
        for kg_json_path in target_dir.rglob("*.json"):
            lean_kg.export(uri, auth, database, kg_json_path)

    lean_kg.postprocess(uri, auth, database)

if __name__ == "__main__":
    main()