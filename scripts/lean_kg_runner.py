import sys
import subprocess
import dotenv
import tempfile
import json
from pathlib import Path

import expmath_kg.lean_kg as lean_kg

dotenv.load_dotenv()

AUTH = (dotenv.get_key(dotenv.find_dotenv(), "NEO4J_USER"), dotenv.get_key(dotenv.find_dotenv(), "NEO4J_PASSWORD"))
URI = dotenv.get_key(dotenv.find_dotenv(), "NEO4J_URI")

lean_kg_dir = Path("tools/lean-kg").resolve()
lean_kg_executable = lean_kg_dir / "batch_runner.sh"

def main():
    if len(sys.argv) < 3:
        print("Usage: python lean-kg-runner.py <lean_project_dir> <lean_root_dir> <optional:delete_dir>")
        sys.exit(1)

    project_dir = Path(sys.argv[1]).resolve()
    root_dir = Path(sys.argv[2]).resolve()
    # for debugging
    delete_dir = True
    if len(sys.argv) > 3 and sys.argv[3].lower() == "false":
        delete_dir = False
    kg_json_paths = []

    # TODO: Store provenance data and attach to each node in the KG (may  be passed to lean_kg.export())

    with tempfile.TemporaryDirectory(delete=delete_dir) as temp_dir:
        output = subprocess.run(
            [lean_kg_executable, "--project", project_dir, "--root", root_dir, "--outdir", temp_dir],
            text=True,
            capture_output=True,
            cwd=lean_kg_dir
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

        for kg_json_path in target_dir.glob("*.json"):
            lean_kg.export(URI, AUTH, kg_json_path)

    lean_kg.postprocess(URI, AUTH)

if __name__ == "__main__":
    main()