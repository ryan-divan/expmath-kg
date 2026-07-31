"""
Creates Neo4J LaTeX knowledge graph from source LaTeX files.

The LaTeX sources are preprocessed with latexpp first (resolving
\\input/\\include and expanding \\newcommand macros) so that a project split
across many files is dumped as one flat document; pass --no-preprocess to
feed the sources to latex-tree-dump exactly as they are.

Usage:
    python light_latex_kg_from_src.py [--no-preprocess] [--preprocess-dir <dir>] <tex_paths>
"""

import sys
import argparse
import os
import subprocess
import dotenv
import tempfile
import json
from pathlib import Path

import expmath_kg.latex_kg_light as latex_kg
from expmath_kg.preprocess import PreprocessError, preprocess_paths


# Anchored on the repo root rather than the working directory: preprocessing
# chdir()s the process while latexpp runs (see expmath_kg.preprocess), and
# these are dereferenced lazily by subprocess.run, so cwd-relative paths would
# be relying on that chdir being unwound. It also drops the unwritten rule
# that these scripts must be run from the repo root.
REPO_ROOT = Path(__file__).resolve().parents[2]
LATEX_TREE_DUMP_DIR = REPO_ROOT / "math-kg-tools" / "latex-tree-dump" / "target" / "release"

latex_tree_dump_executable = LATEX_TREE_DUMP_DIR / "latex-tree-dump"
latex_dump_merge_executable = LATEX_TREE_DUMP_DIR / "latex-dump-merge"
latex_kg_executable = LATEX_TREE_DUMP_DIR / "latex-kg"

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

def parse_args():
    parser = argparse.ArgumentParser(
        description="Build a light Neo4j LaTeX knowledge graph from LaTeX source files."
    )
    parser.add_argument("tex_paths", nargs="+", help="LaTeX file(s) to import")
    parser.add_argument("--no-preprocess", action="store_true",
                        help="Skip latexpp preprocessing and dump the sources as-is")
    parser.add_argument("--preprocess-dir", default=None,
                        help="Directory to write preprocessed LaTeX into "
                             "(default: <project root>/cleantex)")
    parser.add_argument("--database", required=True,
                        help="target Neo4j database, e.g. carleson")
    return parser.parse_args()

def preprocess(tex_paths, preprocess_dir):
    """
    Returns the preprocessed counterparts of `tex_paths`, aborting the run if
    any of them cannot be preprocessed.

    Falling back to the raw sources would not be a graceful degradation: an
    unflattened blueprint root dumps to a near-empty graph (tens of entities
    rather than tens of thousands) and would import without complaint, so a
    failure here has to stop the run before anything reaches Neo4j. Nothing
    has been written yet at this point, so aborting costs nothing.
    """
    if len(tex_paths) > 1:
        print("Note: preprocessing flattens \\input/\\include, so a project's root file "
              "on its own is usually enough. Passing the root and the files it includes "
              "will import their contents twice.")

    try:
        return preprocess_paths(tex_paths, preprocess_dir)
    except PreprocessError as e:
        print(f"Preprocessing failed: {e}", file=sys.stderr)
        print("Fix the LaTeX, or re-run with --no-preprocess to dump the sources as-is.",
              file=sys.stderr)
        raise SystemExit(1)

def dump_tex(tex_path):
    """Runs latex-tree-dump over one file and returns the parsed dump JSON."""
    dump = subprocess.run(
        [latex_tree_dump_executable, "-i", tex_path],
        capture_output=True,
        text=True,
        encoding="utf-8"
    )

    # A non-zero exit code is not on its own a failure here: latex-tree-dump
    # returns 1 if tree-sitter recorded an ERROR node anywhere in the file,
    # which a whole flattened project essentially always contains, while
    # still emitting a complete dump. The failure that does matter is an
    # empty dump, which would otherwise surface as a JSONDecodeError below.
    if dump.returncode != 0:
        print(f"latex-tree-dump reported parse errors in {tex_path} (exit code "
              f"{dump.returncode}); continuing with the dump it produced.")
        if dump.stderr:
            print("STDERR:")
            print(dump.stderr)

    if not dump.stdout.strip():
        print("latex-tree-dump produced no output")
        print("Command:", [str(latex_tree_dump_executable), "-i", str(tex_path)])
        print("Return code:", dump.returncode)
        print("STDERR:")
        print(dump.stderr)
        raise SystemExit(dump.returncode or 1)

    return json.loads(dump.stdout)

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
    args = parse_args()

    dotenv.load_dotenv()
    uri = os.environ["NEO4J_URI"]
    auth = (os.environ["NEO4J_USER"], os.environ["NEO4J_PASSWORD"])
    database = args.database

    tex_paths = args.tex_paths

    # Rebound once, before anything else looks at the list, so that every
    # later consumer -- the dump loop, root_file, and export/export_multi --
    # sees the same files. This matters beyond tidiness: latex_kg.export
    # reads the .tex it is given into a line array and the import Cypher
    # slices each entity's content out of it by the (line, col) span
    # latex-tree-dump measured. Dumping the preprocessed file but exporting
    # the raw one would put wrong text on every node, with no error raised.
    if not args.no_preprocess:
        print("Preprocessing LaTeX source files.")
        tex_paths = preprocess(tex_paths, args.preprocess_dir)

    dump_json_paths = []
    provenance_json_paths = []

    print("Generating LaTeX dump files from LaTeX source files.")
    for tex_path in tex_paths:
        dump_json = dump_tex(tex_path)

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
        latex_kg.export_multi(uri, auth, database, merged_kg_json_path, tex_paths, provenance_json_paths)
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
        latex_kg.export(uri, auth, database, kg_json_path, tex_paths[0], provenance_json_paths[0])

    print("Post-processing KG in Neo4j.")
    latex_kg.postprocess(uri, auth, database)

if __name__ == "__main__":
    main()
