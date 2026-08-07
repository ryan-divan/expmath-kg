"""
Empirically checks the claim from the previous discussion: every citation
edge (module A has a declaration citing a declaration in module B) should be
backed by *some* import path from A to B (direct or transitive) -- Lean
can't resolve a name unless its defining module is imported. Verifies this
directly rather than asserting it.

Method per project:
  1. Parse the raw import DAG from each .lean file's `import`/`public
     import` statements (module metadata has no explicit imports field --
     checked directly against the extractor JSON, only source file paths).
  2. Build the citation DAG at module granularity from dependency_refs
     (reusing lean_source_features.py), restricted to project-LOCAL edges
     only (both sides must be one of this project's own modules -- Mathlib
     isn't part of the local import graph we can check against).
  3. Take the transitive closure of the import DAG (BFS reachability from
     every module).
  4. For every local citation edge (A,B), A!=B, check whether B is
     reachable from A in the import closure. Report match rate + any
     violations (which would indicate either a parsing bug here, or a real
     Lean mechanism not accounted for, e.g. re-exports).
"""

from __future__ import annotations

import sys as _sys, pathlib as _pathlib
_sys.path.insert(0, str(_pathlib.Path(__file__).resolve().parent.parent))
import _pathsetup  # noqa: F401

import glob
import re
from collections import defaultdict
from pathlib import Path

import ijson

from lean_source_features import PROJECT_MAP, load_project_declarations
from npz_io import PROJECTS, REPO_ROOT

LEAN_PROJECTS_DIR = REPO_ROOT / "lean-projects"
IMPORT_RE = re.compile(r"^\s*(?:public\s+|private\s+|meta\s+)*import\s+([\w.]+)", re.MULTILINE)


def read_metadata_field(fp, field):
    with open(fp, "rb") as f:
        return next(ijson.items(f, f"metadata.{field}"), None)


def parse_import_graph(project):
    project_dir = LEAN_PROJECTS_DIR / PROJECT_MAP[project]
    files = glob.glob(str(project_dir / "outputDir" / "**" / "*.json"), recursive=True)
    import_graph = {}
    for fp in files:
        module = read_metadata_field(fp, "module_name")
        source_rel = read_metadata_field(fp, "source_file_relative")
        if not module or not source_rel:
            continue
        lean_path = project_dir / source_rel
        if not lean_path.exists():
            continue
        text = lean_path.read_text(encoding="utf-8", errors="ignore")
        header = text[:3000]
        imports = set(IMPORT_RE.findall(header))
        import_graph[module] = imports
    return import_graph


def transitive_closure(graph):
    closure = {}
    for node in graph:
        seen = set()
        stack = list(graph.get(node, ()))
        while stack:
            n = stack.pop()
            if n in seen:
                continue
            seen.add(n)
            stack.extend(graph.get(n, ()))
        closure[node] = seen
    return closure


def build_citation_edges(project, local_modules):
    decls = load_project_declarations(project)
    edges = set()
    for (module, name), info in decls.items():
        for ref_module, ref_name in info["dependency_refs"]:
            if ref_module in local_modules and ref_module != module:
                edges.add((module, ref_module))
    return edges


def main():
    for project in PROJECTS:
        import_graph = parse_import_graph(project)
        local_modules = set(import_graph.keys())
        closure = transitive_closure(import_graph)
        citation_edges = build_citation_edges(project, local_modules)

        backed, unbacked = 0, []
        for a, b in citation_edges:
            if b in closure.get(a, set()):
                backed += 1
            else:
                unbacked.append((a, b))

        total = len(citation_edges)
        rate = backed / total if total else float("nan")
        print(f"{project:20s} n_modules={len(local_modules):4d} citation_edges={total:5d} "
              f"backed_by_import_closure={backed:5d} rate={rate:.4f} unbacked={len(unbacked)}")
        for a, b in unbacked[:5]:
            print(f"    unbacked example: {a} -> {b}")


if __name__ == "__main__":
    main()
