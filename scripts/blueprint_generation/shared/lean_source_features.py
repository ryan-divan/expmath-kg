"""
Self-contained loader over the raw per-project extractor JSON
(projects/<dir>/kg/**/*.json) for the category-B (FL-FL sibling) GBM
features: dependency sets (for dep_cosine), source order (for order
proximity), and proof length (for proof-length parity).

Deliberately does NOT import scripts/lean/dependency_overlap_metrics.py --
that module imports `neo4j` at the top level for its Cypher-based positive-
pair lookup, which this script doesn't need (true sibling pairs come from
the npz `truth` arrays instead, see build_features_b.py) and shouldn't
require a live database connection just to import. The streaming-JSON
approach and PROJECT_MAP below are the same as that module's, since both
read the same extractor format.

Each declaration's JSON record has (verified directly against
projects/pfr-master/kg/ApproxHomPFR.json):
  - `range.start.line` / `range.stop.line`: source line span -- used as the
    within-module order key (no Neo4j local_id needed).
  - `source`: the full declaration text as written, statement through proof.
    Proof length = characters after the first ":=" in this string (there is
    no separate "next declaration" boundary to find, since `source` is
    already scoped to just this one declaration).
  - `dependency_refs` / `proof_dependency_refs`: same fields
    dependency_overlap_metrics.py reads, kept unfiltered (Mathlib included)
    per that module's "Ruled out: Mathlib-filtered variants" finding.
"""

from __future__ import annotations

import sys as _sys, pathlib as _pathlib
_sys.path.insert(0, str(_pathlib.Path(__file__).resolve().parent.parent))
import _pathsetup  # noqa: F401

import glob
from pathlib import Path

import ijson

REPO_ROOT = Path(__file__).resolve().parents[3]
# The extractor output formerly lived in lean-projects/<dir>/outputDir/,
# which no longer exists; the same JSON is in projects/<dir>/kg/ and
# reproduces category_b's features and the joint table's b_* columns exactly.
PROJECTS_DIR = REPO_ROOT / "projects"

PROJECT_MAP = {
    "brownian-motion": "brownian-motion-4.31.0",
    "ergodic-theory": "lean4-ergodic-theory-1.2.0",
    "carleson": "carleson-master",
    "pfr": "pfr-master",
    "sphere-eversion": "sphere-eversion-master",
    "flt": "FLT-4.32.0",
}
# Transfer corpora (never trained on) whose Lean project sits outside projects/.
EXTRA_PROJECT_DIRS = {
    "tao-analysis": REPO_ROOT / "analysis-main",
}


def project_dir(project_db_name):
    if project_db_name in EXTRA_PROJECT_DIRS:
        return EXTRA_PROJECT_DIRS[project_db_name]
    return PROJECTS_DIR / PROJECT_MAP[project_db_name]


def _iter_file_declarations(fp):
    with open(fp, "rb") as f:
        module = next(ijson.items(f, "metadata.module_name"), None)
    with open(fp, "rb") as f:
        for decl in ijson.items(f, "commands.item.declarations.item"):
            yield module, decl


def _proof_length(source):
    if not source:
        return None
    idx = source.find(":=")
    if idx == -1:
        return None
    return len(source[idx + 2:])


def load_project_declarations(project_db_name):
    """Returns dict[(module, name)] -> {
        "dependency_refs": frozenset[(module, name)],
        "order_line": int (range.start.line, for within-module ordering),
        "proof_length": int | None,
        "is_generated": bool,
        "kind": str,
    }
    """
    files = glob.glob(str(project_dir(project_db_name) / "kg" / "**" / "*.json"), recursive=True)
    decls = {}
    for fp in files:
        for module, decl in _iter_file_declarations(fp):
            key = (module, decl["name"])
            if key in decls:
                continue
            dep_refs = frozenset(
                (r.get("module") or module, r["name"])
                for r in decl.get("dependency_refs", [])
                if r.get("name")
            )
            proof_refs = frozenset(
                (r.get("module") or module, r["name"])
                for r in decl.get("proof_dependency_refs", [])
                if r.get("name")
            )
            rng = decl.get("range") or {}
            start = rng.get("start") or {}
            decls[key] = {
                "dependency_refs": dep_refs | proof_refs,
                "order_line": start.get("line"),
                "proof_length": _proof_length(decl.get("source")),
                "is_generated": bool(decl.get("is_generated", False)),
                "kind": decl.get("kind"),
            }
    return decls


def pair_metrics(inter, size_i, size_j):
    """Same five metrics as dependency_overlap_metrics.py:pair_metrics --
    only `cosine` is used downstream (the notes' winning dep_cosine
    formula), the others are kept for parity/debugging."""
    union = size_i + size_j - inter
    return {
        "raw_count": inter,
        "jaccard": inter / union if union else 0.0,
        "overlap": inter / min(size_i, size_j) if min(size_i, size_j) else 0.0,
        "dice": 2 * inter / (size_i + size_j) if (size_i + size_j) else 0.0,
        "cosine": inter / ((size_i * size_j) ** 0.5) if size_i and size_j else 0.0,
    }
