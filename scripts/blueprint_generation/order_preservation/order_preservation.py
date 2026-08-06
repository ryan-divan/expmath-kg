"""
Normalized order-preservation measure for an NL<->FL edge set -- the same
notion investigated in notes/nl_fl_signal_inventory.md section C ("Intra-
module order concordance"): among pairs of assigned edges whose Lean
declarations share a module, does the declarations' order-within-module
agree with the NL statements' order-within-blueprint?

The original check (scripts/lean/verify_order_signal.py) sourced both
orderings from Neo4j (LeanDeclaration.local_id, NaturalLanguageEntity.start).
Reproduced here entirely locally, consistent with every other script in
this session avoiding a live Neo4j dependency:
  - Lean order: reuses lean_source_features.py's per-module rank (built for
    category B's order_proximity feature) -- range.start.line within the
    project's own outputDir JSON.
  - NL document order: not available as a field anywhere locally (the npz
    has no line-number column), so it's recovered by resolving each NL
    row's position in a reconstructed full blueprint document -- recursively
    following \\input{}/\\include{} from blueprint/src/print.tex the same
    way LaTeX itself would when actually compiling it, concatenating chapter
    files in that order, then locating each NL environment inside the
    result: by its \\label{} slug if it has one (exact, unambiguous), else
    by a short snippet of its own text (a fuzzier fallback). Coverage is
    reported explicitly -- rows that can't be located are excluded, not
    silently treated as position 0.

Statistic: pooled Kendall's tau-a (normalized to [-1, 1]; 0 = no
relationship, 1 = perfectly order-preserving, -1 = perfectly reversed),
computed over concordant/discordant pairs of same-module assigned edges,
pooled across all modules and all 6 projects -- same definition
verify_order_signal.py used (there reported as a 0-1 concordance rate; tau =
2*concordance - 1 is the same quantity on a signed scale).
"""

from __future__ import annotations

import sys as _sys, pathlib as _pathlib
_sys.path.insert(0, str(_pathlib.Path(__file__).resolve().parent.parent))
import _pathsetup  # noqa: F401

import pickle
import re
from collections import defaultdict
from itertools import combinations
from pathlib import Path

import numpy as np

from hungarian_match_a import evaluate_project, hungarian_assign
from lean_source_features import PROJECT_MAP as LEAN_PROJECT_DIRS
from lean_source_features import load_project_declarations
from build_features_b import build_module_order_ranks
from npz_io import PROJECTS, REPO_ROOT, load_npz

INPUT_RE = re.compile(r"\\(?:input|include)\{([^}]+)\}")


def build_master_text(blueprint_src_dir, entry_relpath="print.tex", seen=None):
    if seen is None:
        seen = set()
    entry_path = blueprint_src_dir / entry_relpath
    if entry_path in seen or not entry_path.exists():
        return ""
    seen.add(entry_path)
    text = entry_path.read_text(encoding="utf-8", errors="ignore")
    out, pos = [], 0
    for m in INPUT_RE.finditer(text):
        out.append(text[pos:m.start()])
        target = m.group(1)
        if not target.endswith(".tex"):
            target += ".tex"
        out.append(build_master_text(blueprint_src_dir, target, seen))
        pos = m.end()
    out.append(text[pos:])
    return "".join(out)


def strip_leading_env(nl_text):
    """nl_text starts with '\\begin{kind}[Title]\\label{x}\\n ...' -- strip
    that opening line so the fallback snippet search matches the body, not
    the (very generic, likely non-unique) environment header."""
    return re.sub(r"^\\begin\{[a-zA-Z*]+\}(\[[^\]]*\])?(\\label\{[^}]*\})?\s*", "", nl_text or "")


def locate_nl_positions(project, master_text):
    d = load_npz(project)
    nl_text, nl_labels = d["nl_text"], d["nl_labels"]
    positions = {}
    for i in range(len(nl_text)):
        pos = None
        for label in (nl_labels[i] or []):
            m = re.search(r"\\label\{" + re.escape(label) + r"\}", master_text)
            if m:
                pos = m.start()
                break
        if pos is None:
            body = strip_leading_env(nl_text[i]).strip()
            snippet = body[:40]
            if len(snippet) >= 15:
                idx = master_text.find(snippet)
                if idx != -1:
                    pos = idx
        if pos is not None:
            positions[i] = master_text.count("\n", 0, pos)
    return positions


def pooled_kendall_tau(edges, nl_positions, lean_module, order_ranks, lean_keys):
    by_module = defaultdict(list)
    for i, j in edges:
        pos = nl_positions.get(i)
        if pos is None:
            continue
        key = lean_keys[j]
        if key not in order_ranks:
            continue
        by_module[lean_module[j]].append((order_ranks[key], pos))

    c = d_ = 0
    for module, pts in by_module.items():
        for (o1, p1), (o2, p2) in combinations(pts, 2):
            if o1 == o2 or p1 == p2:
                continue
            if (o1 < o2) == (p1 < p2):
                c += 1
            else:
                d_ += 1
    tau = (c - d_) / (c + d_) if (c + d_) else float("nan")
    return tau, c, d_


def project_data(project):
    blueprint_dir = REPO_ROOT / "lean-projects" / LEAN_PROJECT_DIRS[project] / "blueprint" / "src"
    master_text = build_master_text(blueprint_dir)
    nl_positions = locate_nl_positions(project, master_text)

    d = load_npz(project)
    lean_name, lean_module = d["lean_name"], d["lean_module"]
    lean_keys = [(lean_module[j], lean_name[j]) for j in range(len(lean_name))]

    decls = load_project_declarations(project)
    order_ranks = build_module_order_ranks(decls)

    coverage = len(nl_positions) / len(d["nl_text"])
    return master_text, nl_positions, lean_module, order_ranks, lean_keys, coverage, d


def main():
    with open(REPO_ROOT / "formalizes_gbm_v2" / "hungarian_cache.pkl", "rb") as f:
        cache = pickle.load(f)

    THRESHOLD = 0.15
    all_true_c = all_true_d = all_pred_c = all_pred_d = 0
    for project in PROJECTS:
        _, nl_positions, lean_module, order_ranks, lean_keys, coverage, d = project_data(project)
        truth = d["truth"]
        true_edges = [(i, int(j)) for i, matches in enumerate(truth) for j in matches]

        prob_matrix, _ = cache[project]
        assignment = hungarian_assign(prob_matrix, threshold=THRESHOLD)
        pred_edges = list(assignment.items())

        tau_true, c_true, d_true = pooled_kendall_tau(true_edges, nl_positions, lean_module, order_ranks, lean_keys)
        tau_pred, c_pred, d_pred = pooled_kendall_tau(pred_edges, nl_positions, lean_module, order_ranks, lean_keys)
        all_true_c += c_true; all_true_d += d_true
        all_pred_c += c_pred; all_pred_d += d_pred

        print(f"{project:20s} nl_position_coverage={coverage:.3f}  "
              f"true_edges: tau={tau_true:+.4f} (n_pairs={c_true+d_true:5d})   "
              f"pred_edges: tau={tau_pred:+.4f} (n_pairs={c_pred+d_pred:5d})")

    tau_true_pooled = (all_true_c - all_true_d) / (all_true_c + all_true_d)
    tau_pred_pooled = (all_pred_c - all_pred_d) / (all_pred_c + all_pred_d)
    print(f"\n{'POOLED':20s} true_edges: tau={tau_true_pooled:+.4f} (n_pairs={all_true_c+all_true_d})   "
          f"pred_edges: tau={tau_pred_pooled:+.4f} (n_pairs={all_pred_c+all_pred_d})")


if __name__ == "__main__":
    main()
