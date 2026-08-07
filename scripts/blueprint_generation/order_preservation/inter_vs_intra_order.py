"""
Answers: which is more preserved in the ground-truth FORMALIZES edges --
intra-module order (declaration position within a module vs. blueprint
position) or inter-module order (which module comes "first" in the
project's own logical dependency structure vs. blueprint position)?

Intra-module tau is already computed in order_preservation.py (pooled
+0.816). This script computes the inter-module analogue: instead of a
per-declaration order-within-module rank, each MODULE gets a single
"depth" -- longest path in the module-level citation DAG from a foundational
module (a module with no local dependencies, depth 0) to it. A module that
sits on top of many layers of local dependencies gets a high depth; a
self-contained foundational module gets depth 0. This is the citation DAG
(dependency_refs-derived), confirmed in the previous check to agree with
the true Lean import DAG's transitive closure in 99.8-100% of cases across
all 6 projects.

Concordance is then computed only over pairs of ground-truth edges whose
Lean declarations sit in DIFFERENT modules (the complement of what the
intra-module check used) -- concordant if module depth and blueprint
position agree in relative order, same pooled Kendall's tau-a definition as
before (ties excluded, counts pooled across all projects).
"""

from __future__ import annotations

import sys as _sys, pathlib as _pathlib
_sys.path.insert(0, str(_pathlib.Path(__file__).resolve().parent.parent))
import _pathsetup  # noqa: F401

from collections import defaultdict
from itertools import combinations

from lean_source_features import load_project_declarations
from npz_io import PROJECTS, load_npz
from order_preservation import build_master_text, locate_nl_positions
from lean_source_features import PROJECT_MAP as LEAN_PROJECT_DIRS
from npz_io import REPO_ROOT


def build_module_depths(project):
    decls = load_project_declarations(project)
    local_modules = {module for (module, name) in decls}
    module_edges = {m: set() for m in local_modules}
    for (module, name), info in decls.items():
        for ref_module, ref_name in info["dependency_refs"]:
            if ref_module in local_modules and ref_module != module:
                module_edges[module].add(ref_module)

    depth = {}

    def dfs(m, visiting):
        if m in depth:
            return depth[m]
        if m in visiting:
            return 0
        visiting.add(m)
        deps = module_edges.get(m, set())
        depth[m] = 0 if not deps else 1 + max(dfs(d, visiting) for d in deps)
        visiting.discard(m)
        return depth[m]

    for m in local_modules:
        dfs(m, set())
    return depth


def pooled_tau(pairs_iterable):
    c = d_ = 0
    for (o1, p1), (o2, p2) in pairs_iterable:
        if o1 == o2 or p1 == p2:
            continue
        if (o1 < o2) == (p1 < p2):
            c += 1
        else:
            d_ += 1
    tau = (c - d_) / (c + d_) if (c + d_) else float("nan")
    return tau, c, d_


def main():
    all_intra_c = all_intra_d = all_inter_c = all_inter_d = 0
    for project in PROJECTS:
        blueprint_dir = REPO_ROOT / "lean-projects" / LEAN_PROJECT_DIRS[project] / "blueprint" / "src"
        master_text = build_master_text(blueprint_dir)
        nl_positions = locate_nl_positions(project, master_text)

        d = load_npz(project)
        lean_name, lean_module = d["lean_name"], d["lean_module"]
        truth = d["truth"]
        true_edges = [(i, int(j)) for i, matches in enumerate(truth) for j in matches]

        depths = build_module_depths(project)

        intra_pts = defaultdict(list)  # module -> list of (decl_rank_placeholder, nl_pos) -- reuse depth-free intra check separately if needed
        inter_points = []
        for i, j in true_edges:
            pos = nl_positions.get(i)
            if pos is None:
                continue
            inter_points.append((lean_module[j], depths.get(lean_module[j]), pos))

        # inter-module: pairs from DIFFERENT modules
        inter_pairs = (
            ((depth1, pos1), (depth2, pos2))
            for (mod1, depth1, pos1), (mod2, depth2, pos2) in combinations(inter_points, 2)
            if mod1 != mod2 and depth1 is not None and depth2 is not None
        )
        tau_inter, c_inter, d_inter = pooled_tau(inter_pairs)
        all_inter_c += c_inter; all_inter_d += d_inter

        n_modules_with_depth = sum(1 for v in depths.values() if v is not None)
        max_depth = max(depths.values()) if depths else 0
        print(f"{project:20s} n_modules={len(depths):4d} max_depth={max_depth:3d}  "
              f"inter-module: tau={tau_inter:+.4f} (n_pairs={c_inter+d_inter:6d})")

    tau_inter_pooled = (all_inter_c - all_inter_d) / (all_inter_c + all_inter_d)
    print(f"\n{'POOLED':20s} inter-module tau={tau_inter_pooled:+.4f} (n_pairs={all_inter_c+all_inter_d})")
    print("(intra-module pooled tau from order_preservation.py: +0.8160, n_pairs=6912)")


if __name__ == "__main__":
    main()
