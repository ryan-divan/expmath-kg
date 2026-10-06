r"""Check the paper's "recall saturates near 0.88-0.89 because ~10% of true
edges never appear among the GBM's top candidates" against the current
pipeline (a-priori gates, ordinary LOPO scores).

Reports, pooled over the six projects: share of the 1,680 true edges in each
statement's gated top-10 (and top-20), true edges on gated statements, and the
oracle recall ceiling (accept tier + every true gray candidate) for the
realized-F2 per-fold bands and for the fixed (0.90, 0.05) band.

    .venv/bin/python hybrid_pipeline/recall_ceiling.py
"""
from __future__ import annotations

import pathlib
import sys

import numpy as np

REPO = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "scripts" / "blueprint_generation"))
sys.path.insert(0, str(REPO / "hybrid_pipeline"))
import _pathsetup  # noqa: E402,F401

from band_counts import BANDS  # noqa: E402
from nested_lopo import NestedLOPO  # noqa: E402
from nested_triage import top_k  # noqa: E402


def main():
    eng = NestedLOPO(verbose=False)
    n_true = in10 = in20 = gated = 0
    ceil = {"realized-F2 bands": 0, "fixed (0.90, 0.05)": 0}
    for p in eng.projects:
        m = eng.meta[p]
        S = eng.a_scores(p, frozenset({p}))
        idx10, val10 = top_k(S, m["lean_gate"], 10)
        idx20, _ = top_k(S, m["lean_gate"], 20)
        for i, j in m["true_edges"]:
            n_true += 1
            if m["nl_gate"][i] or m["lean_gate"][j]:
                gated += 1
                continue
            hit = np.flatnonzero(idx10[i] == j)
            in20 += j in idx20[i]
            if len(hit):
                in10 += 1
                s = val10[i, hit[0]]
                for name, (ta, tr) in (("realized-F2 bands", BANDS[p]), ("fixed (0.90, 0.05)", (0.90, 0.05))):
                    ceil[name] += s > tr  # accepted or gray: reachable with a perfect LLM
    print(f"true edges: {n_true}; on gated statements/declarations: {gated}")
    print(f"in gated top-10: {in10} ({in10 / n_true:.1%}); not in top-10: {n_true - in10 - gated} "
          f"({(n_true - in10 - gated) / n_true:.1%})")
    print(f"in gated top-20: {in20} ({in20 / n_true:.1%})")
    for name, c in ceil.items():
        print(f"oracle recall ceiling, {name}: {c / n_true:.3f}")


if __name__ == "__main__":
    main()
