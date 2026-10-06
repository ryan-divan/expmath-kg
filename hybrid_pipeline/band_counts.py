r"""§IV-C triage counts for the per-fold realized-F2 band (absolute, tolerance 0).

Pooled over the six held-out projects (ordinary LOPO scores): no-call accepts
and their precision, no-call rejects (top-10 slots at or below t_reject), gray
candidates, and statements needing an LLM call.

    .venv/bin/python hybrid_pipeline/band_counts.py
"""
from __future__ import annotations

import pathlib
import sys

import numpy as np

REPO = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "scripts" / "blueprint_generation"))
sys.path.insert(0, str(REPO / "hybrid_pipeline"))
import _pathsetup  # noqa: E402,F401

from nested_lopo import NestedLOPO  # noqa: E402
from nested_triage import top_k  # noqa: E402

BANDS = {  # per-fold picks from relative_band_eval.py --tol 0, absolute grid
    "brownian-motion": (0.80, 0.05), "carleson": (0.90, 0.05), "ergodic-theory": (0.70, 0.05),
    "flt": (0.80, 0.05), "pfr": (0.80, 0.05), "sphere-eversion": (0.80, 0.05),
}


def main():
    eng = NestedLOPO(verbose=False)
    acc = acc_tp = rej = gray = calls = slots = 0
    for p, (ta, tr) in BANDS.items():
        g0, s0 = gray, slots
        m = eng.meta[p]
        idx, vals = top_k(eng.a_scores(p, frozenset({p})), m["lean_gate"], 10)
        for i in np.flatnonzero(~m["nl_gate"]):
            g = False
            for j, s in zip(idx[i].tolist(), vals[i].tolist()):
                slots += 1
                if s >= ta:
                    acc += 1
                    acc_tp += (int(i), j) in m["true_edges"]
                elif s <= tr:
                    rej += 1
                else:
                    gray += 1
                    g = True
            calls += g
        print(f"{p:16s} LLM-routed {gray - g0:5d} of {slots - s0:5d} top-10 slots ({(gray - g0) / (slots - s0):.1%})")
    print(f"top-10 slots: {slots}")
    print(f"no-call accepts: {acc} at precision {acc_tp / acc:.3f}")
    print(f"no-call rejects: {rej}")
    print(f"gray candidates: {gray} ({gray / slots:.1%} of slots)")
    print(f"statements needing an LLM call: {calls} of 1,932")


if __name__ == "__main__":
    main()
