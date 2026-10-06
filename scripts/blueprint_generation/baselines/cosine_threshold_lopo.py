"""
Lean Finder cosine-threshold baseline, evaluated leave-one-project-out with
the threshold selected INSIDE each fold.

Decoder: accept every (NL, Lean) pair whose Lean Finder cosine exceeds tau.
For held-out project P, tau maximizes pooled F2 over P's five training
projects (0.001 grid); it is then applied once to P. Scoring matches the
deterministic and hybrid pipelines: every predicted edge counts, so a
prediction on an NL row with no recorded match is a false positive, and
metrics are pooled by summing TP/FP/FN over the six held-out folds.

Also prints the tau the same rule picks over all six projects -- the value
to transfer, unchanged, to a new corpus (e.g. Tao's Analysis I).

Usage: python cosine_threshold_lopo.py
Writes: formalizes_gbm_v2/cosine_threshold_lopo_results.csv
"""

from __future__ import annotations

import sys as _sys, pathlib as _pathlib
_sys.path.insert(0, str(_pathlib.Path(__file__).resolve().parent.parent))
import _pathsetup  # noqa: F401

import numpy as np
import pandas as pd

from npz_io import PROJECTS, REPO_ROOT, load_npz

TAUS = np.round(np.arange(0.500, 0.9901, 0.001), 3)
OUT_CSV = REPO_ROOT / "formalizes_gbm_v2" / "cosine_threshold_lopo_results.csv"


def prf(tp, fp, fn):
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * p * r / (p + r) if p + r else 0.0
    f2 = 5 * p * r / (4 * p + r) if 4 * p + r else 0.0
    return p, r, f1, f2


def project_counts(project):
    """tau -> (tp, n_pred, n_true) for the all>tau decoder, via sorted counts."""
    d = load_npz(project)
    cos = d["cos"].astype(np.float64)
    true_cos = np.sort([cos[i, int(j)] for i, m in enumerate(d["truth"]) for j in m])
    all_cos = np.sort(cos.ravel())
    tp = len(true_cos) - np.searchsorted(true_cos, TAUS, side="right")
    n_pred = len(all_cos) - np.searchsorted(all_cos, TAUS, side="right")
    return {tau: (int(t), int(n), len(true_cos)) for tau, t, n in zip(TAUS, tp, n_pred)}


def select_tau(counts, projects):
    """Pooled-F2-optimal tau over `projects`; ties keep the smallest tau."""
    best, best_tau = -1.0, None
    for tau in TAUS:
        tp = sum(counts[p][tau][0] for p in projects)
        n_pred = sum(counts[p][tau][1] for p in projects)
        n_true = sum(counts[p][tau][2] for p in projects)
        f2 = prf(tp, n_pred - tp, n_true - tp)[3]
        if f2 > best + 1e-12:
            best, best_tau = f2, tau
    return best_tau


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--fixed-tau", type=float, default=None,
                    help="score every fold at this one tau instead of selecting it per fold")
    args = ap.parse_args()
    if args.fixed_tau is not None:
        args.fixed_tau = float(TAUS[np.argmin(np.abs(TAUS - args.fixed_tau))])

    counts = {p: project_counts(p) for p in PROJECTS}
    rows = []
    for p in PROJECTS:
        tau = args.fixed_tau if args.fixed_tau is not None else select_tau(counts, [q for q in PROJECTS if q != p])
        tp, n_pred, n_true = counts[p][tau]
        precision, recall, f1, f2 = prf(tp, n_pred - tp, n_true - tp)
        rows.append(dict(database=p, tau=tau, tp=tp, fp=n_pred - tp, fn=n_true - tp,
                         precision=precision, recall=recall, f1=f1, f2=f2))
    df = pd.DataFrame(rows)
    print(df.to_string(index=False, float_format=lambda x: f"{x:.4f}"))
    pooled = prf(df.tp.sum(), df.fp.sum(), df.fn.sum())
    print(f"POOLED  P={pooled[0]:.4f} R={pooled[1]:.4f} F1={pooled[2]:.4f} F2={pooled[3]:.4f}")
    print(f"all-six tau (for transfer to a new corpus): {select_tau(counts, PROJECTS):.3f}")
    out = OUT_CSV if args.fixed_tau is None else OUT_CSV.with_name(f"cosine_fixed_tau_{args.fixed_tau:.3f}_results.csv")
    df.to_csv(out, index=False)
    return df


if __name__ == "__main__":
    main()
