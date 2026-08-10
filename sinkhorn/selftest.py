r"""Check the packaged pipeline against the numbers it claims.

    python -m sinkhorn.selftest

This runs stages 2-4 (scorer, transport, energy descent) on the six annotated
projects from their existing matrix bundles and compares the result to
`config.REFERENCE`. Neo4j and LeanFinder are not touched, so this is runnable
offline and is the right thing to run after any change to `transport.py`,
`icm.py` or `config.py`.

It exists because this package VENDORS the method out of the research tree. Copied
code that silently diverges from the code the numbers were measured on is the
obvious failure mode, and the only defence is to re-derive the numbers here.

The scoring convention is the shipped one: predictions on statements carrying no
annotation count as false positives. Expected, on 1932 statements and 1680 true
edges, at the frozen configuration:

    F2 0.7651   precision 0.6376   recall 0.8054   TP 1353  FP 769  FN 327

Tolerance is exact on the counts. If they differ, the vendored copy has drifted
and no number in the README can be trusted until it is reconciled.
"""

from __future__ import annotations

import argparse
import pathlib
import sys
import time

import numpy as np

REPO = pathlib.Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from sinkhorn._energy import data as edata  # noqa: E402

from sinkhorn import config, icm, score, transport  # noqa: E402

EXPECT = {"tp": 1353, "fp": 769, "fn": 327}


def counts(p, pred):
    """(tp, fp, fn) over edge sets on ALL rows -- the shipped convention."""
    truth = {(i, int(c)) for i, t in enumerate(p.truth) for c in t}
    got = {(i, int(c)) for i, row in enumerate(pred) for c in row}
    tp = len(got & truth)
    return np.array([tp, len(got) - tp, len(truth) - tp], dtype=np.int64)


def prf(c):
    tp, fp, fn = (int(x) for x in c)
    pr = tp / (tp + fp) if tp + fp else 0.0
    rc = tp / (tp + fn) if tp + fn else 0.0
    f2 = 5 * pr * rc / (4 * pr + rc) if (4 * pr + rc) else 0.0
    return f2, pr, rc


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cache", default=None,
                    help="optional .npz of precomputed raw scores, keyed "
                         "'<project>//raw', to skip refitting the scorer")
    a = ap.parse_args(argv)

    cache = np.load(a.cache) if a.cache else None
    total = np.zeros(3, dtype=np.int64)
    t0 = time.time()
    print(f"  {'project':18} {'stmts':>6} {'decls':>7} {'TP':>5} {'FP':>5} "
          f"{'FN':>5}")
    for name in config.LABELLED:
        p = edata.load(name)
        key = f"{name}//raw"
        if cache is not None and key in cache:
            S = cache[key].astype(np.float64)
        else:
            S, meta = score.matrix(name)
            assert name not in meta["trained_on"], (
                f"{name} was in its own training set")
        seeds, _ = transport.seeds(S)
        pred = icm.refine(p, S, seeds)
        c = counts(p, pred)
        total += c
        print(f"  {name:18} {p.n_nl:6d} {p.n_fl:7d} "
              f"{c[0]:5d} {c[1]:5d} {c[2]:5d}")

    f2, pr, rc = prf(total)
    print(f"\n  {'':18} {'':6} {'':7} {total[0]:5d} {total[1]:5d} {total[2]:5d}")
    print(f"\n  measured  F2 {f2:.4f}  precision {pr:.4f}  recall {rc:.4f}")
    print(f"  expected  F2 {config.REFERENCE['f2_fixed']:.4f}  "
          f"precision {config.REFERENCE['precision']:.4f}  "
          f"recall {config.REFERENCE['recall']:.4f}")

    got = {"tp": int(total[0]), "fp": int(total[1]), "fn": int(total[2])}
    if got == EXPECT:
        print(f"\n  PASS -- counts match exactly ({time.time() - t0:.0f}s)")
        return 0
    print(f"\n  FAIL -- expected {EXPECT}, got {got}")
    print("  The vendored method has drifted from the measured configuration.")
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
