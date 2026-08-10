r"""Stage 1: the pair scorer. A gradient-boosted model over LeanFinder features.

The transport needs a dense `(statements, declarations)` matrix of P(this
declaration formalises this statement). That is the shipped GBM v2 model, trained
on the annotated projects and applied here to whichever database is being run.

TRAINING IS LEAVE-ONE-PROJECT-OUT AND STAYS THAT WAY. `train_fold_model(df,
project)` excludes `project` from the training frame. For a database that is one
of the six annotated ones this means it is scored by a model that never saw it --
the same protocol every reported number in this work uses. For a new database the
name matches nothing, so the model trains on all six and the guarantee is
vacuously satisfied. Either way no database is ever scored by a model fit on its
own answers.

FEATURES come from `scripts/blueprint_generation/gbm_v2/dense_features_a.py`,
which reads the matrices LeanFinder produced (cosine and the reciprocal-rank
transforms) plus cheap textual and kind-agreement terms. They are computed here
rather than reimplemented so this package cannot drift from the trained model's
expectations; `compute_dense_features` returns its own column order and it is
asserted equal to the model's.

MEMORY. The dense matrix is `n_nl x n_fl`, which is 11.5M pairs on a corpus of
47k declarations, and the feature stack is one float64 column per feature on top
of that. Scoring runs in row chunks so peak memory stays proportional to
`chunk * n_fl * n_features` rather than the whole product.
"""

from __future__ import annotations

import pathlib
import sys

import numpy as np
import pandas as pd

from . import config

REPO = pathlib.Path(__file__).resolve().parents[1]
#: The pair scorer's training labels.  The gzipped copy inside the package is the
#: one that ships -- `pandas` reads it transparently and it is byte-equal to the
#: plain CSV as a frame -- so this package carries its own supervision rather than
#: depending on `formalizes_gbm_v2/` being present.  The uncompressed original is
#: still preferred when it exists, so a regenerated `category_a.csv` wins.
_CATEGORY_A_SOURCES = (REPO / "formalizes_gbm_v2" / "category_a.csv",
                       pathlib.Path(__file__).resolve().parent / "data"
                       / "category_a.csv.gz")
CATEGORY_A = next((p for p in _CATEGORY_A_SOURCES if p.exists()),
                  _CATEGORY_A_SOURCES[-1])


def _blueprint_path():
    p = str(pathlib.Path(__file__).resolve().parent / "_vendor")
    if p not in sys.path:
        sys.path.insert(0, p)


def train(project):
    """The fold model for `project`: fit on every annotated project but it."""
    _blueprint_path()
    import _pathsetup  # noqa: F401  (puts gbm_v2/ and shared/ on the path)
    from hungarian_match_a import train_fold_model

    if not CATEGORY_A.exists():
        raise FileNotFoundError(
            f"no training data at {CATEGORY_A}. It ships with the repository; "
            f"without it there is no pair scorer to run.")
    base = pd.read_csv(CATEGORY_A)
    seen = sorted(base["database"].unique())
    held_out = project in seen
    # `train_fold_model` drops `project` from the frame, so the projects actually
    # fit are `seen` minus this one -- report that, not the file's contents.
    trained_on = [s for s in seen if s != project]
    model, calibrator, cols = train_fold_model(base, project)
    return model, calibrator, cols, trained_on, held_out


def matrix(project, chunk=40, progress=None, corpus=None):
    """Dense raw P(FORMALIZES) for `project`, shape (n_nl, n_fl), float64.

    `raw` rather than isotonic-calibrated on purpose: the calibrator is a monotone
    step function, so it preserves ranking exactly but collapses wide bands of raw
    score onto single values, and the transport resolves inside those bands.

    `corpus` names the lean-finder corpus the declaration columns came from, for
    the case where it differs from the database name (mathlib: database
    `mathlib-4.28`, corpus/index `mathlib4_28_0`).  Defaults to `project`.
    """
    _blueprint_path()
    import _pathsetup  # noqa: F401
    from dense_features_a import compute_dense_features

    model, calibrator, cols, trained_on, held_out = train(project)
    feats, dense_cols, _ = compute_dense_features(project, corpus)
    if dense_cols != cols:
        raise RuntimeError(
            f"feature order disagrees with the trained model:\n"
            f"  features: {dense_cols}\n  model:    {cols}")

    n, m = feats["cos"].shape
    out = np.empty((n, m), dtype=np.float32)
    for s in range(0, n, chunk):
        e = min(s + chunk, n)
        X = np.stack([feats[c][s:e].ravel() for c in cols], axis=1)
        out[s:e] = model.predict_proba(X)[:, 1].reshape(e - s, m)
        if progress:
            progress(e, n)
    return out.astype(np.float64), {"trained_on": trained_on,
                                    "held_out": held_out, "features": cols}
